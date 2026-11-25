"""
Training loop for the :class:`~cei_ivae.models.IVAE` and latent extraction.

Typical use::

    from cei_ivae.models import IVAEConfig
    from cei_ivae.training import TrainConfig, train_ivae, encode_latents

    result = train_ivae(X, U, IVAEConfig(latent_dim=2), TrainConfig(epochs=100))
    Z_hat = encode_latents(result.model, X, U)          # (n_samples, latent_dim)

If the true latents are known (synthetic data), pass ``Z_true=...`` to log the
MCC (mean correlation coefficient) during training.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .metrics import mean_corr_coef
from .models import IVAE, IVAEConfig
from .utils import get_device, set_seed


@dataclass
class TrainConfig:
    """Optimisation hyper-parameters.

    Attributes
    ----------
    epochs : int
        Maximum number of passes over the training set.
    batch_size : int
    lr : float
        Adam learning rate.
    weight_decay : float
    beta : float
        KL weight (1 = proper ELBO).
    kl_warmup_epochs : int
        Linearly increase the KL weight from 0 to ``beta`` over this many
        epochs (0 = no warm-up). Helps avoid posterior collapse.
    val_fraction : float
        Fraction of samples held out to monitor the ELBO (model selection!).
        The held-out ELBO is the main criterion to compare models / choices of u
        on **real** data where the true latents are unknown.
    early_stopping_patience : int
        Stop if the validation loss has not improved for this many epochs
        (0 = disabled). The best model (lowest validation loss) is restored.
    lr_patience : int
        Epochs without improvement before the LR is divided by 10 (0 = disabled).
    seed : int
    device : str
        ``"auto"`` (cuda > mps > cpu), ``"cpu"``, ``"cuda"``, ``"mps"``.
    log_every : int
        Print a line every ``log_every`` epochs (0 = silent).
    """

    epochs: int = 100
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.0
    beta: float = 1.0
    kl_warmup_epochs: int = 0
    val_fraction: float = 0.1
    early_stopping_patience: int = 20
    lr_patience: int = 10
    seed: int = 0
    device: str = "auto"
    log_every: int = 10

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainResult:
    """Output of :func:`train_ivae`.

    Attributes
    ----------
    model : IVAE
        Trained model (best validation epoch), in eval mode, on CPU.
    history : dict of lists
        Per-epoch ``train_loss``, ``val_loss``, ``recon_loglik``, ``kl``, ``lr``
        and (if ``Z_true`` was given) ``mcc``.
    best_epoch : int
    train_idx, val_idx : ndarray
        Row indices used for training / validation.
    runtime_s : float
    """

    model: IVAE
    history: Dict[str, List[float]] = field(default_factory=dict)
    best_epoch: int = 0
    train_idx: Optional[np.ndarray] = None
    val_idx: Optional[np.ndarray] = None
    runtime_s: float = 0.0

    @property
    def best_val_loss(self) -> float:
        return float(self.history["val_loss"][self.best_epoch - 1]) if self.history.get("val_loss") else float("nan")


def _evaluate(model: IVAE, loader: DataLoader, device, beta: float) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, u in loader:
            x, u = x.to(device), u.to(device)
            loss, _ = model.loss(x, u, beta=beta)
            total += loss.item() * len(x)
            n += len(x)
    return total / max(n, 1)


def train_ivae(
    X: np.ndarray,
    U: np.ndarray,
    model_config: Optional[IVAEConfig] = None,
    train_config: Optional[TrainConfig] = None,
    Z_true: Optional[np.ndarray] = None,
) -> TrainResult:
    """Fit an iVAE on ``(X, U)``.

    Parameters
    ----------
    X : ndarray (n_samples, data_dim)
        Pre-processed observations (e.g. CLR-transformed, standardised abundances).
    U : ndarray (n_samples, aux_dim)
        Encoded auxiliary variables. ``aux_dim = 0`` trains a plain VAE.
    model_config : IVAEConfig
    train_config : TrainConfig
    Z_true : ndarray (n_samples, k), optional
        True latents (synthetic data only) -> MCC is logged every epoch.

    Returns
    -------
    TrainResult
    """
    mc = model_config or IVAEConfig()
    tc = train_config or TrainConfig()
    set_seed(tc.seed)
    device = get_device(tc.device)
    t0 = time.time()

    X_t = torch.tensor(np.asarray(X, dtype=np.float32))
    U_t = torch.tensor(np.asarray(U, dtype=np.float32))
    n = len(X_t)
    perm = np.random.default_rng(tc.seed).permutation(n)
    n_val = int(round(tc.val_fraction * n))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_loader = DataLoader(TensorDataset(X_t[train_idx], U_t[train_idx]), batch_size=tc.batch_size,
                              shuffle=True, drop_last=len(train_idx) > tc.batch_size)
    val_loader = DataLoader(TensorDataset(X_t[val_idx], U_t[val_idx]), batch_size=1024) if n_val else None

    model = IVAE(data_dim=X_t.shape[1], aux_dim=U_t.shape[1], config=mc).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=tc.lr_patience)
             if tc.lr_patience > 0 else None)

    hist: Dict[str, List[float]] = {k: [] for k in ["train_loss", "val_loss", "recon_loglik", "kl", "lr"]}
    if Z_true is not None:
        hist["mcc"] = []
    best, best_state, best_epoch, bad_epochs = float("inf"), None, 0, 0

    for epoch in range(1, tc.epochs + 1):
        model.train()
        beta = tc.beta * min(1.0, epoch / tc.kl_warmup_epochs) if tc.kl_warmup_epochs else tc.beta
        tot, rec, kl, nb = 0.0, 0.0, 0.0, 0
        for x, u in train_loader:
            x, u = x.to(device), u.to(device)
            opt.zero_grad()
            loss, stats = model.loss(x, u, beta=beta)
            loss.backward()
            opt.step()
            tot += loss.item(); rec += stats["recon_loglik"]; kl += stats["kl"]; nb += 1

        # validation loss is always computed with the full ELBO weight (comparable across epochs)
        val = _evaluate(model, val_loader, device, tc.beta) if val_loader else tot / nb
        hist["train_loss"].append(tot / nb); hist["val_loss"].append(val)
        hist["recon_loglik"].append(rec / nb); hist["kl"].append(kl / nb)
        hist["lr"].append(opt.param_groups[0]["lr"])
        if Z_true is not None:
            z_hat = encode_latents(model, X, U, device=device)
            hist["mcc"].append(mean_corr_coef(Z_true, z_hat))

        if sched is not None:
            sched.step(val)
        if val < best - 1e-4:
            best, best_epoch, bad_epochs = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1

        if tc.log_every and (epoch % tc.log_every == 0 or epoch == 1):
            msg = f"epoch {epoch:4d} | train {tot / nb:9.4f} | val {val:9.4f} | kl {kl / nb:7.3f}"
            if Z_true is not None:
                msg += f" | MCC {hist['mcc'][-1]:.3f}"
            print(msg)
        if tc.early_stopping_patience and bad_epochs >= tc.early_stopping_patience:
            if tc.log_every:
                print(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.cpu().eval()
    return TrainResult(model=model, history=hist, best_epoch=best_epoch, train_idx=train_idx, val_idx=val_idx,
                       runtime_s=time.time() - t0)


def encode_latents(model: IVAE, X: np.ndarray, U: np.ndarray, sample: bool = False,
                   device: str | torch.device = "cpu", batch_size: int = 4096) -> np.ndarray:
    """Latent representation (posterior mean by default) of every row of ``X``.

    This is the matrix Ẑ that is handed to the causal discovery step.
    """
    device = torch.device(device) if isinstance(device, str) else device
    was_training = model.training
    model.eval()
    model.to(device)
    out = []
    X_t = torch.tensor(np.asarray(X, dtype=np.float32))
    U_t = torch.tensor(np.asarray(U, dtype=np.float32))
    for i in range(0, len(X_t), batch_size):
        out.append(model.encode(X_t[i:i + batch_size].to(device), U_t[i:i + batch_size].to(device),
                                sample=sample).cpu().numpy())
    if was_training:
        model.train()
    return np.concatenate(out, axis=0)


def save_model(model: IVAE, path: str | Path, extra: Optional[dict] = None) -> None:
    """Save weights + architecture so that :func:`load_model` can rebuild the model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "data_dim": model.data_dim, "aux_dim": model.aux_dim,
                "config": model.config.to_dict(), "extra": extra or {}}, path)


def load_model(path: str | Path) -> IVAE:
    """Load a model written by :func:`save_model` (on CPU, eval mode)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = IVAE(ckpt["data_dim"], ckpt["aux_dim"], IVAEConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
