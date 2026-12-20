"""Fit independent iVAEs with the team's design and record posterior variances."""
import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from study import HERE, KIT, design, digest, fresh_plan

INPUTS = [HERE / "train.py", HERE / "study.py", KIT / "design.py",
          *sorted((KIT / "chris_src").rglob("*.py"))]


def seed(case, replicate):
    coordinates = [design.BASE_SEED, design.FAMILY_CODES[case["family"]], case["d"],
                   case["world"], case["draw"], replicate, 42]
    return int(np.random.SeedSequence(coordinates).generate_state(1)[0])


def fit_case(args):
    import torch
    from chris_src.models import IVAEConfig
    from chris_src.training import TrainConfig, encode_latents, train_ivae

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    case, folder, mini = args
    target = folder / f'{case["task"]:04d}.npz'
    signature = json.dumps(dict(
        case=case, mini=mini, files=[digest(p) for p in INPUTS],
        torch=torch.__version__, python=platform.python_version(), numpy=np.__version__
    ), sort_keys=True)
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            if str(saved["signature"]) != signature:
                raise ValueError(f"Incompatible cache: {target}. Choose a new folder.")
            for key in ("iVAE", "iVAE_cal", "var", "mse", "iVAE_seed", "epoch"):
                if not np.isfinite(saved[key]).all():
                    raise ValueError(key)
        return f'{target.name} cached'

    x, h, u, b, loadings = design.sample(case)
    train, cal, test = np.split(x, [2000, 2500])
    ut, uc, ue = np.split(u, [2000, 2500])
    means, cal_means, variances, losses, epochs, seeds = [], [], [], [], [], []
    for r in range(3):
        value = seed(case, r)
        config = TrainConfig(
            epochs=2 if mini else 60, batch_size=128, lr=2e-3, beta=1.,
            kl_warmup_epochs=8, val_fraction=.15, early_stopping_patience=12,
            lr_patience=5, seed=value, device="cpu", log_every=0,
        )
        model_config = IVAEConfig(latent_dim=3, hidden_dim=32, n_layers=2,
                                  prior_mean="learn", decoder_var="learn")
        rows = np.random.default_rng(value).permutation(2000)[300:]
        mu, sd = train[rows].mean(0), train[rows].std(0)
        result = train_ivae((train - mu) / sd, ut, model_config, config)
        np.testing.assert_array_equal(result.train_idx, rows)
        net = result.model.eval()
        cal_means.append(encode_latents(net, (cal - mu) / sd, uc))
        with torch.no_grad():
            xx = torch.tensor((test - mu) / sd, dtype=torch.float32)
            mean, var = net.encoder_params(xx, torch.tensor(ue, dtype=torch.float32))
            means.append(mean.numpy())
            variances.append(var.numpy())
            losses.append((net.decode(mean) - xx).square().mean(1).numpy())
        seeds.append(value)
        epochs.append(result.best_epoch)
    # Match design.fit: a single standardization for X, different from those of the nets.
    mu, sd = train[:1700].mean(0), train[:1700].std(0)
    design.save_npz(target, X=(test - mu) / sd, B=b, L=loadings, H=h[2500:],
                    H_cal=h[2000:2500], iVAE=means, iVAE_cal=cal_means, var=variances,
                    mse=losses, iVAE_seed=seeds, epoch=epochs, signature=signature)
    return f'{target.name} {case["family"]} d={case["d"]} world={case["world"]} trained'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--mini", action="store_true", help="One task, two epochs. No inference.")
    args = parser.parse_args()
    jobs = [(c, args.cache, args.mini) for c in (fresh_plan()[:1] if args.mini else fresh_plan())]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for msg in pool.map(fit_case, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
