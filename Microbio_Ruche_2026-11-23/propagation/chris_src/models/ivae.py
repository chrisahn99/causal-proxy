"""
Identifiable Variational Autoencoder (iVAE).

Reference
---------
Khemakhem, Kingma, Monti & Hyvärinen, *Variational Autoencoders and Nonlinear
ICA: A Unifying Framework*, AISTATS 2020 (arXiv:1907.04809).

This is a cleaned-up, documented re-implementation of the ``iVAE`` /
``cleanIVAE`` classes of the official code (``iVAE-master/models/nets.py``).
The maths is the same; the differences are purely practical:

* the KL term is computed in closed form (both q and p are diagonal Gaussians),
  which gives lower-variance gradients than the Monte-Carlo estimate of the
  original code;
* the decoder (observation-noise) variance can be fixed (as in the paper) **or
  learned per feature**, which is much more sensible for real tabular data where
  every taxon has its own noise level;
* the prior mean can optionally depend on ``u`` (the "uncentered" case);
* setting ``aux_dim=0`` turns the model into a plain VAE with a N(0, I) prior,
  i.e. the *non-identifiable* baseline. Handy for ablations.

Generative model (paper eq. 5-7, Gaussian location-scale prior)::

    u            auxiliary variables (age, sex, diet, ...)    -- observed
    z | u   ~ N( mu(u), diag(lambda(u)) )                       -- latent, conditionally factorial
    x | z   ~ N( f(z), diag(sigma^2) )                          -- observed (e.g. microbe abundances)

Inference model::

    q(z | x, u) = N( g(x, u), diag(v(x, u)) )

Training maximises the ELBO::

    E_q[ log p(x|z) ] - KL( q(z|x,u) || p(z|u) )

Theorem 1 of the paper: if ``u`` is *informative enough* (the prior
parameters lambda(u) vary sufficiently across values of u -- concretely, at
least ``n*k + 1`` distinct "points" of u giving linearly independent parameter
changes), then the latents are recovered up to permutation and component-wise
(here: affine / sign) transformations. In practice: use an auxiliary variable
with **enough distinct values** that **modulates the variance** of the hidden
factors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional, Union

import torch
from torch import nn
from torch.nn import functional as F

_LOG_2PI = math.log(2 * math.pi)


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
def _activation(name: str, slope: float = 0.1) -> nn.Module:
    """Return the activation module called ``name``.

    ``xtanh`` (tanh(x) + slope*x) and ``lrelu`` are the two activations used in
    the original iVAE experiments.
    """

    class XTanh(nn.Module):
        def forward(self, x):  # noqa: D401
            return torch.tanh(x) + slope * x

    name = name.lower()
    if name == "xtanh":
        return XTanh()
    if name == "lrelu":
        return nn.LeakyReLU(negative_slope=slope)
    if name == "relu":
        return nn.ReLU()
    if name == "elu":
        return nn.ELU()
    if name == "tanh":
        return nn.Tanh()
    if name == "none":
        return nn.Identity()
    raise ValueError(f"Unknown activation '{name}'.")


class MLP(nn.Module):
    """Fully connected network ``input_dim -> hidden_dim x (n_layers-1) -> output_dim``.

    Parameters
    ----------
    input_dim, output_dim : int
        Input and output sizes.
    hidden_dim : int
        Width of every hidden layer.
    n_layers : int
        Number of linear layers (``1`` = a single linear map, no activation).
    activation : str
        Hidden activation, see :func:`_activation`.
    slope : float
        Slope used by ``xtanh`` / ``lrelu``.
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 64, n_layers: int = 3,
                 activation: str = "xtanh", slope: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = []
        dims = [input_dim] + [hidden_dim] * (n_layers - 1) + [output_dim]
        for i in range(n_layers):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < n_layers - 1:
                layers.append(_activation(activation, slope))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def gaussian_log_density(x: torch.Tensor, mean: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """Element-wise log N(x; mean, var) (no reduction)."""
    return -0.5 * (_LOG_2PI + torch.log(var) + (x - mean) ** 2 / var)


def gaussian_kl(mean_q, var_q, mean_p, var_p) -> torch.Tensor:
    """KL( N(mean_q, var_q) || N(mean_p, var_p) ), element-wise, diagonal Gaussians."""
    return 0.5 * (torch.log(var_p) - torch.log(var_q) + (var_q + (mean_q - mean_p) ** 2) / var_p - 1.0)


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
@dataclass
class IVAEConfig:
    """Architecture hyper-parameters of :class:`IVAE`.

    Attributes
    ----------
    latent_dim : int
        Number of latent factors ``z`` to learn. For the confounder use-case this
        is your guess of the number of hidden factors (H) -- try several values.
    hidden_dim : int
        Width of the hidden layers of all MLPs.
    n_layers : int
        Depth of all MLPs (number of linear layers).
    activation : str
        ``xtanh`` (paper default), ``lrelu``, ``relu``, ``elu``, ``tanh``, ``none``.
    slope : float
        Slope of ``xtanh`` / ``lrelu``.
    prior_mean : str
        ``"zero"``: p(z|u) = N(0, lambda(u)) as in the paper (variance modulation
        only). ``"learn"``: the mean also depends on u.
    decoder_var : float or "learn"
        Observation noise variance. A float fixes it (paper used 0.01 / 0.1);
        ``"learn"`` learns one variance per observed feature.
    encoder_uses_u : bool
        Whether the encoder sees ``u`` (q(z|x,u), as in the paper) or only ``x``.
        ``False`` is useful when you want to encode new samples whose u is unknown.
    """

    latent_dim: int = 2
    hidden_dim: int = 64
    n_layers: int = 3
    activation: str = "xtanh"
    slope: float = 0.1
    prior_mean: str = "zero"
    decoder_var: Union[float, str] = "learn"
    encoder_uses_u: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class IVAE(nn.Module):
    """Identifiable VAE with a conditionally factorial Gaussian prior p(z|u).

    Parameters
    ----------
    data_dim : int
        Dimension of the observations ``x`` (e.g. number of taxa).
    aux_dim : int
        Dimension of the (encoded) auxiliary variables ``u``. ``0`` gives a plain
        VAE with an N(0, I) prior (non-identifiable baseline).
    config : IVAEConfig, optional
        Architecture hyper-parameters (defaults are sensible for small tabular data).

    Examples
    --------
    >>> model = IVAE(data_dim=8, aux_dim=10, config=IVAEConfig(latent_dim=2))
    >>> loss, stats = model.loss(x, u)          # x: (B, 8), u: (B, 10)
    >>> z_hat = model.encode(x, u)              # posterior means, (B, 2)
    """

    def __init__(self, data_dim: int, aux_dim: int, config: Optional[IVAEConfig] = None):
        super().__init__()
        self.config = config or IVAEConfig()
        c = self.config
        self.data_dim, self.aux_dim, self.latent_dim = data_dim, aux_dim, c.latent_dim
        mlp = dict(hidden_dim=c.hidden_dim, n_layers=c.n_layers, activation=c.activation, slope=c.slope)

        # Prior p(z|u): log-variance (and optionally mean) as functions of u.
        if aux_dim > 0:
            n_out = 2 * c.latent_dim if c.prior_mean == "learn" else c.latent_dim
            self.prior_net = MLP(aux_dim, n_out, **mlp)
        else:
            self.prior_net = None  # plain VAE: N(0, I)

        # Encoder q(z|x,u): mean and log-variance.
        enc_in = data_dim + (aux_dim if (c.encoder_uses_u and aux_dim > 0) else 0)
        self.encoder_net = MLP(enc_in, 2 * c.latent_dim, **mlp)

        # Decoder p(x|z): mean f(z), variance fixed or learned.
        self.decoder_net = MLP(c.latent_dim, data_dim, **mlp)
        if c.decoder_var == "learn":
            self.decoder_logvar = nn.Parameter(torch.zeros(data_dim))
        else:
            self.register_buffer("decoder_logvar", torch.full((data_dim,), math.log(float(c.decoder_var))))

    # -- the three distributions ------------------------------------------------
    def prior_params(self, u: torch.Tensor):
        """Mean and variance of p(z|u), each of shape (B, latent_dim)."""
        B = u.shape[0]
        if self.prior_net is None:
            zeros = torch.zeros(B, self.latent_dim, device=u.device)
            return zeros, torch.ones_like(zeros)
        out = self.prior_net(u)
        if self.config.prior_mean == "learn":
            mean, logvar = out.chunk(2, dim=-1)
        else:
            mean, logvar = torch.zeros_like(out), out
        return mean, torch.exp(logvar.clamp(-10, 10))

    def encoder_params(self, x: torch.Tensor, u: torch.Tensor):
        """Mean and variance of q(z|x,u), each of shape (B, latent_dim)."""
        inp = torch.cat([x, u], dim=1) if (self.config.encoder_uses_u and self.aux_dim > 0) else x
        mean, logvar = self.encoder_net(inp).chunk(2, dim=-1)
        return mean, torch.exp(logvar.clamp(-10, 10))

    def decoder_params(self, z: torch.Tensor):
        """Mean f(z) (B, data_dim) and variance (data_dim,) of p(x|z)."""
        return self.decoder_net(z), torch.exp(self.decoder_logvar.clamp(-10, 10))

    # -- training objective -----------------------------------------------------
    def loss(self, x: torch.Tensor, u: torch.Tensor, beta: float = 1.0):
        """Negative ELBO averaged over the batch.

        Parameters
        ----------
        x : (B, data_dim) tensor
        u : (B, aux_dim) tensor (ignored if ``aux_dim == 0``; pass an empty (B, 0) tensor)
        beta : float
            Weight of the KL term (``1`` = true ELBO; ``>1`` = beta-VAE style).

        Returns
        -------
        loss : scalar tensor
        stats : dict with the reconstruction log-likelihood and KL (floats)
        """
        mean_q, var_q = self.encoder_params(x, u)
        z = mean_q + torch.randn_like(mean_q) * var_q.sqrt()      # reparameterisation trick
        x_mean, x_var = self.decoder_params(z)
        log_px = gaussian_log_density(x, x_mean, x_var).sum(-1)
        mean_p, var_p = self.prior_params(u)
        kl = gaussian_kl(mean_q, var_q, mean_p, var_p).sum(-1)
        elbo = log_px - beta * kl
        return -elbo.mean(), {"recon_loglik": log_px.mean().item(), "kl": kl.mean().item()}

    # -- inference helpers ---------------------------------------------------------
    @torch.no_grad()
    def encode(self, x: torch.Tensor, u: torch.Tensor, sample: bool = False) -> torch.Tensor:
        """Latent representation of ``x``: posterior mean (default) or a posterior sample."""
        mean, var = self.encoder_params(x, u)
        return mean + torch.randn_like(mean) * var.sqrt() if sample else mean

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Mean reconstruction f(z)."""
        return self.decoder_params(z)[0]

    def decoder_jacobian(self, z: torch.Tensor) -> torch.Tensor:
        """Jacobian d f(z) / d z for every sample: tensor of shape (B, data_dim, latent_dim).

        Used in the *decoding* step to see which observed features (microbes)
        each latent factor drives.
        """
        z = z.detach().requires_grad_(True)
        jac = torch.func.vmap(torch.func.jacrev(lambda zz: self.decoder_net(zz.unsqueeze(0)).squeeze(0)))(z)
        return jac.detach()
