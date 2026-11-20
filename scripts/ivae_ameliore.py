"""iVAE ameliore pour le pipeline iVAE + PC.

Probleme vise : l'iVAE suppose que toute la dependance entre variables passe par
les latents (x = f(z) + bruit independant). Or les donnees ont aussi des liens
causaux entre variables observees (le DAG). Avec seulement k = nombre de
confondeurs, les latents doivent resumer a la fois les confondeurs H et la
variation due au DAG, et ils melangent les deux.

Ameliorations proposees (toutes optionnelles, voir ConfigIVAE) :
  1. Latents de confusion + latents libres :
     - k_conf latents dont l'a priori depend de u (ce sont eux qu'on donne a PC) ;
     - k_libre latents a a priori fixe N(0, 1), qui absorbent le reste de la
       variation sans etre lies a u.
  2. Decodeur a portes : une matrice de portes (variable x latent) decide quels
     latents servent a reconstruire chaque variable. Une penalite L1 rend ces
     portes parcimonieuses, comme un confondeur qui n'agit que sur quelques variables.
  3. Rechauffement du KL et entrainement plus long, avec arret precoce sur la
     -ELBO de validation.

Decodeur : x = sortie_j( tronc( z * porte_j ) ), un tronc commun et une tete par
variable ; variance de bruit apprise par variable.
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class ConfigIVAE:
    k_conf: int = 2            # latents dont l'a priori depend de u
    k_libre: int = 0           # latents a a priori N(0, 1)
    cache: int = 64            # taille des couches cachees
    portes: bool = False       # decodeur a portes apprises
    l1_portes: float = 0.0     # penalite L1 sur les portes (parcimonie)
    epoques: int = 300
    lr: float = 1e-3
    taille_lot: int = 256
    rechauffe: float = 0.0     # fraction des epoques pour faire monter le poids du KL de 0 a 1
    patience: int = 40         # arret precoce
    graine: int = 0


def mlp(entree, sortie, cache):
    return nn.Sequential(
        nn.Linear(entree, cache), nn.LeakyReLU(0.2),
        nn.Linear(cache, cache), nn.LeakyReLU(0.2),
        nn.Linear(cache, sortie),
    )


class IVAEAmeliore(nn.Module):
    def __init__(self, dim_x, dim_u, cfg):
        super().__init__()
        self.cfg = cfg
        self.k = cfg.k_conf + cfg.k_libre
        self.dim_u = dim_u
        self.encodeur = mlp(dim_x + dim_u, 2 * self.k, cfg.cache)
        avec_a_priori = cfg.k_conf > 0 and dim_u > 0
        self.a_priori = mlp(dim_u, 2 * cfg.k_conf, cfg.cache) if avec_a_priori else None
        self.tronc = mlp(self.k, cfg.cache, cfg.cache)
        self.tetes = nn.Parameter(torch.randn(dim_x, cfg.cache) * 0.05)
        self.biais = nn.Parameter(torch.zeros(dim_x))
        self.logit_portes = nn.Parameter(torch.full((dim_x, self.k), 2.0))
        self.log_var_x = nn.Parameter(torch.zeros(dim_x))

    def portes(self):
        if not self.cfg.portes:
            return torch.ones_like(self.logit_portes)
        return torch.sigmoid(self.logit_portes)

    def decoder(self, z):
        z_par_variable = z[:, None, :] * self.portes()[None, :, :]   # (lot, dim_x, k)
        cache = self.tronc(z_par_variable)                           # (lot, dim_x, cache)
        return (cache * self.tetes[None]).sum(-1) + self.biais

    def loi_a_priori(self, u, mu_q):
        mu_p = torch.zeros_like(mu_q)
        lv_p = torch.zeros_like(mu_q)
        if self.a_priori is not None:
            mu_c, lv_c = self.a_priori(u).chunk(2, dim=1)
            kc = self.cfg.k_conf
            mu_p = torch.cat([mu_c, mu_p[:, kc:]], dim=1)
            lv_p = torch.cat([lv_c.clamp(-6, 6), lv_p[:, kc:]], dim=1)
        return mu_p, lv_p

    def perte(self, x, u, poids_kl=1.0, avec_l1=True):
        mu_q, lv_q = self.encodeur(torch.cat([x, u], dim=1)).chunk(2, dim=1)
        lv_q = lv_q.clamp(-8, 6)
        z = mu_q + torch.randn_like(mu_q) * torch.exp(0.5 * lv_q)
        x_hat = self.decoder(z)
        lv_x = self.log_var_x.clamp(-6, 4)
        recon = 0.5 * (((x - x_hat) ** 2) / lv_x.exp() + lv_x + np.log(2 * np.pi)).sum(dim=1)
        mu_p, lv_p = self.loi_a_priori(u, mu_q)
        kl = 0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p) ** 2) / lv_p.exp() - 1).sum(dim=1)
        total = (recon + poids_kl * kl).mean()
        if avec_l1 and self.cfg.portes and self.cfg.l1_portes > 0:
            total = total + self.cfg.l1_portes * self.portes().sum()
        return total

    @torch.no_grad()
    def latents(self, x, u):
        mu_q, _ = self.encodeur(torch.cat([x, u], dim=1)).chunk(2, dim=1)
        return mu_q


def entrainer(X, U, cfg):
    """X : (n, p) standardise ; U : (n, d) encodage de u (d = 0 pour un VAE)."""
    torch.manual_seed(cfg.graine)
    generateur = np.random.default_rng(cfg.graine)
    x = torch.tensor(X, dtype=torch.float32)
    u = torch.tensor(U, dtype=torch.float32)
    n = len(x)
    ordre = generateur.permutation(n)
    n_val = max(n // 5, 1)
    i_val, i_app = ordre[:n_val], ordre[n_val:]

    modele = IVAEAmeliore(X.shape[1], U.shape[1], cfg)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=cfg.lr)
    meilleure, meilleur_etat, attente = np.inf, None, 0
    fin_rechauffe = int(cfg.rechauffe * cfg.epoques)

    for epoque in range(cfg.epoques):
        poids_kl = min(1.0, (epoque + 1) / fin_rechauffe) if fin_rechauffe > 0 else 1.0
        modele.train()
        melange = i_app[generateur.permutation(len(i_app))]
        for debut in range(0, len(melange), cfg.taille_lot):
            lot = melange[debut:debut + cfg.taille_lot]
            optimiseur.zero_grad()
            perte = modele.perte(x[lot], u[lot], poids_kl)
            perte.backward()
            optimiseur.step()

        modele.eval()
        with torch.no_grad():
            perte_val = modele.perte(x[i_val], u[i_val], 1.0, avec_l1=False).item()
        if epoque < fin_rechauffe:
            continue  # pas d'arret precoce pendant le rechauffement
        if perte_val < meilleure - 1e-4:
            meilleure, attente = perte_val, 0
            meilleur_etat = {k: v.clone() for k, v in modele.state_dict().items()}
        else:
            attente += 1
            if attente >= cfg.patience:
                break

    if meilleur_etat is not None:
        modele.load_state_dict(meilleur_etat)
    modele.eval()
    return modele, meilleure


def encoder(modele, X, U):
    x = torch.tensor(X, dtype=torch.float32)
    u = torch.tensor(U, dtype=torch.float32)
    return modele.latents(x, u).numpy()


def matrice_portes(modele):
    """(dim_x, k) : poids de chaque latent dans la reconstruction de chaque variable."""
    with torch.no_grad():
        return modele.portes().numpy()
