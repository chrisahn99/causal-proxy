"""
RQ4 (diagnostics without ground truth): extended signals and a self-contained job runner.

One RQ4 **job** is one (world, proxy kind, k). It builds, on the same world,

* ``ins``     the in-sample encoder with model seed 0 (the pipeline as used in practice);
* ``lpo``     the leave-pair-out (feature-block) encoder with model seed 0 (if ``lpo=True``);
* ``ins_s1``  the in-sample encoder with model seed 1 (stochastic kinds, if ``seed2=True``);

runs ``pc_always`` (Fisher-z) on each of them and ``pc_nodes`` on the in-sample ones, and attaches to
every row the ground-truth-free signals below. Because the three variants share the job, *cross*
signals (encoder gap, seed stability, leakage without H) can be computed directly. The naive
baseline is a separate job (kind ``none``) per world.

Signals (none of them uses H or the true graph):

``spec_*``          residual spectrum given ẑ (from :mod:`.diagnostics`), Marchenko-Pastur edge.
``spec_perm_z``     z-score of the top residual eigenvalue against a column-permutation null.
``spec_pr``         participation ratio of the top residual eigenvector (1/d: one variable,
                    1: spread over all): confounder spikes are spread, DAG hubs are local.
``pspec_top1``      largest |eigenvalue| of the partial-correlation matrix of the residuals
                    (diagonal removed); ``pspec_rank1`` its share of the squared Frobenius norm.
``g_*``             graph signals against the naive graph (same learner): edges, removed, added,
                    ``g_rm_tri_frac`` (removed edges that sat in a naive triangle: confounder
                    cliques), ``g_rm_fp_frac`` (removed edges whose endpoints share a latent
                    footprint: "explained" removals).
``gap_*``           encoder gap between in-sample and leave-pair-out graphs: ``gap_jacc``
                    (1 - Jaccard of skeletons), ``gap_edges`` (lpo - ins), ``gap_restored_frac``
                    (edges removed by ins w.r.t. naive that lpo keeps: leakage-attributed removals).
``leakfree``        leakage without H: R^2(ẑ_ins | ẑ_lpo(i,j), X_i, X_j) - R^2(ẑ_ins | ẑ_lpo(i,j)).
``stab_cca``        mean canonical correlation of the blocks of two model seeds (span stability);
``stab_jacc``       1 - Jaccard of the two seeds' pc_always skeletons.
``eg_*``            edge growth under row sub-sampling (25/50/100 %), in-sample encoder only.
"""

from __future__ import annotations

import time
from dataclasses import asdict, replace
from typing import Dict, List, Optional

import numpy as np

from .citests import CITester
from .diagnostics import DIAGNOSTICS, _oof_residual
from .encoders import ProxySpec, build_proxy, resolve_k
from .generator import ProxyDataConfig, dataset_id, make_dataset
from .learners import nodes_learner, pc_always
from .metrics import _r2, footprint_metrics, leakage, proxy_metrics, x_graph_metrics

BASE_DIAGS = ("spectrum", "copy", "factorization", "ux", "elbo")


# ----------------------------------------------------------------------------
# worlds
# ----------------------------------------------------------------------------
def sample_worlds(n_per_family: int, families=("linear", "additive", "mlp"), seed: int = 0,
                  roles=("A", "A", "B", "D"), **fixed) -> List[tuple]:
    """Random design over world knobs: ``n_per_family`` (config, data_seed) per mechanism family."""
    out = []
    for fi, fam in enumerate(families):
        rng = np.random.default_rng([seed, fi])
        for i in range(n_per_family):
            d = int(rng.choice([10, 15, 20, 30]))
            c = int(rng.choice([x for x in (2, 3, 4, 6, 8, 12, 15, 20, 30) if x <= d]))
            cfg = ProxyDataConfig(
                n_samples=int(rng.choice([500, 1000, 2000, 5000, 10000])), n_observed=d,
                n_hidden=int(rng.choice([1, 2, 3])), hidden_children=c,
                expected_degree=float(rng.choice([1.0, 2.0, 3.0])), mechanism=fam,
                noise_frac=float(rng.choice([0.3, 0.5, 0.7])),
                hidden_strength=float(np.round(rng.uniform(0.5, 2.5), 2)),
                env_strength=str(rng.choice(["weak", "medium", "strong"])),
                modulation=str(rng.choice(["variance", "mean", "both"])), u_role=str(rng.choice(list(roles))))
            cfg = replace(cfg, **fixed)
            out.append((cfg, 1000 * fi + i))
    return out


# ----------------------------------------------------------------------------
# extended signals
# ----------------------------------------------------------------------------
def residuals(X: np.ndarray, provider) -> np.ndarray:
    if provider is None or provider.k == 0:
        return X - X.mean(0)
    return np.column_stack([_oof_residual(X[:, j], provider.get(provider.node_key(j))) for j in range(X.shape[1])])


def spectrum_extra(R: np.ndarray, n_perm: int = 20, seed: int = 0) -> Dict[str, float]:
    n, d = R.shape
    C = np.corrcoef(R, rowvar=False)
    ev, V = np.linalg.eigh(C)
    top, v = ev[-1], V[:, -1]
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        Rp = np.column_stack([R[rng.permutation(n), j] for j in range(d)])
        null.append(np.linalg.eigvalsh(np.corrcoef(Rp, rowvar=False))[-1])
    null = np.asarray(null)
    P = np.linalg.inv(C + 0.05 * np.eye(d))       # ridge: in-sample residuals can be rank-deficient
    dg = np.sqrt(np.clip(np.diag(P), 1e-12, None))
    pc = -P / np.outer(dg, dg)
    np.fill_diagonal(pc, 0.0)
    pev = np.linalg.eigvalsh(pc)
    fro = float((pc ** 2).sum())
    return dict(spec_perm_z=float((top - null.mean()) / (null.std() + 1e-9)),
                spec_perm_excess=float(top - np.quantile(null, 0.95)),
                spec_pr=float(1.0 / (d * (v ** 4).sum())),
                pspec_top1=float(np.abs(pev).max()),
                pspec_rank1=float(pev[np.argmax(np.abs(pev))] ** 2 / fro) if fro > 0 else np.nan)


def _skel(A: np.ndarray) -> np.ndarray:
    S = ((A + A.T) > 0)
    np.fill_diagonal(S, False)
    return S


def graph_signals(adj_naive: np.ndarray, adj: np.ndarray, footprints: Optional[dict]) -> Dict[str, float]:
    Sn, Sp = _skel(adj_naive), _skel(adj)
    iu = np.triu_indices(len(Sn), 1)
    removed = Sn & ~Sp
    rm_pairs = [(i, j) for i, j in zip(*iu) if removed[i, j]]
    n_naive, n_prox = int(Sn[iu].sum()), int(Sp[iu].sum())
    out = dict(g_edges=n_prox, g_edges_naive=n_naive, g_removed=len(rm_pairs), g_added=int((~Sn & Sp)[iu].sum()),
               g_frac_removed=len(rm_pairs) / n_naive if n_naive else np.nan)
    if rm_pairs:
        out["g_rm_tri_frac"] = float(np.mean([(Sn[i] & Sn[j]).any() for i, j in rm_pairs]))
        if footprints:
            out["g_rm_fp_frac"] = float(np.mean([bool(set(footprints.get(i, [])) & set(footprints.get(j, [])))
                                                 for i, j in rm_pairs]))
    else:
        out["g_rm_tri_frac"] = np.nan
    if footprints:
        out["g_fp_edges"] = int(sum(len(v) for v in footprints.values()))
    return out


def encoder_gap(adj_naive, adj_ins, adj_lpo) -> Dict[str, float]:
    Sn, Si, Sl = _skel(adj_naive), _skel(adj_ins), _skel(adj_lpo)
    iu = np.triu_indices(len(Sn), 1)
    union, inter = (Si | Sl)[iu].sum(), (Si & Sl)[iu].sum()
    rm = (Sn & ~Si)[iu]
    return dict(gap_jacc=float(1 - inter / union) if union else 0.0,
                gap_edges=int(Sl[iu].sum() - Si[iu].sum()),
                gap_restored_frac=float((rm & Sl[iu]).sum() / rm.sum()) if rm.sum() else np.nan)


def leak_free(X: np.ndarray, ins, lpo, n_pairs: int = 30, seed: int = 0) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    iu = np.triu_indices(d, 1)
    pick = rng.choice(len(iu[0]), min(n_pairs, len(iu[0])), replace=False)
    Zi = ins.get(())
    vals = []
    for p in pick:
        i, j = int(iu[0][p]), int(iu[1][p])
        Zl = lpo.get(lpo.pair_key(i, j))
        vals.append(float(np.mean(_r2(Zi, np.column_stack([Zl, X[:, [i, j]]])) - _r2(Zi, Zl))))
    return dict(leakfree=float(np.mean(vals)), leakfree_max=float(np.max(vals)))


def span_cca(Z1: np.ndarray, Z2: np.ndarray) -> float:
    def basis(Z):
        Zc = Z - Z.mean(0)
        U, s, _ = np.linalg.svd(Zc, full_matrices=False)
        return U[:, s > 1e-8 * s.max()]
    s = np.linalg.svd(basis(Z1).T @ basis(Z2), compute_uv=False)
    return float(np.mean(np.clip(s, 0, 1)))


def edge_growth(X, provider, alpha, max_k) -> Dict[str, float]:
    counts = []
    n = len(X)
    for frac in (0.25, 0.5, 1.0):
        idx = np.sort(np.random.default_rng(1).choice(n, int(frac * n), replace=False))
        res = pc_always(CITester(X, provider, method="fisherz", rows=idx), alpha=alpha, max_k=max_k,
                        footprints=False, orient_edges=False)
        counts.append(int(np.triu(res.adj, 1).sum()))
    return dict(eg_edges_25=counts[0], eg_edges_50=counts[1], eg_edges_100=counts[2],
                eg_slope=float(np.polyfit(np.log2([0.25, 0.5, 1.0]), counts, 1)[0]))


# ----------------------------------------------------------------------------
# jobs
# ----------------------------------------------------------------------------
def make_jobs(worlds: List[tuple], kinds: dict, ks=("q-1", "q", "q+1", "q+2"), r2s=(0.8, 0.95, 0.99)) -> List[dict]:
    """``kinds``: {kind: {"lpo": bool, "seed2": bool, "ks": optional list}}; ``none`` is always added."""
    jobs = []
    for cfg, seed in worlds:
        did = dataset_id(cfg, seed)
        base = dict(dataset_id=did, data=cfg.to_dict(), data_seed=seed)
        jobs.append(dict(base, job_id=f"{did}__none", proxy=dict(kind="none"), lpo=False, seed2=False))
        q, d = cfg.n_hidden, cfg.n_observed
        for kind, opt in kinds.items():
            if kind == "noisy_oracle":
                for r2 in opt.get("r2s", r2s):
                    jobs.append(dict(base, job_id=f"{did}__noisy_r{r2}", proxy=dict(kind=kind, k="q", r2=r2),
                                     lpo=False, seed2=False))
                continue
            seen = set()
            for k in opt.get("ks", ks):
                kk = resolve_k(k, q, d)
                if (isinstance(k, str) and k.startswith("q-") and q - int(k[2:]) < 1) or kk in seen:
                    continue
                seen.add(kk)
                spec = dict(kind=kind, k=kk, preset=opt.get("preset", "fast"))
                jobs.append(dict(base, job_id=f"{did}__{kind}_k{kk}", proxy=spec, k_rel=kk - q,
                                 lpo=bool(opt.get("lpo", False)), seed2=bool(opt.get("seed2", False))))
    return jobs


def _rows_for(variant, prov, ds, learners_out, naive, base, diag):
    rows = []
    for learner, res in learners_out.items():
        r = dict(base, variant=variant, encoder=prov.encoder, model_seed=prov.seed, learner=learner, k=prov.k)
        r.update(x_graph_metrics(ds.truth, res))
        r.update(footprint_metrics(ds.truth, prov, res))
        r.update(graph_signals(naive[learner], res.adj, res.footprints if learner == "pc_always" else None))
        r.update(diag)
        rows.append(r)
    return rows


U_VARIANTS = ("true", "coarse2", "irrelevant", "xfunc")


def alt_u(ds, variant: str, seed: int = 0):
    """Candidate auxiliary variables for the same world (sub-question 4.5): the world's own u, its levels
    merged into two groups, an independent random label, or quantile bins of a noisy copy of one X."""
    rng = np.random.default_rng([seed, 4242])
    n, L = len(ds.u), int(ds.u.max()) + 1
    if variant == "true":
        u = ds.u
    elif variant == "coarse2":
        u = (ds.u >= L // 2).astype(int)
    elif variant == "irrelevant":
        u = rng.integers(0, L, n)
    elif variant == "xfunc":
        j = int(rng.integers(ds.X.shape[1]))
        v = ds.X[:, j] + 0.1 * rng.standard_normal(n)
        u = np.searchsorted(np.quantile(v, np.linspace(0, 1, L + 1)[1:-1]), v)
    else:
        raise ValueError(variant)
    levels, u = np.unique(u, return_inverse=True)
    return np.eye(len(levels), dtype=np.float32)[u], u


def run_rq4_job(job: dict, alpha: float = 0.01, max_k: int = 3, with_nodes: bool = True,
                with_eg: bool = True) -> tuple:
    t_start = time.time()
    cfg = ProxyDataConfig(**job["data"])
    ds = make_dataset(cfg, job["data_seed"])
    if job.get("u_variant", "true") != "true":
        ds.U, ds.u = alt_u(ds, job["u_variant"], job["data_seed"])
    X = ds.X
    learners = ("pc_always", "pc_nodes") if with_nodes else ("pc_always",)

    def run_learners(prov, nodes_ok=True):
        out = {"pc_always": pc_always(CITester(X, prov, method="fisherz"), alpha=alpha, max_k=max_k)}
        if with_nodes and nodes_ok and not prov.pair_dependent:
            out["pc_nodes"] = nodes_learner("pc_nodes", X, prov.get(()), ci_test="fisherz", alpha=alpha, max_k=max_k)
        return out

    none = build_proxy(ProxySpec(kind="none"), X, ds.U, ds.H)
    naive_res = run_learners(none)
    naive = {k: v.adj for k, v in naive_res.items()}
    base = dict(job_id=job["job_id"], dataset_id=job["dataset_id"], data_seed=job["data_seed"], **job["data"],
                u_variant=job.get("u_variant", "true"),
                q=ds.q, **{f"desc_{k}": v for k, v in ds.descriptors.items()})
    adjs = {f"naive|{k}": v.astype(np.int8) for k, v in naive.items()}
    spec = job["proxy"]
    if spec["kind"] == "none":
        diag = {}
        for name in ("spectrum", "ux"):
            diag.update(DIAGNOSTICS[name](X, ds.U, ds.u, None))
        diag.update({f"{k}": v for k, v in spectrum_extra(residuals(X, None)).items()})
        if with_eg:
            diag.update(edge_growth(X, None, alpha, max_k))
        b = dict(base, proxy="none", kind="none", k_rel=np.nan, proxy_seconds=0.0)
        rows = _rows_for("ins", none, ds, naive_res, naive, b, diag)
        for r in rows:
            r["job_seconds"] = round(time.time() - t_start, 2)
        return rows, adjs

    ps = ProxySpec(**spec)
    variants = {}
    t0 = time.time()
    variants["ins"] = build_proxy(ps, X, ds.U, ds.H, seed=0)
    secs = {"ins": time.time() - t0}
    if job.get("lpo"):
        t0 = time.time()
        variants["lpo"] = build_proxy(replace(ps, encoder="lpo_blocks", blocks=5), X, ds.U, ds.H, seed=0)
        secs["lpo"] = time.time() - t0
    if job.get("seed2"):
        t0 = time.time()
        variants["ins_s1"] = build_proxy(ps, X, ds.U, ds.H, seed=1)
        secs["ins_s1"] = time.time() - t0

    results = {v: run_learners(p) for v, p in variants.items()}
    cross = {}
    if "lpo" in variants:
        cross.update(encoder_gap(naive["pc_always"], results["ins"]["pc_always"].adj, results["lpo"]["pc_always"].adj))
        cross.update(leak_free(X, variants["ins"], variants["lpo"]))
    if "ins_s1" in variants:
        cross["stab_cca"] = span_cca(variants["ins"].get(()), variants["ins_s1"].get(()))
        Sa, Sb = _skel(results["ins"]["pc_always"].adj), _skel(results["ins_s1"]["pc_always"].adj)
        iu = np.triu_indices(len(Sa), 1)
        un = (Sa | Sb)[iu].sum()
        cross["stab_jacc"] = float(1 - (Sa & Sb)[iu].sum() / un) if un else 0.0

    rows = []
    for v, prov in variants.items():
        diag = {}
        diag.update(proxy_metrics(ds.truth, prov))
        diag.update(leakage(ds.truth, X, prov, seed=0))
        for name in BASE_DIAGS:
            diag.update(DIAGNOSTICS[name](X, ds.U, ds.u, prov))
        diag.update(spectrum_extra(residuals(X, prov)))
        if with_eg and v == "ins":
            diag.update(edge_growth(X, prov, alpha, max_k))
        diag.update(cross)
        b = dict(base, proxy=f"{ps.kind}|k={prov.k}" + (f"|r2={ps.r2}" if ps.kind == "noisy_oracle" else ""),
                 kind=ps.kind, k_rel=prov.k - ds.q, r2_target=ps.r2 if ps.kind == "noisy_oracle" else np.nan,
                 proxy_seconds=round(secs[v], 2))
        rows += _rows_for(v, prov, ds, results[v], naive, b, diag)
        for ln, res in results[v].items():
            adjs[f"{v}|{ln}"] = res.adj.astype(np.int8)
    for r in rows:
        r["job_seconds"] = round(time.time() - t_start, 2)
    return rows, adjs


# ----------------------------------------------------------------------------
# graph-aware null for the residual spectrum (sub-question 4.2)
# ----------------------------------------------------------------------------
def _dag_extension(adj: np.ndarray) -> np.ndarray:
    """Consistent DAG extension of a PDAG (Dor & Tarsi 1992): no new v-structures. ``adj[i, j] = 1,
    adj[j, i] = 0`` is ``i -> j``; both 1 is undirected. If the PDAG admits no consistent extension (PC
    errors), the node with the fewest violations is taken at each step."""
    d = len(adj)
    A = adj.astype(bool).copy()
    D = np.zeros((d, d), bool)
    alive = np.ones(d, bool)
    for _ in range(d):
        best, best_v = None, None
        for x in np.flatnonzero(alive):
            out_dir = np.flatnonzero(alive & A[x] & ~A[:, x])          # x -> y
            und = np.flatnonzero(alive & A[x] & A[:, x])                # x - y
            nb = np.flatnonzero(alive & (A[x] | A[:, x]))
            v = len(out_dir) * d
            for y in und:
                others = [z for z in nb if z != y]
                v += int(sum(not (A[y, z] or A[z, y]) for z in others))
            if best_v is None or v < best_v:
                best, best_v = x, v
                if v == 0:
                    break
        x = best
        for y in np.flatnonzero(alive & (A[x] | A[:, x])):
            if A[y, x] and not A[x, y]:
                D[y, x] = True                                           # keep y -> x
            elif A[x, y] and A[y, x]:
                D[y, x] = True                                           # orient y -> x (x is a sink)
            else:
                D[x, y] = True                                           # conflicting x -> y: keep it
        alive[x] = False
    # break any cycle left by conflicting edges: keep only edges consistent with a topological order
    import networkx as nx
    G = nx.DiGraph(); G.add_nodes_from(range(d)); G.add_edges_from(zip(*np.nonzero(D)))
    if not nx.is_directed_acyclic_graph(G):
        order = np.argsort([-len(nx.descendants(G, i)) for i in range(d)])
        pos = np.empty(d, int); pos[order] = np.arange(d)
        S = D | D.T
        D = S & (pos[:, None] < pos[None, :])
    return D


def graph_null(R: np.ndarray, adj: np.ndarray, n_sim: int = 20, seed: int = 0) -> Dict[str, float]:
    """Compare the residual spectrum with the spectra of Gaussian data simulated from the linear SEM that
    the *learned* graph implies (fitted on the residuals). H0: the learned sparse graph explains the residual
    correlation, i.e. no low-rank (confounding) component is left. Returns the z-score / excess of the top
    eigenvalue and the number of leading eigenvalues above the null's 95% quantile, rank by rank."""
    n, d = R.shape
    Rs = (R - R.mean(0)) / (R.std(0) + 1e-12)
    D = _dag_extension(adj)
    import networkx as nx
    G = nx.DiGraph()
    G.add_nodes_from(range(d))
    G.add_edges_from(zip(*np.nonzero(D)))
    order = list(nx.topological_sort(G))
    coef, sd = {}, {}
    for j in order:
        pa = np.flatnonzero(D[:, j])
        if len(pa):
            b = np.linalg.lstsq(Rs[:, pa], Rs[:, j], rcond=None)[0]
            coef[j] = (pa, b)
            sd[j] = float(np.std(Rs[:, j] - Rs[:, pa] @ b))
        else:
            coef[j], sd[j] = (pa, np.zeros(0)), 1.0
    rng = np.random.default_rng(seed)
    ev_obs = np.sort(np.linalg.eigvalsh(np.corrcoef(Rs, rowvar=False)))[::-1]
    null = np.zeros((n_sim, d))
    for b in range(n_sim):
        S = np.zeros((n, d))
        for j in order:
            pa, w = coef[j]
            S[:, j] = (S[:, pa] @ w if len(pa) else 0.0) + sd[j] * rng.standard_normal(n)
        null[b] = np.sort(np.linalg.eigvalsh(np.corrcoef(S, rowvar=False)))[::-1]
    q95 = np.quantile(null, 0.95, axis=0)
    above = ev_obs > q95
    n_sp = int(np.argmin(above)) if not above.all() else d
    return dict(gn_top1_z=float((ev_obs[0] - null[:, 0].mean()) / (null[:, 0].std() + 1e-9)),
                gn_excess=float(ev_obs[0] - q95[0]), gn_n_spikes=n_sp,
                gn_excess_sum=float(np.clip(ev_obs - q95, 0, None)[:max(n_sp, 1)].sum()))


def ggm_null(R: np.ndarray, adj: np.ndarray, n_sim: int = 20, seed: int = 0, hops: int = 2) -> Dict[str, float]:
    """Orientation-free graph-aware null: a Gaussian graphical model whose support is the ``hops``-hop
    neighbourhood of the learned skeleton (2 hops contain the moral graph of any orientation), fitted by
    nodewise OLS. Same outputs as :func:`graph_null`, prefixed ``gg_``."""
    n, d = R.shape
    Rs = (R - R.mean(0)) / (R.std(0) + 1e-12)
    S = ((adj + adj.T) > 0).astype(int)
    np.fill_diagonal(S, 0)
    M = S.copy()
    P = S.copy()
    for _ in range(hops - 1):
        P = ((P @ S) > 0).astype(int)
        M = ((M + P) > 0).astype(int)
    np.fill_diagonal(M, 0)
    Theta = np.zeros((d, d))
    for j in range(d):
        nb = np.flatnonzero(M[j])
        if len(nb):
            b = np.linalg.lstsq(Rs[:, nb], Rs[:, j], rcond=None)[0]
            tau = np.var(Rs[:, j] - Rs[:, nb] @ b)
            Theta[j, nb] = -b / tau
        else:
            tau = np.var(Rs[:, j])
        Theta[j, j] = 1 / tau
    Theta = (Theta + Theta.T) / 2
    w = np.linalg.eigvalsh(Theta).min()
    if w <= 1e-6:
        Theta += (1e-3 - w) * np.eye(d)
    w, V = np.linalg.eigh(np.linalg.inv(Theta))
    L = V * np.sqrt(np.clip(w, 1e-8, None))
    rng = np.random.default_rng(seed)
    ev_obs = np.sort(np.linalg.eigvalsh(np.corrcoef(Rs, rowvar=False)))[::-1]
    null = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, d)) @ L.T, rowvar=False)))[::-1]
                     for _ in range(n_sim)])
    q95 = np.quantile(null, 0.95, axis=0)
    above = ev_obs > q95
    n_sp = int(np.argmin(above)) if not above.all() else d
    return dict(gg_top1_z=float((ev_obs[0] - null[:, 0].mean()) / (null[:, 0].std() + 1e-9)),
                gg_excess=float(ev_obs[0] - q95[0]), gg_n_spikes=n_sp)
