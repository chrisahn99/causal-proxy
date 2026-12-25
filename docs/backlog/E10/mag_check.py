"""Post hoc check (not in READING_RULE.md): is FCI graded unfairly?   PYTHONPATH=src python docs/backlog/E10/mag_check.py

FCI does not promise "no direct edge" when it draws a -> b: in the graph it aims at (the MAG over X, hidden causes removed), two
variables that share a hidden cause are also joined by a -> b when a is an indirect cause of b. Our scoring calls that a false link.
This script builds the exact MAG of every world and gives (1) the score a perfect MAG would get, (2) how the links of FCI split."""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from cei_ivae.proxy import scoring
from cei_ivae.proxy.generator import ProxyDataConfig, make_dataset
from cei_ivae.proxy.sweep import expand_jobs, load_config

ROOT, OUT = Path("results/backlog/E10"), Path("docs/backlog/E10")


def true_mag(D, HC):
    """(directed, bidirected) boolean matrices of the MAG over X. u is conditioned on everywhere, so it is left out."""
    d, q = len(D), len(HC)
    G = nx.DiGraph()
    G.add_nodes_from(range(d + q))
    G.add_edges_from((int(a), int(b)) for a, b in np.argwhere(D))
    G.add_edges_from((d + int(l), int(j)) for l, j in np.argwhere(HC))
    anc = [{v for v in nx.ancestors(G, j) if v < d} for j in range(d)]
    dire, bid = np.zeros((d, d), bool), np.zeros((d, d), bool)
    for a in range(d):
        for b in range(a + 1, d):
            if nx.is_d_separator(G, {a}, {b}, (anc[a] | anc[b]) - {a, b}):
                continue                                          # adjacent iff not separated by the observed ancestors
            if a in anc[b]:
                dire[a, b] = True
            elif b in anc[a]:
                dire[b, a] = True
            else:
                bid[a, b] = bid[b, a] = True
    return dire, bid


rows, seen = [], {}
for job in expand_jobs(load_config("configs/backlog/E10_baselines_classical.yaml")):
    ds = make_dataset(ProxyDataConfig(**job["data"]), job["data_seed"])
    c, n, s = job["data"]["hidden_children"], len(ds.X), job["data_seed"]
    D, HC = np.asarray(ds.truth.D).astype(bool), ds.truth.hidden_children.astype(bool)
    dire, bid = true_mag(D, HC)
    i, j = np.triu_indices(len(D), 1)
    T = scoring.pair_classes(ds.truth)["T"]
    mdir, mbid = (dire | dire.T)[i, j], bid[i, j]
    assert (mdir | ~T).all()                                      # every true link is a directed edge of the MAG
    f1 = lambda link, true: 2 * (link & true).sum() / (link.sum() + true.sum())
    r = dict(c=c, n=n, seed=s, method="perfect MAG", links=mdir.sum(), f1=f1(mdir, T), f1_against_mag=1.0,
             mag_directed_not_T=(mdir & ~T).sum(), mag_bidirected=mbid.sum())
    rows.append(r)
    z = np.load(ROOT / "adj" / f"{job['job_id']}.npz")
    for key in [k for k in z.files if k.endswith("|marks")]:
        M = z[key]
        a, b = M[i, j], M[j, i]
        b2 = (a == 1) & (b == 1)
        link = (a != 0) & (b != 0) & ~b2
        rows.append(dict(c=c, n=n, seed=s, method={"fci": "FCI", "jci_fci": "JCI-FCI"}[key.split("|")[0]], links=link.sum(),
                         f1=f1(link, T), f1_against_mag=f1(link, mdir), false_links=(link & ~T).sum(),
                         false_but_directed_in_mag=(link & ~T & mdir).sum(), bidirected=b2.sum(),
                         bidirected_on_T=(b2 & T).sum(), bidirected_right=(b2 & mbid).sum(),
                         T_absent=(~link & ~b2 & T).sum(), T_total=T.sum(),
                         f1_adjacency_against_mag=f1(link | b2, mdir | mbid)))
d = pd.DataFrame(rows).astype({"seed": int})
t = d.drop(columns="seed").groupby(["c", "n", "method"]).mean().reset_index()
t.round(3).to_csv(OUT / "mag_check.csv", index=False)
print(t.round(2).to_string())
