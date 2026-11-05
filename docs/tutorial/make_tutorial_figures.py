#!/usr/bin/env python
"""Generate the figures / LaTeX tables of the graph-corpus tutorial from a real corpus.

    python scripts/make_synthetic_corpus.py --out data/synthetic_corpus
    python scripts/run_graph_grid.py --data data/synthetic_corpus --grid configs/grids/quick.yaml --out results/tutorial_corpus
    python docs/tutorial/make_tutorial_figures.py --corpus results/tutorial_corpus
    cd docs/tutorial && latexmk -pdf graph_corpus_tutorial.tex
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cei_ivae.failure_modes import CorpusStore, GridSpec, design_points, load_graph  # noqa: E402
from cei_ivae.failure_modes.strategies import expand_aux_strategies  # noqa: E402
from cei_ivae.plotting import plot_graph  # noqa: E402

HERE = Path(__file__).parent
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
AUX_ORDER = ["none", "all", "top1:hetero", "top1:mi", "bottom1:hetero", "random1"]
LAT_ORDER = ["fixed:2", "elbo:1-5", "pca:0.8"]


def tex_escape(s) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def grid_table(grid_path: Path, out: Path, n_candidates: int = 4):
    g = GridSpec.from_yaml(grid_path)
    cands = [f"c{i + 1}" for i in range(n_candidates)]
    aux_vals = expand_aux_strategies(g.aux, cands)
    pts = design_points(g, aux_vals)
    rows = [("u (aux)", g.aux), ("latent dim k", g.latent_dim), ("iVAE preset", g.ivae), ("PC $\\alpha$", g.alpha),
            ("CI test", g.indep_test), ("tiers", g.use_tiers), ("max\\_k", g.max_k), ("seed", g.seeds)]
    lines = [r"\begin{tabular}{@{}lp{9.2cm}r@{}}", r"\toprule", r"axis & values & \# \\", r"\midrule"]
    for name, vals in rows:
        n = len(aux_vals) if name.startswith("u") else len(vals)
        lines.append(f"{name} & \\texttt{{{tex_escape(', '.join(map(str, vals)))}}} & {n} \\\\")
    lines += [r"\midrule",
              f"\\multicolumn{{2}}{{@{{}}l}}{{design \\texttt{{{tex_escape(g.design)}}} "
              f"(with {n_candidates} u-candidates)}} & \\textbf{{{len(pts)}}} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines))
    return len(pts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="results/tutorial_corpus")
    p.add_argument("--out", default=str(HERE / "figures"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    store = CorpusStore(a.corpus)
    led = store.ledger()
    ok = led[led.status == "ok"].copy()
    ok["dataset"] = ok.dataset_name.str.replace("_s0", "", regex=False)
    cards = {json.loads(f.read_text())["dataset_id"]: json.loads(f.read_text())
             for f in (Path(a.corpus) / "datasets").glob("*.json")}

    # --- grid tables ------------------------------------------------------------------
    sizes = {name: grid_table(Path("configs/grids") / f"{name}.yaml", out / f"grid_{name}.tex")
             for name in ["quick", "ofat", "standard", "full"]}

    # --- headline numbers ---------------------------------------------------------------
    n_trainings = ok.drop_duplicates(["dataset_id", "aux_columns", "latent_dim", "ivae_preset", "seed"]).shape[0]
    stats = dict(ndatasets=ok.dataset_id.nunique(), nruns=len(led), nok=len(ok), ntrain=n_trainings,
                 runsquick=sizes["quick"], runsofat=sizes["ofat"], runsstandard=sizes["standard"],
                 runsfull=sizes["full"], trainmin=f"{ok.drop_duplicates(['dataset_id','aux_columns','latent_dim','ivae_preset','seed']).train_s.sum() / 60:.1f}")
    (out / "stats.tex").write_text("\n".join(f"\\newcommand{{\\stat{k}}}{{{v}}}" for k, v in stats.items()))

    # --- resolved u per dataset x strategy -------------------------------------------------
    res_u = (ok.drop_duplicates(["dataset", "aux_strategy"]).pivot(index="dataset", columns="aux_strategy",
                                                                    values="aux_columns").fillna("--"))
    res_u = res_u[[c for c in AUX_ORDER if c in res_u.columns]]
    lines = [r"\begin{tabular}{@{}l" + "l" * res_u.shape[1] + "@{}}", r"\toprule",
             "dataset & " + " & ".join(f"\\texttt{{{tex_escape(c)}}}" for c in res_u.columns) + r" \\", r"\midrule"]
    for ds, row in res_u.iterrows():
        cells = [tex_escape(v.replace("age+age_group+diet+sex", "all 4")) if v else "--" for v in row]
        lines.append(f"{tex_escape(ds)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "resolved_aux.tex").write_text("\n".join(lines))

    # --- resolved k heatmap ----------------------------------------------------------------
    k = ok.pivot_table(index="dataset", columns="latent_strategy", values="latent_dim", aggfunc="median")
    k = k[[c for c in LAT_ORDER if c in k.columns]]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.imshow(k.values, cmap="Blues", vmin=0, vmax=k.values.max() + 1, aspect="auto")
    for i in range(k.shape[0]):
        for j in range(k.shape[1]):
            ax.text(j, i, f"{k.values[i, j]:.0f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(k.shape[1]), k.columns)
    ax.set_yticks(range(k.shape[0]), k.index)
    ax.set_title("resolved latent dimension $k$")
    plt.tight_layout(); plt.savefig(out / "resolved_k.pdf"); plt.close()

    # --- u-candidate scores for two contrasting datasets --------------------------------------
    pick = [c for c in cards.values() if c["name"].startswith(("baseline", "weak_aux"))]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.4), sharey=False)
    for ax, score in zip(axes, ["hetero", "mi"]):
        w = 0.38
        for i, c in enumerate(sorted(pick, key=lambda c: c["name"])):
            s = c["aux_candidate_scores"]
            ax.bar(np.arange(len(s)) + (i - 0.5) * w, [s[x][score] for x in s], w, label=c["name"].replace("_s0", ""))
        ax.set_xticks(range(len(s)), list(s))
        ax.set_title(f"score: {score}")
    axes[0].legend(frameon=False)
    plt.tight_layout(); plt.savefig(out / "candidate_scores.pdf"); plt.close()

    # --- variability of graphs across configurations --------------------------------------
    order = ok.groupby("dataset").n_edges_observed.median().sort_values().index
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.boxplot([ok[ok.dataset == d].n_edges_observed for d in order], tick_labels=list(order), showfliers=True)
    ax.set_ylabel("# observed–observed edges")
    ax.set_title("same dataset, different configurations $\\Rightarrow$ different graphs")
    plt.tight_layout(); plt.savefig(out / "edges_box.pdf"); plt.close()

    piv = ok.pivot_table(index="aux_strategy", columns="latent_strategy", values="n_edges_observed", aggfunc="mean")
    piv = piv.loc[[c for c in AUX_ORDER if c in piv.index], [c for c in LAT_ORDER if c in piv.columns]]
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    im = ax.imshow(piv.values, cmap="Oranges", aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.1f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(piv.shape[1]), piv.columns)
    ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.set_title("mean # observed edges (all datasets)")
    plt.colorbar(im, ax=ax, fraction=0.04)
    plt.tight_layout(); plt.savefig(out / "edges_by_strategy.pdf"); plt.close()

    # --- one example graph -----------------------------------------------------------------------
    ex = ok[(ok.dataset == "baseline") & (ok.aux_strategy == "top1:hetero") & (ok.latent_strategy == "elbo:1-5")
            & (ok.alpha == 0.01)].iloc[0]
    run_dir = Path(a.corpus) / ex.run_dir
    g = load_graph(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    lat = meta["resolved"]["latent_names"]
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    plot_graph(g.adj, g.names, latent_names=lat, ax=ax, title="")
    plt.tight_layout(); plt.savefig(out / "example_graph.pdf"); plt.close()
    (out / "example_run.tex").write_text("\n".join([
        f"\\newcommand{{\\exrun}}{{{ex.run_id}}}",
        f"\\newcommand{{\\exdataset}}{{{tex_escape(ex.dataset_id)}}}",
        f"\\newcommand{{\\exu}}{{{tex_escape(ex.aux_columns)}}}",
        f"\\newcommand{{\\exk}}{{{int(ex.latent_dim)}}}",
    ]))
    snippet = {k: meta[k] for k in ["run_id", "status", "config"]}
    snippet["resolved"] = {k: meta["resolved"][k] for k in ["aux_columns", "aux_dim", "aux_details", "latent_dim",
                                                            "latent_details", "max_k"]}
    snippet["resolved"]["aux_details"]["scores"] = {c: round(v, 3) for c, v in snippet["resolved"]["aux_details"]["scores"].items()}
    snippet["resolved"]["latent_details"]["probe_neg_elbo"] = {c: round(v, 2) for c, v in snippet["resolved"]["latent_details"]["probe_neg_elbo"].items()}
    d = meta["diagnostics"]["ivae"]
    snippet["diagnostics"] = {"ivae": {"best_val_neg_elbo": round(d["best_val_neg_elbo"], 3),
                                       "kl_per_unit": [round(x, 2) for x in d["kl_per_unit"]],
                                       "active_units": d["active_units"], "...": "..."},
                              "aux": meta["diagnostics"]["aux"]}
    snippet["graph"] = {k: v for k, v in meta["graph"].items() if k != "files"}
    import re
    txt = json.dumps(snippet, indent=1)
    # collapse innermost {...} / [...] blocks of scalars onto one line (compact listing)
    for _ in range(3):
        txt = re.sub(r"[\[{]\n\s*([^\[\]{}]*?)\n\s*[\]}]",
                     lambda m: (m.group(0)[0] + " " + re.sub(r"\n\s*", " ", m.group(1)) + " " + m.group(0)[-1])
                     if len(m.group(1)) < 110 else m.group(0), txt)
    (out / "example_meta.json").write_text(txt)

    # --- ledger excerpt ---------------------------------------------------------------------------
    cols = ["run_id", "dataset_name", "aux_strategy", "aux_columns", "latent_strategy", "latent_dim", "alpha",
            "n_edges_observed", "n_edges_latent"]
    exc = (ok[(ok.dataset == "baseline") & (ok.alpha == 0.01)]
           .sort_values(["aux_strategy", "latent_strategy"]).groupby("aux_strategy").head(2)[cols].head(10))
    head = ["run\\_id", "dataset", "aux", "u", "k-strategy", "k", "$\\alpha$", "obs", "lat"]
    lines = [r"\begin{tabular}{@{}lllllrrrr@{}}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    for _, r in exc.iterrows():
        u = r.aux_columns if isinstance(r.aux_columns, str) else "--"
        u = "all 4" if u.count("+") == 3 else u
        lines.append(" & ".join([f"\\texttt{{{r.run_id[:8]}}}", tex_escape(r.dataset_name), f"\\texttt{{{tex_escape(r.aux_strategy)}}}",
                                 tex_escape(u), f"\\texttt{{{tex_escape(r.latent_strategy)}}}", str(int(r.latent_dim)),
                                 f"{r.alpha:g}", str(int(r.n_edges_observed)), str(int(r.n_edges_latent))]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "ledger_excerpt.tex").write_text("\n".join(lines))

    # --- descriptors table --------------------------------------------------------------------------
    rows = []
    for c in sorted(cards.values(), key=lambda c: c["name"]):
        dd = c["descriptors"]
        rows.append(f"{tex_escape(c['name'].replace('_s0', ''))} & {dd['n_samples']} & {dd['n_observed']} & "
                    f"{dd['mean_abs_corr']:.2f} & {dd['corr_condition_number']:.0f} & {dd['mean_excess_kurtosis']:.2f} \\\\")
    (out / "descriptors.tex").write_text("\n".join([
        r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"dataset & $n$ & $p$ & mean $|\rho|$ & cond. & kurtosis \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]))
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
