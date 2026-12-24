# When Equally Accurate Confounder Proxies Yield Different Causal Graphs

Code, configurations and results for the paper (in preparation).

> **Where to look:** the current code is on [`common-ground`](https://github.com/chrisahn99/causal-proxy/tree/common-ground), and the newest results are on the `experiments/bundle_A` to `bundle_E` branches. `main` does not have the paper's code yet.

## The question

A hidden common cause makes two variables look linked when neither causes the other. Ice-cream sales and sunburns rise together because of the sun, not because of each other.

A popular fix has two steps:

1. **Predict** the hidden cause from the observed data, with PCA, a VAE or an identifiable VAE (iVAE). This estimate is called a *proxy*.
2. **Subtract** it, by conditioning every independence test of a causal discovery algorithm (here PC) on the proxy.

Proxies are usually judged by two scores: how well they **recover** the hidden cause, and how much they **leak** the variables being tested. We ask:

> **Why do proxies with the same scores yield different causal graphs?**

## The answer in short

**The scores say how large the proxy's error is. The graph also depends on which way that error points.** The error co-varies with the tested variables, and the *sign* of that covariance enters every test. Neither score sees it. We call it the **signed coupling**.

- **Same scores, different graphs.** Mirroring a trained proxy's error keeps both scores unchanged, yet changes many test decisions and the resulting graph.
- **What the encoder saw sets the direction.** An encoder that uses all variables subtracts too much. One that never sees the tested pair ("leave-pair-out") subtracts too little. This holds even for a perfect encoder.
- **No single correction fixes both.** The rule that is exact for one case is wrong for the other, and can make the graph worse.

![Skeleton F1 of the trained, mirrored and zero-coupling proxies](https://raw.githubusercontent.com/chrisahn99/causal-proxy/common-ground/docs/signed_coupling/figures/fig_reflection.png)

*Graph quality (skeleton F1) for each proxy as trained ("native"), with its error mirrored ("reflected"), and with the coupling removed. Native and reflected proxies have the same recovery and leakage. 36 simulated linear worlds.*

**What we do not claim.** This is an explanation, not a new discovery method. Mirroring the error requires knowing the true hidden cause, so it is a measuring instrument that only works in simulation. The theory covers linear tests; in nonlinear worlds we show the effect by experiment. In linear worlds, low-rank-plus-sparse methods still beat every learned proxy we tested.

## Quick start

You need Python 3.10 to 3.14 on macOS or Linux (on Windows, use WSL).

```bash
git clone https://github.com/chrisahn99/causal-proxy.git && cd causal-proxy
git checkout common-ground
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[notebook,dev]"
pytest -q
```

Try the main experiment on one random seed (a few minutes):

```bash
python scripts/signed_study.py --config configs/signed_coupling/signed.yaml --out results/signed_demo --seeds 2100 --workers 4
```

The commands for the full study are in [SIGNED_COUPLING.md](https://github.com/chrisahn99/causal-proxy/blob/common-ground/docs/SIGNED_COUPLING.md). Other install routes are in [INSTALL.md](https://github.com/chrisahn99/causal-proxy/blob/common-ground/docs/INSTALL.md).

## Branches

| Branch | What it holds |
|---|---|
| [`common-ground`](https://github.com/chrisahn99/causal-proxy/tree/common-ground) | Shared code, protocol and main study. **Start here.** |
| [`experiments/bundle_A`](https://github.com/chrisahn99/causal-proxy/tree/experiments/bundle_A/docs/backlog) | The mirroring experiment on new worlds, sample sizes and graph types; untouched encoders with equal scores |
| [`experiments/bundle_B`](https://github.com/chrisahn99/causal-proxy/tree/experiments/bundle_B/docs/backlog) | Corrections, and checks of the predicted bias |
| [`experiments/bundle_C`](https://github.com/chrisahn99/causal-proxy/tree/experiments/bundle_C/docs/backlog) | Learned proxies against other methods, in linear worlds |
| [`experiments/bundle_D`](https://github.com/chrisahn99/causal-proxy/tree/experiments/bundle_D/docs/backlog) | Nonlinear worlds |
| [`experiments/bundle_E`](https://github.com/chrisahn99/causal-proxy/tree/experiments/bundle_E/docs/backlog) | The main study rebuilt from a clean clone on another computer |

The bundles will be merged back into `common-ground`. The remaining branches are earlier work, kept for the record.

## Finding your way around

| To… | Go to |
|---|---|
| Read the main study: protocol, results, limits | [docs/SIGNED_COUPLING.md](https://github.com/chrisahn99/causal-proxy/blob/common-ground/docs/SIGNED_COUPLING.md) |
| Read a plain-language report | [docs/reframing_report/reframing_report.pdf](https://github.com/chrisahn99/causal-proxy/blob/common-ground/docs/reframing_report/reframing_report.pdf) |
| See the shared data generator, methods and scoring rules | [docs/COMMON_GROUND.md](https://github.com/chrisahn99/causal-proxy/blob/common-ground/docs/COMMON_GROUND.md) |
| Run your own experiment | [docs/report/common_ground_guide.pdf](https://github.com/chrisahn99/causal-proxy/blob/common-ground/docs/report/common_ground_guide.pdf) |
| See every planned experiment and its command | [docs/BACKLOG.md](https://github.com/chrisahn99/causal-proxy/blob/common-ground/docs/BACKLOG.md) |
| Browse the paper's code | [src/cei_ivae/proxy/](https://github.com/chrisahn99/causal-proxy/tree/common-ground/src/cei_ivae/proxy) |

Results for each experiment are in `docs/backlog/<ID>/` on its bundle branch, usually with a short `NOTE.md` that gives the answer first. Raw outputs go to `results/`, which git ignores. Never commit real patient data.

## Where the project comes from

It began as a study of hidden confounding in gut-microbiome data using an iVAE followed by PC, which is why the Python package is called `cei_ivae`. That pipeline still works: see [PIPELINE.md](https://github.com/chrisahn99/causal-proxy/blob/common-ground/docs/PIPELINE.md), [GRAPH_CORPUS.md](https://github.com/chrisahn99/causal-proxy/blob/common-ground/docs/GRAPH_CORPUS.md) and [synthetic_microbiome/](https://github.com/chrisahn99/causal-proxy/tree/common-ground/synthetic_microbiome).

The iVAE follows Khemakhem, Kingma, Monti and Hyvärinen, *Variational Autoencoders and Nonlinear ICA: A Unifying Framework*, AISTATS 2020 ([arXiv:1907.04809](https://arxiv.org/abs/1907.04809)).
