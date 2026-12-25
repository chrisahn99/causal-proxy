"""One repeat of FCI and JCI-FCI on one job (index in the job list of the config), to measure how much the graphs move by themselves.

    PYTHONHASHSEED=<h> PYTHONPATH=src python docs/backlog/E10/repeat_one.py <job index> <out dir> <tag>

causal-learn iterates over Python sets of strings, whose order changes from one process to the next unless PYTHONHASHSEED is set."""
import os
import sys
import warnings

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

from cei_ivae.proxy.baselines import run_baseline  # noqa: E402
from cei_ivae.proxy.generator import ProxyDataConfig, make_dataset  # noqa: E402
from cei_ivae.proxy.scoring import score  # noqa: E402
from cei_ivae.proxy.sweep import expand_jobs, load_config  # noqa: E402

k, out, tag = int(sys.argv[1]), sys.argv[2], sys.argv[3]
job = expand_jobs(load_config("configs/backlog/E10_baselines_classical.yaml"))[k]
ds = make_dataset(ProxyDataConfig(**job["data"]), job["data_seed"])
old = np.load(f"results/backlog/E10/adj/{job['job_id']}.npz")
for m in ("fci", "jci_fci"):
    r = run_baseline(m, ds.X, ctx=ds.U[:, 1:], u=ds.u, ci_test="fisherz", alpha=0.01, max_k=3)
    s = score(ds.truth, r)
    same = np.array_equal(old[f"{m}|fisherz|0.01|1|none|marks"], np.asarray(r.marks).astype(np.int8))
    with open(f"{out}/{tag}_{k}_{m}.csv", "w") as fh:
        fh.write(f"{job['data']['hidden_children']},{len(ds.X)},{job['data_seed']},{m},{tag},{s['skel_f1']},{s['C_linked'] + s['O_linked']},"
                 f"{same},{np.asarray(r.marks).astype(np.int8).tobytes().hex()}\n")
