"""E19 regression tests. No network, no production outputs."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cei_ivae.benchmarks import chambers as ch
from cei_ivae.benchmarks.build import write_dataset
from cei_ivae.proxy.sweep import load_config, run_sweep
from cei_ivae.proxy.transfer import load_masked

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('e19', ROOT/'scripts/e19.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.fixture
def sources():
    if not all((ROOT/ch.RAW/f).exists() for f in (ch.ARCHIVE, ch.ADJ)):
        pytest.skip("Optional integration test needs the two local E19 files")
    return ch.sources(ROOT/ch.RAW, download=False)


def test_mask_and_truth(sources, tmp_path):
    frame, adj = sources
    graph, idx = ch.make_graph(frame, adj)
    assert len(set(idx)) == 1000
    assert np.array_equal(idx, ch.make_graph(frame, adj)[1])
    path = write_dataset(graph, tmp_path, [graph.names.index("red")]).with_suffix(".yaml")
    cli.verify_data(path)
    ds = load_masked(path)
    np.testing.assert_array_equal(ds.H.ravel(), frame["red"].to_numpy()[idx])
    assert not set(("red","timestamp","intervention","counter")) & set(pd.read_csv(path.with_suffix(".csv")))
    np.testing.assert_array_equal(ds.truth.D, adj.loc[ds.names,ds.names].to_numpy())
    assert len(np.unique(ds.u)) == 1


def test_reject_transpose_and_missing(sources):
    frame, adj = sources
    with pytest.raises(ValueError, match="orientation"):
        ch.make_graph(frame, adj.T)
    with pytest.raises(ValueError):
        ch.make_graph(frame.drop(columns=["red"]), adj)


def test_reject_corrupt_archive(tmp_path):
    (tmp_path/ch.ARCHIVE).write_bytes(b"partial")
    (tmp_path/ch.ADJ).write_text("a")
    with pytest.raises(ValueError, match="archive"):
        ch.sources(tmp_path, download=False)


def test_smoke_and_resume(sources, tmp_path):
    # Only node structure is real. Scores from these artificial values are meaningless.
    graph, _ = ch.make_graph(*sources)
    graph.X = np.random.default_rng(42).standard_normal((100, 20))
    write_dataset(graph, tmp_path/"input", [graph.names.index("red")])
    cfg = load_config(ROOT/cli.CFG)
    cfg["data"]["benchmarks"] = {"sets":["input"], "root":str(tmp_path)}
    cfg["discovery"]["max_k"] = 0
    cfg["proxies"][-1]["training"] = {"epochs":1}
    out = tmp_path/"out"
    jobs = run_sweep(cfg, out, workers=1)
    ids = set(jobs.job_id)
    cli.progress(out)
    assert cli.progress(out) == (ids, set())
    df = pd.read_csv(out/"runs.csv")
    scores, contrasts = cli.summarize(df, ids, n=100)
    assert (len(scores), len(contrasts)) == (13, 12)
    with pytest.raises(ValueError):
        cli.summarize(df.iloc[:-1], ids, n=100)
    with pytest.raises(ValueError):
        cli.summarize(df, ids)
    before = {p:p.stat().st_mtime_ns for p in (out/"parts").glob("*.csv")}
    run_sweep(cfg, out, workers=1)
    assert before == {p:p.stat().st_mtime_ns for p in before}
