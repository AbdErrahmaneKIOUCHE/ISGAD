import numpy as np
import pytest

from conftest import edge_stream, random_graph
from isgad.branches import class_histogram
from isgad.data import streamspot
from isgad.detectors import StageModel, quantize, stages
from isgad.engine import make_bank
from isgad.features import prefix_stats
from isgad.splits import make_split, simulate


def test_prefix_stats_and_no_assignment_distance(rng):
    L = 4
    es = edge_stream([random_graph(rng, int(rng.integers(2, 10)), int(rng.integers(5, 40)), 3, L)
                      for _ in range(12)], L)
    protos = [class_histogram(*es.edges(g), L) for g in (0, 1)]
    bank = make_bank(protos, L)

    def key(bc, i):
        return (int(bc.vtype[i]), tuple(bc.cin[i]), tuple(bc.cout[i]))

    for g in range(2, 12):
        n = es.num_edges(g)
        base, ec, vc, hist = prefix_stats(es, g, np.arange(n + 1), bank)
        for k in range(n + 1):
            H = class_histogram(*es.edges(g, k), L)
            assert base[k, 0] == H.num_vertices and base[k, 1] == k and base[k, 2] == H.size
            for j, P in enumerate(protos):
                dG = {key(H, i): H.mult[i] for i in range(H.size)}
                dP = {key(P, i): P.mult[i] for i in range(P.size)}
                ref = sum(abs(dG.get(c, 0) - dP.get(c, 0)) * (2 + sum(c[1]) + sum(c[2])) for c in set(dG) | set(dP))
                assert hist[k, j] == ref


def test_splits_reproduce_hadapt():
    hadapt = pytest.importorskip("hadapt")
    from hadapt.config import Dataset as HD, load_config
    from hadapt.splits import make_split as hms
    from hadapt.stream import simulate as hsim
    from pathlib import Path

    import os

    cfg_path = Path(os.environ.get("HADAPT_CONFIG", "../hadapt/configs/streamspot.yaml"))
    if not cfg_path.exists():
        pytest.skip("HADAPT's StreamSpot configuration not found (set HADAPT_CONFIG)")
    cfg = load_config(str(cfg_path))
    hd, ds = HD(cfg), streamspot()
    for subset in ("ALL", "GFC", "YDC", "YDG"):
        for seed in range(3):
            a = make_split(ds, subset, 0.25, seed)
            b = hms(hd, dict(cfg["experiment"], subset=subset, seed=seed))
            assert a.train == b.train and a.test == b.test
    lengths = np.random.default_rng(0).integers(1000, 100000, 50)
    A = simulate(lengths, None, 10000, np.random.default_rng([0, 3]))
    B = hsim(lengths, None, 10000, np.random.default_rng([0, 3]))
    assert (A.seen == B.seen).all()


def test_stages_and_quantize():
    q = stages(100000)
    assert q[0] == 1 and (np.diff(q) > 0).all() and q[-1] <= 100000
    assert (quantize(q, q) == q).all()
    assert quantize(np.array([1, 17, 99999]), q).tolist() == [1, 16, q[q <= 99999][-1]]


def test_stage_model_thresholds(rng):
    X = rng.normal(size=(60, 3))
    m = StageModel("lof", k=5, alpha=0.05).fit(X, np.arange(60))
    assert np.isfinite(m.threshold)
    assert m.score(X[:3] + 100).min() > m.threshold  # far points are flagged
    one = StageModel("lof", k=5).fit(np.zeros((10, 2)), np.arange(10))  # identical reference states
    assert one.score(np.zeros((1, 2)))[0] == 0 and one.score(np.ones((1, 2)))[0] > 0
