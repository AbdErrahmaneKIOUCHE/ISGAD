"""Adapters of the HADAPT and LEADS reference implementations (skipped when they are not installed)."""

import numpy as np
import pytest

from conftest import edge_stream, random_graph


def _stream(rng, n=8, L=3):
    graphs = [random_graph(rng, 12, int(rng.integers(40, 80)), L, L) for _ in range(n)]
    return edge_stream(graphs, L), graphs


def test_hadapt_adapter_matches_hadapt(rng):
    pytest.importorskip("hadapt")
    from hadapt.embedding import histogram
    from hadapt.model import normalize

    from isgad.baselines.hadapt_adapter import HadaptFeatures, HadaptMethod

    es, _ = _stream(rng)
    train = [0, 1, 2, 3, 4]
    m = HadaptMethod(k=4, M=64).fit(es, train, {}, 0)
    f = m.features
    rec = {g: np.array([10, es.num_edges(g)]) for g in range(8)}
    sc = m.score_records(es, rec)
    for g in range(8):
        h = histogram(f.buckets(es, g), f.hasher)
        assert np.isclose(sc[g][-1], m.det.score(h[None, :])[0])
        h10 = histogram(f.buckets(es, g), f.hasher, 10)
        assert np.allclose(f.transform(es, {g: np.array([10])})[g][0], normalize(h10[None, :], "log")[0])


def test_leads_adapter_matches_leads_core(rng, tmp_path):
    pytest.importorskip("leads")
    from isgad.baselines.leads_adapter import LeadsFeatures, leads_core

    try:
        core = leads_core()
    except FileNotFoundError:
        pytest.skip("leads-core not built")
    if not core.exists():
        pytest.skip("leads-core not built")
    es, graphs = _stream(rng)
    path = tmp_path / "edges.tsv"
    with open(path, "w") as fh:
        for g in range(8):
            s, st, d, dt, et = es.edges(g)
            for a, b, c, e, f in zip(s, st, d, dt, et):
                fh.write(f"{a}\t{es.labels[b]}\t{c}\t{es.labels[e]}\t{es.labels[f]}\t{g}\n")
    feat = LeadsFeatures(M=5, edges_path=path, workdir=tmp_path / "work").fit(es, [0, 1, 2, 3], {"a": [0, 1, 2, 3]}, 0)
    X = feat.transform(es, {g: np.array([es.num_edges(g)]) for g in range(4)})
    for g in range(4):
        assert np.allclose(X[g][0], feat.train_vectors[g], atol=1e-9)
