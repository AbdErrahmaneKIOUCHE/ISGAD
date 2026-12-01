import numpy as np
import pytest

from conftest import edge_stream, random_graph
from isgad.bounds import (BOUNDS, RelaxFeatures, bank_classes, prefix_relaxations, relax_trajectories, relaxations,
                          relaxations_batch)
from isgad.branches import class_histogram, d_branch
from isgad.engine import make_bank
from isgad.features import GEDFeatures


def classes(edges, L):
    a = np.array(edges, dtype=np.int64).reshape(-1, 5).T
    return class_histogram(a[0], a[1], a[2], a[3], a[4], L)


def test_relaxations_are_lower_bounds_of_dB(rng):
    strict = dict.fromkeys(BOUNDS, 0)
    for _ in range(250):
        L, nt = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        G = classes(np.c_[random_graph(rng, int(rng.integers(1, 8)), int(rng.integers(1, 20)), nt, L,
                                       hub=bool(rng.random() < 0.3))], L)
        H = classes(np.c_[random_graph(rng, int(rng.integers(1, 8)), int(rng.integers(1, 20)), nt, L,
                                       hub=bool(rng.random() < 0.3))], L)
        dB = d_branch(G, H)  # POT network simplex, half units
        r = relaxations(G, H)
        assert r == relaxations(H, G)  # symmetric
        for k in BOUNDS:
            assert isinstance(r[k], int) and 0 <= r[k] <= dB, (k, r, dB)
            strict[k] += r[k] < dB
        assert r["SIZE"] <= r["LMF"] <= r["MLB"] and r["SIZE"] <= r["DLB"]
        assert relaxations(G, G) == dict.fromkeys(BOUNDS, 0)
    assert all(v > 0 for v in strict.values())  # none of them is d_B


def test_exact_small_cases():
    # one edge relabelled: d_B = 1 edit (2 half units)
    G, P = classes([(0, 0, 1, 1, 0)], 2), classes([(0, 0, 1, 1, 1)], 2)
    assert d_branch(G, P) == 2
    assert relaxations(G, P) == {"SIZE": 0, "LMF": 2, "CPT": 2, "DLB": 0, "MLB": 2}
    # empty graph against a path of 3 vertices and 2 edges: d_B = |V| + |E| = 5
    E = class_histogram(*(np.zeros(0, np.int64),) * 5, 1)
    P = classes([(0, 0, 1, 0, 0), (1, 0, 2, 0, 0)], 1)
    assert d_branch(E, P) == 10
    assert relaxations(E, P) == {"SIZE": 10, "LMF": 10, "CPT": 6, "DLB": 10, "MLB": 10}
    # the same coordinate marginals with a different joint: MLB misses the out-degrees {1, 1} vs {2, 0} of the two
    # type-0 vertices (one out-edge of G x2 must move to x1), DLB and CPT see it
    G = classes([(0, 0, 2, 1, 0), (1, 0, 3, 1, 1), (4, 2, 0, 0, 2)], 3)
    P = classes([(0, 0, 2, 1, 0), (0, 0, 3, 1, 1), (4, 2, 1, 0, 2)], 3)
    assert d_branch(G, P) == 2
    assert relaxations(G, P) == {"SIZE": 0, "LMF": 0, "CPT": 2, "DLB": 2, "MLB": 1}


def test_batch_equals_pairs(rng):
    L = 3
    states = [classes(np.c_[random_graph(rng, 6, int(rng.integers(1, 25)), 3, L)], L) for _ in range(5)]
    protos = [classes(np.c_[random_graph(rng, 6, int(rng.integers(1, 25)), 3, L, hub=True)], L) for _ in range(3)]
    out = relaxations_batch(states, protos)
    out_bank = relaxations_batch(states, make_bank(protos, L))
    for i, g in enumerate(states):
        for j, p in enumerate(protos):
            r = relaxations(g, p)
            for k in BOUNDS:
                assert out[k][i, j] == r[k] == out_bank[k][i, j]
    assert [b.num_vertices for b in bank_classes(make_bank(protos, L))] == [p.num_vertices for p in protos]


def test_stream_matches_classes(rng):
    for _ in range(25):
        L, nt = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        graphs = [random_graph(rng, int(rng.integers(2, 12)), int(rng.integers(5, 50)), nt, L,
                               hub=bool(rng.random() < 0.4)) for _ in range(3)]
        es = edge_stream(graphs, L)
        protos = [class_histogram(*graphs[0], L), class_histogram(*[a[:6] for a in graphs[1]], L)]
        bank = make_bank(protos, L)
        for gid in range(3):
            rec = np.arange(es.num_edges(gid) + 1)
            vals, sizes = prefix_relaxations(es, gid, rec, bank)
            for i, n in enumerate(rec):
                st = class_histogram(*es.edges(gid, int(n)), L)
                assert sizes[i, 0] == st.num_vertices and sizes[i, 1] == st.num_edges
                ref = relaxations_batch([st], protos)
                for b, k in enumerate(BOUNDS):
                    np.testing.assert_array_equal(vals[i, b], ref[k][0])
        # a graph against itself: every bound is 0 once it is complete
        vals, _ = prefix_relaxations(es, 0, np.array([es.num_edges(0)]), bank)
        assert np.all(vals[0, :, 0] == 0)
        # a subset of the bounds (without the class pass when CPT is not asked), and all graphs at once
        rec = {g: np.unique(np.r_[0, 3, es.num_edges(g)]) for g in range(3)}
        tr = relax_trajectories(es, bank, rec, ("mlb", "LMF"), workers=1)
        for g, r in rec.items():
            full, sizes = prefix_relaxations(es, g, r, bank)
            np.testing.assert_array_equal(tr[g].values, full[:, [4, 1], :])
            np.testing.assert_array_equal(tr[g].sizes, sizes)
            np.testing.assert_array_equal(tr[g].record_at, r)
    with pytest.raises(ValueError):
        prefix_relaxations(es, 0, np.array([3, 2]), bank)


def test_record_points_out_of_range_raise(rng):
    L = 2
    graphs = [random_graph(rng, 6, 20, 2, L) for _ in range(2)]
    es = edge_stream(graphs, L)
    bank = make_bank([class_histogram(*graphs[0], L)], L)
    n = es.num_edges(1)
    for rec in ([5, n + 1], [-1, 5], [-1]):
        with pytest.raises(ValueError):
            prefix_relaxations(es, 1, np.array(rec), bank)
        with pytest.raises(ValueError):
            relax_trajectories(es, bank, {1: np.array(rec)}, workers=1)
    # duplicates and disorder are merged as in isgad.embed.trajectories; the valid rows are unchanged
    tr = relax_trajectories(es, bank, {1: np.array([n, 5, 5])}, workers=1)[1]
    ref, _ = prefix_relaxations(es, 1, np.array([5, n]), bank)
    np.testing.assert_array_equal(tr.record_at, [5, n])
    np.testing.assert_array_equal(tr.values, ref)


def _fitted_ged(rng, L=3):
    graphs = [random_graph(rng, int(rng.integers(4, 15)), int(rng.integers(10, 60)), 3, L, hub=bool(i % 2))
              for i in range(6)]
    es = edge_stream(graphs, L)
    ged = GEDFeatures(m=2, kind="both", workers=1, prototypes=[0, 3])
    ged.fit(es, [0, 1, 2, 3], {"a": [0, 1], "b": [2, 3]})
    return es, ged


def test_relax_features(rng):
    es, ged = _fitted_ged(rng)
    protos = [class_histogram(*es.edges(p), es.L) for p in ged.prototypes]
    record = {g: np.unique(np.r_[1, 2, 5, 9, es.num_edges(g)]) for g in range(6)}
    for bound in BOUNDS:
        f = RelaxFeatures(ged, bound.lower(), workers=1)
        assert f.describe()["bound"] == bound and f.describe()["prototypes"] == [0, 3]
        X = f.transform(es, record)
        for g, r in record.items():
            assert X[g].shape == (r.size, 2 * ged.m)
            states = [class_histogram(*es.edges(g, int(n)), es.L) for n in r]
            sizes = np.array([[s.num_vertices, s.num_edges] for s in states])
            relax = relaxations_batch(states, protos)[bound]
            dB = np.array([[d_branch(s, p) for p in protos] for s in states])
            np.testing.assert_allclose(X[g], ged.from_raw(relax, sizes))
            assert np.all(X[g] <= ged.from_raw(dB, sizes) + 1e-12)  # both coordinates grow with the distance
            if bound == "SIZE":
                assert np.all(X[g][:, ged.m:] == 0)  # no residual
    for kind in ("norm", "resid"):
        X = RelaxFeatures(ged, "MLB", kind=kind, workers=1).transform(es, record)
        assert all(x.shape == (record[g].size, ged.m) for g, x in X.items())
    # parallel workers give the same states
    a = RelaxFeatures(ged, "DLB", workers=1).transform(es, record)
    b = RelaxFeatures(ged, "DLB", workers=2).transform(es, record)
    assert all(np.array_equal(a[g], b[g]) for g in record)
    with pytest.raises(ValueError):
        RelaxFeatures(ged, "BRANCH")
    with pytest.raises(ValueError):  # a record point beyond the graph is an error, not a row of zeros
        RelaxFeatures(ged, "MLB", workers=1).transform(es, {1: np.array([1, es.num_edges(1) + 1])})


def test_relax_features_timing_and_notes(rng):
    es, ged = _fitted_ged(rng)
    record = {g: np.unique(np.r_[1, 4, es.num_edges(g)]) for g in range(6)}
    f = RelaxFeatures(ged, "MLB", workers=1)
    assert not f.stats  # nothing computed yet
    f.transform(es, record)
    # isgad.experiment stores seconds / edges only when stats is non-empty
    assert f.stats == {"graphs": 6, "states": sum(r.size for r in record.values()), "prototypes": 2}
    assert f.edges == sum(es.num_edges(g) for g in range(6)) and f.seconds > 0
    # the degenerate residual views of SIZE and CPT are flagged in the description (and only those)
    for bound in BOUNDS:
        for kind in ("norm", "resid", "both"):
            d = RelaxFeatures(ged, bound, kind=kind).describe()
            assert ("note" in d) == (bound in ("SIZE", "CPT") and kind != "norm")


def test_relax_features_fit_uses_ged_prototypes(rng):
    es, ged = _fitted_ged(rng)
    fresh = GEDFeatures(m=2, kind="both", workers=1, prototypes=[0, 3])
    f = RelaxFeatures(fresh, "CPT", workers=1).fit(es, [0, 1, 2, 3], {"a": [0, 1], "b": [2, 3]})
    assert fresh.bank is not None and f.bank is fresh.bank
    assert np.array_equal(fresh.bank.mult, ged.bank.mult)
