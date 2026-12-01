"""Vocabulary baselines (isgad.vocab), out-of-fold training states, the "value" and standardised detectors, the tie
rule, d_B+ features, prototype graphs left out of the references and the per-graph records of the experiments."""

import json
import math

import numpy as np
import pytest

from conftest import edge_stream, random_graph
from isgad.branches import class_histogram, vertex_branches
from isgad.data import Dataset, GraphClass
from isgad.detectors import StageModel, StagewiseDetector, fold_assignment, quantize
from isgad.evaluation import binary_metrics, round_scores, stream_metrics
from isgad.experiment import Config, first_alarms, pre_completion, prepare, run, run_method
from isgad.features import GEDFeatures, HistFeatures, engine_supports
from isgad.vocab import NoveltyFeatures, TripleFeatures, branch_novelty


def _graphs(rng, n, L, nt=3, attack_label=None):
    out = []
    for i in range(n):
        g = random_graph(rng, int(rng.integers(2, 12)), int(rng.integers(5, 60)), nt, L, hub=i % 3 == 0)
        if attack_label is not None:  # a label never used by the benign graphs
            g[4][rng.integers(0, len(g[4]), 2)] = attack_label
        out.append(g)
    return out


def _reference_novelty(es, gids, g, k, L):
    """(#novel vertices, sum of novelty in edit units) of graph g after k edges, vocabulary = all branches of the
    complete graphs gids (no maximal elements, no memo)."""
    voc = [vertex_branches(*es.edges(h), L) for h in gids]
    vt = np.concatenate([v[1] for v in voc])
    V = np.concatenate([np.vstack([v[2] for v in voc]), np.vstack([v[3] for v in voc])], axis=1)
    _, t, ci, co = vertex_branches(*es.edges(g, k), L)
    nov = branch_novelty(vt, V, t, ci, co, L)
    return (nov > 0).sum(), nov.sum() / 2.0


def test_whitelist_counts_on_hand_made_graphs():
    # types: 0 = process, 1 = file, 2 = socket; edge labels 0..2
    vocab = ([0, 0], [0, 0], [1, 2], [1, 2], [0, 1])  # triples (0, 0, 1) and (0, 1, 2)
    test = ([0, 0, 0, 3, 0], [0, 0, 0, 2, 0], [1, 1, 1, 0, 2], [1, 1, 1, 0, 2], [0, 2, 2, 0, 1])
    # triples: (0,0,1) seen, (0,2,1) unseen, (0,2,1) unseen again, (2,0,0) unseen, (0,1,2) seen
    es = edge_stream([tuple(np.array(c) for c in vocab), tuple(np.array(c) for c in test)], 3)
    f = TripleFeatures("whitelist").fit(es, [0], {"a": [0]})
    X = f.transform(es, {1: np.arange(6)})[1]
    assert np.allclose(np.expm1(X), [[0, 0], [0, 0], [1, 1], [2, 1], [3, 2], [3, 2]])
    H = TripleFeatures("hist").fit(es, [0], {"a": [0]}).transform(es, {1: np.arange(6)})[1]
    assert H.shape == (6, 3) and np.allclose(H[1:].sum(axis=1), 1) and np.allclose(H[0], 0)
    assert np.allclose(H[:, 0] * np.maximum(np.arange(6), 1), [0, 0, 1, 2, 3, 3])  # unseen bucket first
    assert np.allclose(H[5], [3 / 5, 1 / 5, 1 / 5])


def test_maximal_branches_and_novelty_match_brute_force(rng):
    L = 4
    es = edge_stream(_graphs(rng, 30, L), L)
    train = list(range(8))
    nf = NoveltyFeatures().fit(es, train, {"a": train})
    vt, V = nf.vocabulary()
    # maximal elements: no kept branch dominates another one of the same type
    for t in np.unique(vt):
        W = V[vt == t]
        dom = (W[:, None, :] >= W[None, :, :]).all(axis=2)
        assert dom.sum() == len(W)
    rec = {g: np.arange(es.num_edges(g) + 1) for g in range(8, 30)}
    X = nf.transform(es, rec)
    for g in range(8, 30):
        assert (np.diff(X[g], axis=0) >= 0).all()  # monotone along the stream
        for k in range(0, es.num_edges(g) + 1, 3):
            assert np.allclose(np.expm1(X[g][k]), _reference_novelty(es, train, g, k, L))
    # a prefix of a vocabulary graph is not novel
    Xt = nf.transform(es, {g: np.arange(es.num_edges(g) + 1) for g in train})
    assert all(np.all(x == 0) for x in Xt.values())


def test_novelty_monotone_under_added_edges(rng):
    """Appending edges (e.g. benign padding) to a graph never lowers its novelty."""
    L = 4
    graphs = _graphs(rng, 12, L)
    es = edge_stream(graphs, L)
    nf = NoveltyFeatures().fit(es, list(range(6)), {"a": list(range(6))})
    for g in range(6, 12):
        pad = graphs[int(rng.integers(0, 6))]
        both = tuple(np.concatenate([graphs[g][i], pad[i] + (1000 if i in (0, 2) else 0)]) for i in range(5))
        es2 = edge_stream([graphs[g], both], L)
        n = es2.num_edges(0)
        a = nf.transform(es2, {0: np.array([n])})[0]
        b = nf.transform(es2, {1: np.array([n, es2.num_edges(1)])})[1]
        assert np.allclose(a[0], b[0]) and (b[1] >= b[0]).all()


@pytest.mark.parametrize("make", [lambda: TripleFeatures("whitelist"), lambda: TripleFeatures("hist"),
                                  lambda: NoveltyFeatures()])
def test_out_of_fold_states(rng, make):
    L = 5
    es = edge_stream(_graphs(rng, 18, L), L)
    train = list(range(12))
    folds = {int(g): f for g, f in fold_assignment(np.array(train), 3, 0).items()}
    feat = make().fit(es, train, {"a": train})
    rec = {g: np.unique(np.r_[0, 1, 5, es.num_edges(g)]) for g in train}
    Xo = feat.transform_oof(es, rec, folds)
    for g in train:
        others = [h for h in train if folds[h] != folds[g]]
        ref = make().fit(es, others, {"a": others})
        if isinstance(feat, TripleFeatures) and feat.mode == "hist":
            ref._full = feat._full  # same histogram columns, vocabulary of the other folds
            exp = ref._transform(es, {g: rec[g]}, feat.vocabulary(exclude=[h for h in train if folds[h] == folds[g]]))
        else:
            exp = ref.transform(es, {g: rec[g]})
        assert np.allclose(Xo[g], exp[g])
    # in-sample, every training state scores 0 (whitelist, novelty): the reason for the out-of-fold states
    if not (isinstance(feat, TripleFeatures) and feat.mode == "hist"):
        Xi = feat.transform(es, rec)
        assert all(np.all(x == 0) for x in Xi.values())


def test_fold_assignment_is_the_one_of_the_thresholds(rng):
    X = rng.normal(size=(30, 2))
    groups = np.arange(100, 130)
    m = StageModel("value", alpha=0.1, folds=4, seed=3).fit(X, groups)
    assert np.allclose(m.oof, X[:, 0])  # value: the first feature, no model
    assert m.threshold == pytest.approx(np.quantile(X[:, 0], 0.9))
    fa = fold_assignment(groups, 4, 3)
    assert sorted(fa) == list(groups) and set(fa.values()) == {0, 1, 2, 3}
    assert m.fold.tolist() == [fa[g] for g in groups]
    # a model fitted on a subset of the groups keeps the folds of the whole set when they are given
    sub = groups[::3]
    ms = StageModel("lof", k=3, alpha=0.1, folds=4, seed=3).fit(X[::3], sub, fa)
    assert ms.fold.tolist() == [fa[g] for g in sub]
    assert StageModel("lof", k=3, alpha=0.1, folds=4, seed=3).fit(X, groups, fa).threshold == \
        StageModel("lof", k=3, alpha=0.1, folds=4, seed=3).fit(X, groups).threshold
    with pytest.raises(ValueError):
        StageModel("lof", k=3, folds=4, seed=3).fit(X, groups, {g: 0 for g in sub})


def test_tie_rule(rng):
    X = rng.normal(size=(40, 3))
    Q = rng.normal(size=(15, 3))
    for kind in ("lof", "knn", "iforest", "value"):
        a = StageModel(kind, k=5, alpha=0.05, tie_rule=False).fit(X, np.arange(40))
        b = StageModel(kind, k=5, alpha=0.05, tie_rule=True).fit(X, np.arange(40))
        assert np.array_equal(b.score(Q), round_scores(a.score(Q)))
        assert np.array_equal(b.oof, round_scores(a.oof))
        assert b.threshold == pytest.approx(np.quantile(round_scores(a.oof), 0.95), abs=0)
        assert np.array_equal(round_scores(b.score(Q)), b.score(Q))  # idempotent
    # log LOF of points whose LOF is 1 up to floating-point noise: tied at 0
    one = StageModel("lof", k=3, tie_rule=True).fit(np.repeat(np.eye(2), 4, axis=0), np.arange(8))
    assert np.all(one.score(np.eye(2)) == 0)


def test_in_sample_graphs_are_the_prototypes(rng):
    L = 4
    es = edge_stream(_graphs(rng, 8, L), L)
    ged = GEDFeatures(m=2, kind="both", workers=1, prototypes=[3, 5]).fit(es, list(range(8)), {"a": list(range(8))})
    assert ged.in_sample() == [3, 5] and HistFeatures(ged).in_sample() == [3, 5]
    from isgad.bounds import RelaxFeatures

    assert RelaxFeatures(ged, "LMF").in_sample() == [3, 5]
    assert TripleFeatures().in_sample() == [] and NoveltyFeatures().in_sample() == []


def test_standardize_makes_lof_and_knn_scale_invariant(rng):
    X = rng.normal(size=(50, 3))
    Q = rng.normal(size=(10, 3)) * 2
    scale, shift = np.array([1000.0, 0.01, 5.0]), np.array([3.0, -1.0, 7.0])
    for kind in ("lof", "knn"):
        a = StageModel(kind, k=5, standardize=True).fit(X, np.arange(50))
        b = StageModel(kind, k=5, standardize=True).fit(X * scale + shift, np.arange(50))
        assert np.allclose(a.score(Q), b.score(Q * scale + shift))
        assert a.threshold == pytest.approx(b.threshold)
        c = StageModel(kind, k=5).fit(X * scale + shift, np.arange(50))
        assert not np.allclose(a.score(Q), c.score(Q * scale + shift))  # default unchanged: no z-scoring
        assert a.k_effective == 5


@pytest.mark.skipif(not engine_supports("onesided"), reason="StreamGED has no onesided option yet (contract C1)")
def test_ged_plus_features(rng):
    from isgad.branches import d_branch

    L = 4
    es = edge_stream(_graphs(rng, 10, L), L)
    feat = GEDFeatures(m=2, kind="plus", workers=1, prototypes=[0, 1]).fit(es, [0, 1, 2], {"a": [0, 1, 2]})
    rec = {g: np.unique(np.r_[0, 1, 4, es.num_edges(g)]) for g in range(2, 10)}
    X = feat.transform(es, rec)
    P = [class_histogram(*es.edges(p), L) for p in (0, 1)]
    for g, r in rec.items():
        for i, k in enumerate(r):
            G = class_histogram(*es.edges(g, int(k)), L)
            d = np.array([d_branch(G, p, onesided=True) for p in P]) / 2.0
            assert np.allclose(X[g][i], np.log1p(np.r_[d.min(), d]))
        assert (np.diff(X[g], axis=0) >= -1e-12).all()  # monotone
    Xp = feat.transform(es, {0: np.arange(es.num_edges(0) + 1)})[0]
    assert np.allclose(Xp[:, 0], 0) and np.allclose(Xp[:, 1], 0)  # prefixes of a prototype
    assert feat.in_sample() == [0, 1]  # hence left out of the reference states by the experiment


def _tiny_dataset(rng):
    L = 6
    benign = _graphs(rng, 20, L - 1)  # labels 0..L-2
    attack = _graphs(rng, 6, L - 1, attack_label=L - 1)
    es = edge_stream(benign + attack, L)
    ds = Dataset("tiny", [GraphClass("a", tuple(range(10))), GraphClass("b", tuple(range(10, 20))),
                          GraphClass("x", tuple(range(20, 26)), attack=True)], {"ALL": ["a", "b"]})
    return es, ds


PER_GRAPH = {"gid", "y", "group", "length", "stages", "score", "alarm", "static_score", "static_alarm"}


def _check_per_graph(entry, ds, es, test, stream=True):
    pg = entry["per_graph"]
    extra = {"stream_first_alarm_snapshot", "stream_first_alarm_edges"} if stream else set()
    assert set(pg) == PER_GRAPH | extra
    assert pg["gid"] == test
    assert pg["y"] == [int(ds.is_attack(g)) for g in test]
    assert pg["group"] == [ds.class_of[g].name for g in test]
    assert pg["length"] == [es.num_edges(g) for g in test]
    assert pg["stages"] == sorted(pg["stages"]) and pg["stages"][-1] <= max(pg["length"])
    assert set(pg["score"]) == set(pg["alarm"]) == {str(q) for q in pg["stages"]}
    for q in pg["stages"]:
        for n, s, a in zip(pg["length"], pg["score"][str(q)], pg["alarm"][str(q)]):
            assert (s is None) == (n < q) and (a is None) == (n < q)
            assert a in (None, 0, 1)
    assert len(pg["static_score"]) == len(pg["static_alarm"]) == len(test)
    assert pg["static_score"] == list(entry["static_scores"].values())  # the scores of the metrics, every digit


def _same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    return a == b


def _recompute_from_per_graph(entry, cfg, ds, es, stagewise=True):
    """Static, prefix, stream and pre-completion metrics recomputed from the per-graph records are those stored."""
    pg = entry["per_graph"]
    y = np.array(pg["y"], dtype=bool)
    st = binary_metrics(y, np.array(pg["static_alarm"]), np.array(pg["static_score"], dtype=float))
    assert all(_same(st[k], entry["static"][k]) for k in st)
    for q, m in entry["prefix"].items():
        b = binary_metrics(y, np.array(pg["alarm"][str(q)]), np.array(pg["score"][str(q)], dtype=float))
        assert all(_same(b[k], m[k]) for k in b), q
    if cfg.tie_rule:
        for q in pg["stages"]:
            v = np.array([s for s in pg["score"][str(q)] if s is not None], dtype=float)
            assert np.array_equal(round_scores(v), v)
    _, test, _, lengths, grid, layout = prepare(ds, es, cfg)
    first = np.array([-1 if s is None else s for s in pg["stream_first_alarm_snapshot"]])
    stored = entry["stream"]
    if stagewise:  # the stream is a function of the stage records
        S = {int(q): pg["score"][str(q)] for q in pg["stages"]}
        A = {int(q): pg["alarm"][str(q)] for q in pg["stages"]}

        def qs(gg, nn):
            return quantize(np.minimum(nn, lengths[np.asarray(gg, dtype=np.int64)]), grid)

        def score_at(gg, nn):
            return np.array([S[int(q)][int(i)] for i, q in zip(gg, qs(gg, nn))], dtype=float)

        def alarm_at(gg, nn):
            return np.array([A[int(q)][int(i)] for i, q in zip(gg, qs(gg, nn))], dtype=bool)

        sm = stream_metrics(y, layout.seen, layout.edges, lengths, score_at, None, alarm_at=alarm_at)
        for key in ("mean", "mean_before_first_attack_complete"):
            assert all(_same(sm[key][k], stored[key][k]) for k in sm[key]), key
        for key in ("attack_detected", "detection_delay_edges_median", "benign_ever_alarmed"):
            assert _same(sm[key], stored[key]), key
        assert np.array_equal(first_alarms(layout, alarm_at), first)
        pre = pre_completion(y, layout, lengths, alarm_at)
        assert all(_same(pre[k], stored[k]) for k in pre)
    # first alarms in the stream (every method): detection and delays of the stored stream metrics
    edges = np.array([-1 if s is None else s for s in pg["stream_first_alarm_edges"]])
    assert _same(float((first[y] >= 0).mean()), stored["attack_detected"])
    assert _same(float((first[~y] >= 0).mean()), stored["benign_ever_alarmed"])
    det = edges[y][edges[y] >= 0]
    assert _same(float(np.median(det)) if det.size else math.nan, stored["detection_delay_edges_median"])
    assert all(layout.seen[s, i] == e for i, (s, e) in enumerate(zip(first, edges)) if s >= 0)


def test_per_graph_records_and_vocabulary_experiment(rng, tmp_path, monkeypatch):
    es, ds = _tiny_dataset(rng)
    cfg = Config(subset="ALL", tau=0.5, seed=1, folds=3, snapshot_every=25)
    # the out-of-fold states and the out-of-fold thresholds use the same folds
    seen_folds = {"features": [], "models": []}
    orig_oof, orig_fit = TripleFeatures.transform_oof, StageModel.fit

    def spy_oof(self, es_, record, folds):
        seen_folds["features"].append(dict(folds))
        return orig_oof(self, es_, record, folds)

    def spy_fit(self, X, groups, folds=None):
        seen_folds["models"].append(dict(folds))
        return orig_fit(self, X, groups, folds)

    monkeypatch.setattr(TripleFeatures, "transform_oof", spy_oof)
    monkeypatch.setattr(StageModel, "fit", spy_fit)
    out = tmp_path / "wl.json"
    res = run(cfg, ds, es, TripleFeatures("whitelist"), cache=tmp_path / "cache", out_path=out,
              detectors=[("value", {}), ("knn", {"k": 1}), ("lof", {"k": 3})], verbose=False)
    monkeypatch.undo()
    train = res["split"]["train"]
    expected = {int(g): int(f) for g, f in fold_assignment(np.array(train), 3, 1).items()}
    assert seen_folds["features"] == [expected]
    assert seen_folds["models"] and all(f == expected for f in seen_folds["models"])
    js = json.loads(out.read_text())
    test = js["split"]["test"]
    assert set(js["detectors"]) == {"value", "knn_k1", "lof_k3"}
    assert js["config"]["detector_params"]["lof_k3"]["k"] == 3 and "k" not in js["config"]["detector_params"]["value"]
    assert js["config"]["tie_rule"] and js["config"]["exclude_prototypes"]
    assert js["reference"]["excluded"] == [] and js["reference"]["graphs"] == len(train)
    assert js["oof"]["folds"] == 3 and "engine" not in js
    for key in ("numba", "scikit-learn", "POT", "cpu"):
        assert key in js["environment"]
    for label, entry in js["detectors"].items():
        _check_per_graph(entry, ds, es, test)
        _recompute_from_per_graph(entry, cfg, ds, es)
        assert "attack_detected_before_first_attack_complete" in entry["stream"]
        assert "stream_rows" not in entry and entry["reference_graphs"] == len(train)
    assert js["detectors"]["lof_k3"]["k_effective"]["static"] <= 3
    # the attack label is unseen: every attack graph has a positive whitelist count, no benign graph does
    v = res["detectors"]["value"]["per_graph"]
    assert all((s > 0) == bool(y) for s, y in zip(v["static_score"], v["y"]))
    # the cache returns the same (out-of-fold) features
    again = run(cfg, ds, es, TripleFeatures("whitelist"), cache=tmp_path / "cache",
                detectors=[("value", {})], verbose=False)
    assert again["detectors"]["value"]["per_graph"] == v
    # the per-snapshot rows only on request
    rows = run(Config(**{**cfg.__dict__, "stream_rows": True}), ds, es, TripleFeatures("whitelist"),
               detectors=[("value", {})], verbose=False)
    assert len(rows["detectors"]["value"]["stream_rows"]) > 0
    # complete methods (own scores) store the same records
    from isgad.baselines.edgecount import EdgeCountMethod

    out2 = tmp_path / "ec.json"
    run_method(cfg, ds, es, EdgeCountMethod(), out_path=out2, verbose=False)
    js2 = json.loads(out2.read_text())
    _check_per_graph(js2["detectors"]["edgecount"], ds, es, js2["split"]["test"])
    _recompute_from_per_graph(js2["detectors"]["edgecount"], cfg, ds, es, stagewise=False)
    pg = js2["detectors"]["edgecount"]["per_graph"]
    for q in pg["stages"]:
        assert all(s is None or s == -q for s in pg["score"][str(q)])


def test_prototype_graphs_are_left_out_of_the_references(rng, tmp_path):
    es, ds = _tiny_dataset(rng)
    cfg = Config(subset="ALL", tau=0.5, seed=1, folds=3, snapshot_every=25)
    kinds = ["plus", "both"] if engine_supports("onesided") else ["both"]
    for kind in kinds:
        feat = GEDFeatures(m=2, kind=kind, workers=1)
        out = tmp_path / f"{kind}.json"
        res = run(cfg, ds, es, feat, cache=tmp_path / "cache", out_path=out, detectors=[("lof", {"k": 3})],
                  views={"all": None, "first": [0]}, view_detectors={"first": [("lof", {"k": 3}), ("value", {})]},
                  verbose=False)
        assert set(res["detectors"]) == {"all/lof_k3", "first/lof_k3", "first/value"}
        protos = sorted(feat.prototypes)
        train = res["split"]["train"]
        assert res["reference"]["excluded"] == protos and res["reference"]["graphs"] == len(train) - 2
        assert all(e["reference_graphs"] == len(train) - 2 for e in res["detectors"].values())
        # thresholds: the out-of-fold scores of the other training graphs, with the folds of all training graphs
        _, test, _, lengths, grid, _ = prepare(ds, es, cfg)
        rec = {g: np.unique(np.concatenate([grid[grid <= es.num_edges(g)], [es.num_edges(g)]])) for g in train}
        X = feat.transform(es, rec)
        if kind == "plus":  # d_B+ of a prototype (and of its prefixes) to itself is 0
            assert all(np.all(X[p][:, 0] == 0) for p in protos)
        refg = [g for g in train if g not in protos]
        folds = fold_assignment(np.array(train), 3, 1)
        ref = {}
        for q in res["detectors"]["all/lof_k3"]["thresholds"]:
            q = int(q)
            ref[q] = (np.vstack([X[g][np.searchsorted(rec[g], min(q, es.num_edges(g)))] for g in refg]),
                      np.array(refg))
        det = StagewiseDetector("lof", 3, 0.01, 3, 1, tie_rule=True).fit(ref, folds)
        for q, t in res["detectors"]["all/lof_k3"]["thresholds"].items():
            assert t == det.threshold(int(q))
        for entry in res["detectors"].values():
            _recompute_from_per_graph(entry, cfg, ds, es)
        js = json.loads(out.read_text())
        assert js["engine"]["from_cache"] is False and js["engine"]["edges"] > 0
        # the published protocol keeps them; a cache hit restores the engine statistics
        legacy = run(Config(**{**cfg.__dict__, "exclude_prototypes": False, "tie_rule": False}), ds, es, feat,
                     cache=tmp_path / "cache", detectors=[("lof", {"k": 3})], verbose=False)
        assert legacy["reference"]["excluded"] == [] and legacy["reference"]["graphs"] == len(train)
        assert legacy["engine"]["from_cache"] is True
        assert {k: legacy["engine"][k] for k in ("edges", "stats")} == {k: js["engine"][k] for k in ("edges", "stats")}
        _recompute_from_per_graph(legacy["detectors"]["lof_k3"], Config(**{**cfg.__dict__, "tie_rule": False}), ds,
                                  es)
