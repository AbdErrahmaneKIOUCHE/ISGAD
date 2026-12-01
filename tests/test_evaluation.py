import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score, roc_curve

from isgad.evaluation import (auc, auc_by_group, bootstrap_ci, bootstrap_ci_runs, first_alarm, graph_alarm_metrics,
                              rate_by_group, round_scores, tpr_at_fpr)


def test_round_scores_tie_rule(rng):
    s = round_scores([1.23456789, -1.0735021172e-4, -1.0735019454e-4, 2.2e-16, -1.1e-16, 0.0, 0.0012651529,
                      0.0012821427, np.nan, np.inf, -np.inf])
    assert s[:8].tolist() == [1.23457, -0.000107, -0.000107, 0.0, 0.0, 0.0, 0.001265, 0.001282]
    assert np.isnan(s[8]) and s[9] == np.inf and s[10] == -np.inf
    assert not np.signbit(s[3:6]).any()  # -1.1e-16 -> +0.0
    # two states whose scores differ by 1.7e-11 decide the AUC at full precision, not with the tie rule
    y, raw = [0, 0, 1, 1], [-1.0735021172e-4, -1.0735021172e-4, -1.0735019454e-4, -1.0735019454e-4]
    assert auc(y, raw) == 1.0 and auc(y, round_scores(raw)) == 0.5
    assert tpr_at_fpr(y, raw, (0.0,)) == {0.0: 1.0} and tpr_at_fpr(y, round_scores(raw), (0.0,)) == {0.0: 0.0}
    # idempotent, and the same from the unrounded scores and from the 6-significant-digit records of isgad.experiment
    x = rng.choice([-1, 1], 5000) * 10.0 ** rng.uniform(-20, 4, 5000)
    r = round_scores(x)
    assert np.array_equal(round_scores(r), r)
    assert np.array_equal(round_scores([float(f"{v:.6g}") for v in x]), r)
    assert np.array_equal(round_scores(x, significant=6, decimals=None), [float(f"{v:.6g}") for v in x])
    assert round_scores(x.reshape(50, 100)).shape == (50, 100)


def test_auc_hand_computed_and_sklearn(rng):
    # attack 0.35 beats one benign graph out of two, attack 0.8 beats both: 3 / 4
    assert auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert auc([0, 1], [1.0, 1.0]) == 0.5  # ties count 1/2
    assert math.isnan(auc([1, 1], [0.0, 1.0]))
    for t in range(200):
        n = int(rng.integers(2, 50))
        y = rng.random(n) < 0.4
        if y.all() or not y.any():
            continue
        s = rng.integers(0, 5, n).astype(float) if t % 2 else rng.normal(size=n)
        assert abs(auc(y, s) - roc_auc_score(y, s)) < 1e-12


def test_auc_by_group():
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    s = [1, 2, 3, 4, 5, 6, 0, 2.5]
    g = ["b", "b", "b", "b", "A", "A", "B", "B"]
    # A beats every benign graph; B: 0 beats none, 2.5 beats two of four -> (0 + 2) / 8
    assert auc_by_group(y, s, g) == {"A": 1.0, "B": 0.25}
    assert auc(y, s) == (4 + 4 + 0 + 2) / 16


def test_tpr_at_fpr_hand_computed_and_roc():
    y = [0] * 10 + [1] * 4
    s = list(range(1, 11)) + [10.5, 9.5, 8.5, 0]
    # 1 false alarm out of 10 allowed at 10 % FPR: threshold above the 2nd highest benign score (9)
    r = tpr_at_fpr(y, s, (0.0, 0.05, 0.1, 0.25))
    assert r == {0.0: 0.25, 0.05: 0.25, 0.1: 0.5, 0.25: 0.75}
    # ties at the threshold: alarming the attack scored 5 would also alarm three benign graphs
    assert tpr_at_fpr([0, 0, 0, 0, 1, 1], [1, 5, 5, 5, 5, 6], (0.25,)) == {0.25: 0.5}
    rng = np.random.default_rng(1)
    for _ in range(100):
        n = int(rng.integers(3, 60))
        yy = rng.random(n) < 0.3
        if yy.all() or not yy.any():
            continue
        ss = rng.integers(0, 8, n).astype(float)
        fpr, tpr, _ = roc_curve(yy, ss, drop_intermediate=False)
        for f in (0.0, 0.01, 0.05, 0.2, 0.5, 1.0):
            assert tpr_at_fpr(yy, ss, (f,))[f] == pytest.approx(tpr[fpr <= f + 1e-12].max())


def test_rate_by_group():
    assert rate_by_group([1, 0, np.nan, 1], ["a", "a", "a", "b"]) == {"a": 0.5, "b": 1.0}


def test_bootstrap_ci_stratified():
    y = np.array([0, 0, 0, 0, 1, 1, 1])
    g = np.array(["a", "a", "b", "b", "x", "x", "x"])
    s = np.array([0.0, 1.0, 0.2, 0.4, 2.0, 3.0, 5.0])
    # the group sizes are kept by every resample
    est, lo, hi = bootstrap_ci(y, s, g, lambda y_, s_, g_: np.array([np.sum(g_ == "a"), np.sum(g_ == "x")]), 200)
    assert est.tolist() == lo.tolist() == hi.tolist() == [2, 3]
    # attacks always above benign graphs: AUC 1 in every resample
    assert bootstrap_ci(y, s, g, lambda y_, s_, g_: auc(y_, s_), 200) == (1.0, 1.0, 1.0)
    # mean of the two scores of group a: resample means 0, 1/2, 1 with probabilities 1/4, 1/2, 1/4
    est, lo, hi = bootstrap_ci(y, s, g, lambda y_, s_, g_: s_[g_ == "a"].mean(), 2000, seed=3)
    assert (est, lo, hi) == (0.5, 0.0, 1.0)
    assert bootstrap_ci(y, s, g, lambda y_, s_, g_: s_[g_ == "a"].mean(), 500, seed=3, level=0.4)[1:] == (0.5, 0.5)
    # deterministic for a seed
    stat = lambda y_, s_, g_: auc(y_, s_ - (g_ == "x") * 2.5)  # noqa: E731
    assert bootstrap_ci(y, s, g, stat, 300, seed=7) == bootstrap_ci(y, s, g, stat, 300, seed=7)


def test_bootstrap_ci_runs_shared_resampling():
    rng = np.random.default_rng(0)
    gid = np.arange(12)
    y = gid >= 8
    g = np.where(gid < 4, "a", np.where(gid < 8, "b", "x"))
    s = rng.normal(size=12) + y
    stat = lambda y_, s_, g_: auc(y_, s_)  # noqa: E731
    one = bootstrap_ci_runs([(gid, y, s, g)], stat, 300)
    # two copies of the same run share their resamples: same mean and interval as one run
    assert bootstrap_ci_runs([(gid, y, s, g), (gid, y, s, g)], stat, 300) == one
    # the resamples do not depend on the order of the graphs
    p = rng.permutation(12)
    assert bootstrap_ci_runs([(gid[p], y[p], s[p], g[p])], stat, 300) == one
    # the estimate is the mean over the runs
    s2 = s + 2 * y
    est, lo, hi = bootstrap_ci_runs([(gid, y, s, g), (gid, y, s2, g)], stat, 300)
    assert est == pytest.approx((auc(y, s) + auc(y, s2)) / 2) and lo <= est <= hi
    # 2-D scores (one row per graph): paired difference of two methods
    d = bootstrap_ci_runs([(gid, y, np.c_[s2, s], g)], lambda y_, s_, g_: auc(y_, s_[:, 0]) - auc(y_, s_[:, 1]), 300)
    assert d[0] == pytest.approx(auc(y, s2) - auc(y, s)) and d[1] >= 0
    with pytest.raises(ValueError):
        bootstrap_ci_runs([(gid, y, s, g), (gid, y, s, np.roll(g, 1))], stat, 10)


def test_bootstrap_ci_runs_group_sizes():
    """One run: every group keeps its size. Two runs sharing part of a group: the group is resampled from the union
    of its graphs over the runs, so the number of its graphs in a run varies between replicates (documented)."""
    count_a = lambda y_, s_, g_: float(np.sum(g_ == "a"))  # noqa: E731
    g1, g2 = np.array([0, 1, 2, 3, 10, 11]), np.array([2, 3, 4, 5, 10, 11])
    grp = lambda gid: np.where(gid < 10, "a", "x")  # noqa: E731
    run1, run2 = (g1, g1 >= 10, np.zeros(6), grp(g1)), (g2, g2 >= 10, np.zeros(6), grp(g2))
    assert bootstrap_ci_runs([run1], count_a, 300) == (4.0, 4.0, 4.0)
    est, lo, hi = bootstrap_ci_runs([run1, run2], count_a, 300)
    assert est == 4.0 and lo < 4.0 < hi
    # a graph shared by both runs has the same multiplicity in both: identical runs give the interval of one run
    assert bootstrap_ci_runs([run1, run1], count_a, 300) == (4.0, 4.0, 4.0)


def test_first_alarm_and_graph_metrics():
    stages = [10, 20, 40]
    alarm = np.array([[0, 0, 0], [0, 1, np.nan], [0, 0, 1], [1, 1, 1]], dtype=float)
    assert first_alarm(stages, alarm).tolist() == [-1, 20, 40, 10]
    r = graph_alarm_metrics([0, 0, 1, 1], ["b", "b", "A", "A"], stages, alarm, lengths=[40, 30, 50, 45])
    assert r["benign_ever_alarmed"] == 0.5 and r["attack_detected"] == 1.0
    a, b = r["groups"]["A"], r["groups"]["b"]
    assert a["n"] == 2 and a["attack"] and a["ever_alarmed"] == 1.0
    assert a["first_alarm_median"] == 25.0 and a["first_alarm_mean"] == 25.0
    assert a["first_alarm_fraction_median"] == pytest.approx((40 / 50 + 10 / 45) / 2)
    assert not b["attack"] and b["ever_alarmed"] == 0.5 and b["first_alarm_median"] == 20.0
    assert b["first_alarm_fraction_median"] == pytest.approx(20 / 30)
