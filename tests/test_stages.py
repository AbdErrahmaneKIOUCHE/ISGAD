"""Saturated moves never run a stage, the number of stages is bounded by the degrees, and the early stop leaves the
result of a stage unchanged (paper: Proposition "stage-free events", Lemma "stage" (e); docs/method.md, Section 6).
The larger randomised version is scripts/check_stages.py."""

import itertools
from collections import Counter

import numpy as np

from isgad.branches import BranchClasses
from isgad.engine import StreamGED, make_bank


def _random_classes(rng, n, m, T, L):
    vt = [int(rng.integers(T)) for _ in range(n)]
    I = [[0] * L for _ in range(n)]
    O = [[0] * L for _ in range(n)]
    for _ in range(m if n else 0):
        u, w, lab = int(rng.integers(n)), int(rng.integers(n)), int(rng.integers(L))
        O[u][lab] += 1
        I[w][lab] += 1
    cnt = Counter((vt[u], tuple(I[u]), tuple(O[u])) for u in range(n))
    keys = sorted(cnt)
    if not keys:
        return BranchClasses(np.zeros(0, np.int64), np.zeros((0, L), np.int32), np.zeros((0, L), np.int32),
                             np.zeros(0, np.int64))
    return BranchClasses(np.array([k[0] for k in keys], np.int64), np.array([k[1] for k in keys], np.int32),
                         np.array([k[2] for k in keys], np.int32), np.array([cnt[k] for k in keys], np.int64))


def test_saturated_moves_run_no_stage_and_stage_bound():
    rng = np.random.default_rng(7)
    combos = list(itertools.product([False, True], repeat=4))
    seen_saturated = 0
    for it in range(160):
        L = int(rng.integers(1, 4))
        T = int(rng.integers(1, L + 1))
        n = int(rng.integers(0, 8))
        P = _random_classes(rng, n, int(rng.integers(0, 3 * n + 1)), T, L)
        onesided = bool(it % 2)
        cin, cout = P.cin.astype(np.int64), P.cout.astype(np.int64)
        hin = 0 if onesided or not len(cin) else int(cin.sum(1).max())
        hout = 0 if onesided or not len(cout) else int(cout.sum(1).max())
        lin = cin.max(0) if len(cin) else np.zeros(L, np.int64)
        lout = cout.max(0) if len(cout) else np.zeros(L, np.int64)
        c = combos[it % 16]
        eng = StreamGED(make_bank([P], L), seed=it, onesided=onesided, delta_rows=c[0], saturated=c[1], inplace=c[2],
                        early_stop=c[3])
        e = eng._e
        nv = int(rng.integers(1, 8))
        vt = [int(rng.integers(T)) for _ in range(nv)]
        I, O, moves = {}, {}, Counter()
        stages = 0
        for _ in range(int(rng.integers(1, 40))):
            x, y, lab = int(rng.integers(nv)), int(rng.integers(nv)), int(rng.integers(L))
            if x == y:
                events = [("ins", x, None)] if x not in I else [("move", x, True), ("move", x, False)]
            else:
                events = [("ins", x, True) if x not in I else ("move", x, True),
                          ("ins", y, False) if y not in I else ("move", y, False)]
            e.ne += 1
            for kind, z, out in events:
                before = int(e.n_stage)
                sat = False
                if kind == "ins":
                    I[z], O[z] = [0] * L, [0] * L
                    if out is None:
                        e._insert(z, vt[z], lab, True, True)
                        I[z][lab] += 1
                        O[z][lab] += 1
                    else:
                        e._insert(z, vt[z], lab, out, not out)
                        (O if out else I)[z][lab] += 1
                else:
                    X = O[z] if out else I[z]
                    sat = sum(X) >= (hout if out else hin) and X[lab] >= (lout if out else lin)[lab]
                    e._move(e.vmap[z], lab, out)
                    X[lab] += 1
                    moves[(z, out)] += 1
                ds = int(e.n_stage) - before
                assert ds <= 1
                if sat:
                    seen_saturated += 1
                    assert ds == 0
                stages += ds
            assert not np.any(eng.check())
        K_in, K_out = hin + int(lin.sum()), hout + int(lout.sum())
        bound = len(I) + sum(min(moves[(z, True)], K_out) + min(moves[(z, False)], K_in) for z in I)
        assert stages <= bound
    assert seen_saturated > 100


def test_early_stop_same_flows_and_potentials():
    rng = np.random.default_rng(11)
    for _ in range(80):
        L = int(rng.integers(1, 4))
        T = int(rng.integers(1, L + 1))
        bank = make_bank([_random_classes(rng, int(n), int(rng.integers(0, 3 * int(n) + 1)), T, L)
                          for n in rng.integers(0, 8, size=2)], L)
        one = bool(rng.integers(2))
        dr, sa, ip = (bool(x) for x in rng.integers(0, 2, size=3))
        e1 = StreamGED(bank, onesided=one, delta_rows=dr, saturated=sa, inplace=ip, early_stop=True)
        e0 = StreamGED(bank, onesided=one, delta_rows=dr, saturated=sa, inplace=ip, early_stop=False)
        nv = int(rng.integers(1, 10))
        vt = [int(rng.integers(T)) for _ in range(nv)]
        for _ in range(int(rng.integers(1, 30))):
            x, y, lab = int(rng.integers(nv)), int(rng.integers(nv)), int(rng.integers(L))
            e1.add_edge(x, vt[x], y, vt[y], lab)
            e0.add_edge(x, vt[x], y, vt[y], lab)
            a, b = e1._e, e0._e
            assert np.array_equal(e1.values_half(), e0.values_half())
            assert np.array_equal(a.F, b.F) and np.array_equal(a.FE, b.FE)
            assert np.array_equal(a.u, b.u) and np.array_equal(a.v, b.v) and np.array_equal(a.uE, b.uE)
