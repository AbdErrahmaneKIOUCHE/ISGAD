"""Checks of two statements added in the revision of the paper (and of docs/method.md):

1. Proposition "stage-free events and number of stages": for every combination of the four switches of the engine
   and for d_B and d_B+, a move whose row is saturated (h >= h_max and l >= l_max(lambda) on its side, h_max = 0 for
   d_B+) never runs a stage, and the number of stages of a stream is at most
   sum_u (1 + sum_sigma min(moves_sigma(u), K_sigma)), K_sigma = h_max_sigma + sum_lambda l_max_sigma(lambda).
   The engine's event methods are called one at a time (m = 1) and its stage counter is read after every event.
2. Lemma "stage" (e): the early stop and its tie rule leave the result of a stage unchanged: two engines that differ
   only by ``early_stop`` hold the same flows and the same potentials after every edge.

Random prototypes and streams: typed directed multigraphs with self-loops and parallel edges, 1-3 edge types,
0-8 prototype vertices, a hub vertex in the streams.

    PYTHONPATH=src python scripts/check_stages.py --streams 3000 --pairs 1500 --out results/theory_checks/stages.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from isgad.branches import BranchClasses
from isgad.engine import StreamGED, make_bank


def rand_graph(rng, n, m, T, L):
    vt = [int(rng.integers(T)) for _ in range(n)]
    E = {}
    for _ in range(m if n else 0):
        u, w, lab = int(rng.integers(n)), int(rng.integers(n)), int(rng.integers(L))
        c = list(E.get((u, w), (0,) * L))
        c[lab] += 1
        E[(u, w)] = tuple(c)
    return vt, E, L


def branches(G):
    vt, E, L = G
    I = [[0] * L for _ in vt]
    O = [[0] * L for _ in vt]
    for (u, w), c in E.items():
        for lab in range(L):
            O[u][lab] += c[lab]
            I[w][lab] += c[lab]
    return [(vt[u], tuple(I[u]), tuple(O[u])) for u in range(len(vt))]


def to_classes(G):
    L = G[2]
    cnt = Counter(branches(G))
    keys = sorted(cnt)
    if not keys:
        return BranchClasses(np.zeros(0, np.int64), np.zeros((0, L), np.int32), np.zeros((0, L), np.int32),
                             np.zeros(0, np.int64))
    return BranchClasses(np.array([k[0] for k in keys], np.int64), np.array([k[1] for k in keys], np.int32),
                         np.array([k[2] for k in keys], np.int32), np.array([cnt[k] for k in keys], np.int64))


def check_stage_free(rng, n_streams: int) -> dict:
    combos = list(itertools.product([False, True], repeat=4))
    st = Counter()
    viol = []
    for it in range(n_streams):
        L = int(rng.integers(1, 4))
        T = int(rng.integers(1, L + 1))
        n = int(rng.integers(0, 9))
        P = rand_graph(rng, n, int(rng.integers(0, 3 * n + 1)), T, L)
        bp = branches(P)
        onesided = bool(rng.integers(2))
        hmax_in = 0 if onesided else max([sum(b[1]) for b in bp], default=0)
        hmax_out = 0 if onesided else max([sum(b[2]) for b in bp], default=0)
        lmax_in = [max([b[1][lab] for b in bp], default=0) for lab in range(L)]
        lmax_out = [max([b[2][lab] for b in bp], default=0) for lab in range(L)]
        K_in, K_out = hmax_in + sum(lmax_in), hmax_out + sum(lmax_out)
        combo = combos[it % 16]
        eng = StreamGED(make_bank([to_classes(P)], L), seed=it, onesided=onesided, delta_rows=combo[0],
                        saturated=combo[1], inplace=combo[2], early_stop=combo[3])
        e = eng._e
        nv = int(rng.integers(1, 10))
        vt = [int(rng.integers(T)) for _ in range(nv)]
        hub = int(rng.integers(nv))
        I, O = {}, {}
        moves = Counter()
        stages = 0
        for _ in range(int(rng.integers(1, 60))):
            if rng.random() < 0.4:
                x, y = hub, int(rng.integers(nv))
                if rng.random() < 0.5:
                    x, y = y, x
            else:
                x, y = int(rng.integers(nv)), int(rng.integers(nv))
            lab = int(rng.integers(L))
            if x == y:
                events = [("ins", x, None)] if x not in I else [("move", x, True), ("move", x, False)]
            else:
                events = [("ins", x, True) if x not in I else ("move", x, True),
                          ("ins", y, False) if y not in I else ("move", y, False)]
            e.ne += 1
            for kind, z, out in events:
                before = int(e.n_stage)
                sat = None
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
                    sat = sum(X) >= (hmax_out if out else hmax_in) and X[lab] >= (lmax_out if out else lmax_in)[lab]
                    e._move(e.vmap[z], lab, out)
                    X[lab] += 1
                    moves[(z, out)] += 1
                ds = int(e.n_stage) - before
                stages += ds
                st[f"{kind}|saturated={sat}|stages={ds}"] += 1
                if ds > 1 or (kind == "move" and sat and ds > 0):
                    viol.append({"stream": it, "combo": combo, "onesided": onesided, "kind": kind, "stages": ds})
            if np.any(eng.check() != 0):
                viol.append({"stream": it, "certificate": eng.check().tolist()})
        bound = len(I) + sum(min(moves[(z, True)], K_out) + min(moves[(z, False)], K_in) for z in I)
        st["stages"] += stages
        st["bound"] += bound
        if stages > bound:
            viol.append({"stream": it, "stages": stages, "bound": bound})
    return {"streams": n_streams, "counts": dict(st), "violations": viol[:20], "n_violations": len(viol)}


def check_early_stop(rng, n_pairs: int) -> dict:
    same = diff = 0
    for _ in range(n_pairs):
        L = int(rng.integers(1, 4))
        T = int(rng.integers(1, L + 1))
        m = int(rng.integers(1, 3))
        protos = [rand_graph(rng, int(n), int(rng.integers(0, 3 * int(n) + 1)), T, L) for n in rng.integers(0, 9, size=m)]
        bank = make_bank([to_classes(P) for P in protos], L)
        one = bool(rng.integers(2))
        dr, sa, ip = (bool(x) for x in rng.integers(0, 2, size=3))
        e1 = StreamGED(bank, onesided=one, delta_rows=dr, saturated=sa, inplace=ip, early_stop=True)
        e0 = StreamGED(bank, onesided=one, delta_rows=dr, saturated=sa, inplace=ip, early_stop=False)
        nv = int(rng.integers(1, 12))
        vt = [int(rng.integers(T)) for _ in range(nv)]
        for _ in range(int(rng.integers(1, 50))):
            x, y, lab = int(rng.integers(nv)), int(rng.integers(nv)), int(rng.integers(L))
            e1.add_edge(x, vt[x], y, vt[y], lab)
            e0.add_edge(x, vt[x], y, vt[y], lab)
            a, b = e1._e, e0._e
            ok = (np.array_equal(e1.values_half(), e0.values_half()) and np.array_equal(a.F, b.F)
                  and np.array_equal(a.FE, b.FE) and np.array_equal(a.u, b.u) and np.array_equal(a.v, b.v)
                  and np.array_equal(a.uE, b.uE))
            same += int(ok)
            diff += int(not ok)
    return {"pairs_of_streams": n_pairs, "states_identical": same, "states_different": diff}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--streams", type=int, default=3000)
    ap.add_argument("--pairs", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results/theory_checks/stages.json")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = {"seed": a.seed, "stage_free": check_stage_free(rng, a.streams), "early_stop": check_early_stop(rng, a.pairs)}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
