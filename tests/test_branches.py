import itertools

import numpy as np

from conftest import random_graph
from isgad.branches import class_histogram, d_branch


def exact_ged(G, H, L):
    """Brute-force graph edit distance (unit costs) between two tiny directed multigraphs (half units)."""
    def parse(e):
        s, st, d, dt, et = e
        verts = sorted(set(s.tolist()) | set(d.tolist()))
        idx = {v: i for i, v in enumerate(verts)}
        t = {}
        for a, ta, b, tb in zip(s, st, d, dt):
            t[idx[a]], t[idx[b]] = ta, tb
        M = {}
        for a, b, lab in zip(s, d, et):
            M.setdefault((idx[a], idx[b]), []).append(int(lab))
        return len(verts), [t[i] for i in range(len(verts))], M

    n1, t1, M1 = parse(G)
    n2, t2, M2 = parse(H)
    best = np.inf
    for perm in itertools.permutations(range(n1 + n2), n1):  # image of every vertex of G (>= n2: deleted)
        img = list(perm)
        cost = sum(1 if img[i] >= n2 else int(t1[i] != t2[img[i]]) for i in range(n1))
        cost += n2 - sum(1 for x in img if x < n2)  # inserted vertices
        pairs = set()
        for (a, b), labs in M1.items():
            pairs.add((img[a], img[b]))
        inv = {img[i]: i for i in range(n1)}
        for (a, b) in M2:
            pairs.add((a, b))
        for (a, b) in pairs:
            X = M1.get((inv.get(a, -1), inv.get(b, -1)), []) if a in inv and b in inv else []
            if (a, b) in [(img[x], img[y]) for (x, y) in M1]:
                X = [lab for (x, y), labs in M1.items() if (img[x], img[y]) == (a, b) for lab in labs]
            Y = M2.get((a, b), []) if a < n2 and b < n2 else []
            common = sum(min(X.count(l), Y.count(l)) for l in set(X))
            cost += max(len(X), len(Y)) - common
        best = min(best, cost)
    return 2 * best


def test_branch_bound_is_a_lower_bound(rng):
    for _ in range(150):
        L, nt = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        G = random_graph(rng, int(rng.integers(1, 4)), int(rng.integers(1, 6)), nt, L)
        H = random_graph(rng, int(rng.integers(1, 4)), int(rng.integers(1, 6)), nt, L)
        dB = d_branch(class_histogram(*G, L), class_histogram(*H, L))
        assert dB <= exact_ged(G, H, L)
