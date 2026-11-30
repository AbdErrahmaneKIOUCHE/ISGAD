import numpy as np
import pytest
from sklearn.neighbors import LocalOutlierFactor

from isgad.ilof import IncrementalLOF, static_lof


def test_static_lof_matches_sklearn(rng):
    X = rng.normal(size=(200, 3))
    ref = -LocalOutlierFactor(n_neighbors=10).fit(X).negative_outlier_factor_
    assert np.allclose(static_lof(X, 10), ref, atol=1e-12)


@pytest.mark.parametrize("k,grid", [(1, True), (3, False), (5, True), (8, False)])
def test_incremental_equals_iterated_static_lof(rng, k, grid):
    def draw():
        return rng.integers(0, 4, size=2).astype(float) if grid else rng.normal(size=2)

    pts = {i: draw() for i in range(k + 3)}
    order = list(pts)
    il = IncrementalLOF(k=k, capacity=4)
    il.build(np.array([pts[i] for i in order]), keys=order)
    nxt = len(order)
    for _ in range(250):
        r = rng.random()
        if r < 0.45 or len(order) <= k + 2:
            x = draw()
            il.insert(nxt, x)
            pts[nxt] = x
            order.append(nxt)
            nxt += 1
        elif r < 0.75:
            key = order[int(rng.integers(len(order)))]
            il.delete(key)
            order.remove(key)
            del pts[key]
        else:
            key = order[int(rng.integers(len(order)))]
            x = draw()
            il.move(key, x)
            order.remove(key)
            order.append(key)
            pts[key] = x
        ref = static_lof(np.array([pts[i] for i in order]), k)  # ties broken by insertion order
        got = np.array([il.lof(i) for i in order])
        assert np.allclose(got, ref, rtol=1e-9, atol=1e-12)


def test_query_matches_sklearn_novelty(rng):
    X = rng.normal(size=(300, 3))
    il = IncrementalLOF(k=10)
    il.build(X[:250])
    for i in range(250, 300):
        il.insert(i, X[i])
    for i in range(20):
        il.delete(i)
    q = rng.normal(size=(40, 3))
    ref = -LocalOutlierFactor(n_neighbors=10, novelty=True).fit(X[20:]).score_samples(q)
    assert np.allclose(il.query(q), ref, atol=1e-12)
