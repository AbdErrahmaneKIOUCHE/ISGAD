import numpy as np
from scipy.optimize import linear_sum_assignment

from isgad.assignment import DynamicHungarian, IncrementalAssignment, check_optimality, hungarian


def opt(C):
    r, c = linear_sum_assignment(C)
    return C[r, c].sum()


def test_hungarian_matches_scipy(rng):
    for trial in range(150):
        n = int(rng.integers(1, 25))
        C = rng.integers(0, 20, size=(n, n)).astype(float) if trial % 2 else rng.random((n, n))
        if trial % 3 == 0 and n > 1:
            C[rng.random((n, n)) < 0.3] = np.inf
            C[np.arange(n), rng.permutation(n)] = rng.random(n)  # keep the problem feasible
        col4row, u, v, val = hungarian(C)
        check_optimality(C, col4row, u, v)
        assert abs(val - opt(C)) < 1e-9


def test_incremental_assignment_one_stage_per_pair(rng):
    for _ in range(20):
        N = 30
        C = rng.integers(0, 50, size=(N, N)).astype(float)
        inc = IncrementalAssignment(capacity=4)
        for k in range(N):
            inc.add(C[k, : k + 1], C[:k, k])
            check_optimality(inc.C, inc.col4row, inc.u, inc.v)
            assert abs(inc.value - opt(C[: k + 1, : k + 1])) < 1e-9
        assert inc.stages == N  # Toroslu & Ucoluk: a single stage per added pair


def test_dynamic_hungarian_rows_columns_cells(rng):
    for _ in range(20):
        n = 20
        dh = DynamicHungarian(rng.integers(0, 50, size=(n, n)).astype(float))
        for _ in range(40):
            kind, k = int(rng.integers(3)), int(rng.integers(1, 4))
            for _ in range(k):
                if kind == 0:
                    dh.change_row(int(rng.integers(n)), rng.integers(0, 50, size=n).astype(float))
                elif kind == 1:
                    dh.change_col(int(rng.integers(n)), rng.integers(0, 50, size=n).astype(float))
                else:
                    i, j = rng.integers(n, size=2)
                    dh.change_cell(int(i), int(j), float(rng.integers(0, 50)))
            assert dh.repair() <= k  # at most one stage per change (Mills-Tettey et al.)
            check_optimality(dh.C, dh.col4row, dh.u, dh.v)
            assert abs(dh.value - opt(dh.C)) < 1e-9


def test_from_solution_then_dynamic(rng):
    n = 12
    C = rng.integers(0, 30, size=(n, n)).astype(float)
    col4row, u, v, _ = hungarian(C)
    dh = DynamicHungarian.from_solution(C, col4row, u, v)
    for _ in range(20):
        dh.set_row(int(rng.integers(n)), rng.integers(0, 30, size=n).astype(float))
        check_optimality(dh.C, dh.col4row, dh.u, dh.v)
        assert abs(dh.value - opt(dh.C)) < 1e-9
