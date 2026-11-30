import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def random_graph(rng, nv, ne, nt, L, hub=False):
    """Edges (src, src_type, dst, dst_type, e_type) of a random typed multigraph (vertex types are consistent)."""
    src = rng.integers(0, nv, ne)
    dst = rng.integers(0, nv, ne)
    if hub:
        src[: ne // 2] = 0
    vt = rng.integers(0, nt, nv)
    et = rng.integers(0, L, ne)
    return src, vt[src], dst, vt[dst], et


def edge_stream(graphs, L):
    from isgad.data import EdgeStream

    off = np.concatenate([[0], np.cumsum([len(g[0]) for g in graphs])]).astype(np.int64)
    cols = [np.concatenate([g[i] for g in graphs]) for i in range(5)]
    return EdgeStream([chr(97 + i) for i in range(L)], np.arange(len(graphs), dtype=np.int64), off,
                      cols[0].astype(np.int64), cols[1].astype(np.int32), cols[2].astype(np.int64),
                      cols[3].astype(np.int32), cols[4].astype(np.int32))
