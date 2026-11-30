"""Features of graph states (a graph after n of its edges), for ISGAD and for the baselines.

Every representation implements :class:`StateFeatures`:

    fit(es, train, groups, seed)      learns what it needs from the complete benign training graphs
    transform(es, record) -> {gid: X} X[i] = features of graph gid after record[gid][i] edges

so that every representation is evaluated with the same detectors, on the same graph states.

* :class:`GEDFeatures` (ISGAD): branch GED lower bound d_B to m prototype graphs, maintained edge by edge by the
  dynamic Hungarian engine. ``kind="norm"``: d_B / (|V_G| + |E_G| + |V_P| + |E_P|); ``kind="resid"``:
  (d_B - |dV| - |dE|) / (|V_G| + |E_G|), the part of the distance that the sizes do not explain (it is 0 for
  instance when every branch of G fits into a distinct branch of P).
* :class:`SizeFeatures`: log |V|, log |E|, log (number of branch classes).
* :class:`TrivialFeatures`: log |V|, log |E|, fraction of distinct (src, dst, type) triples, and the normalised
  histograms of edge types and vertex types.
* :class:`HistFeatures`: branch-class histogram distance to the same prototypes *without assignment* (two vertices
  match only if their branches are identical): sum_a |n_a(G) - n_a(P)| (1 + deg_a / 2), normalised like
  ``GEDFeatures``. It isolates what the assignment (substitution of similar branches) brings.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
from numba import njit, types
from numba.typed import Dict as NDict

from .data import EdgeStream
from .embed import bank_of, normalize, select_prototypes, size_bound, trajectories
from .engine import PrototypeBank

__all__ = ["StateFeatures", "GEDFeatures", "SizeFeatures", "TrivialFeatures", "HistFeatures", "prefix_stats"]


class StateFeatures:
    name = "features"

    def fit(self, es: EdgeStream, train: Sequence[int], groups: Mapping[str, Sequence[int]], seed: int = 0):
        return self

    def transform(self, es: EdgeStream, record: Mapping[int, np.ndarray]) -> Dict[int, np.ndarray]:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"name": self.name}


# ------------------------------------------------------------------------------------------------ ISGAD ---
class GEDFeatures(StateFeatures):
    def __init__(self, m: int = 10, kind: str = "norm", workers: Optional[int] = None,
                 prototypes: Optional[Sequence[int]] = None):
        if kind not in ("norm", "resid", "both"):
            raise ValueError(kind)
        self.m = int(m)
        self.kind = kind
        self.workers = workers
        self.prototypes: List[int] = list(prototypes) if prototypes is not None else []
        self.bank: Optional[PrototypeBank] = None
        self.name = f"ged-{kind}-m{m}"
        self.seconds = 0.0  # engine time of the last transform (sum over workers)
        self.edges = 0  # edges processed by the last transform
        self.stats: dict = {}

    def fit(self, es, train, groups, seed=0):
        if not self.prototypes:
            self.prototypes = select_prototypes(es, {k: list(v) for k, v in groups.items()}, self.m, self.workers)
        self.bank = bank_of(es, self.prototypes)
        return self

    def raw(self, es: EdgeStream, record: Mapping[int, np.ndarray]):
        """Engine trajectories: {gid: (values in half units (R, m), sizes (R, 2))}."""
        tr = trajectories(es, self.bank, {g: np.asarray(r) for g, r in record.items()}, self.workers)
        self.seconds = sum(t.seconds for t in tr.values())
        self.edges = sum(int(t.record_at.max()) for t in tr.values() if t.record_at.size)
        keys = ("insertions", "moves", "new_classes", "in_place_relabels", "saturated", "admissible", "stages",
                "pops", "reached_rows")
        self.stats = {k: int(sum(t.stats[k] for t in tr.values())) for k in keys}
        return {g: (t.values, t.sizes) for g, t in tr.items()}

    def from_raw(self, values: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        bank = self.bank
        if self.kind == "norm":
            return normalize(values, sizes, bank)
        resid = (values / 2.0 - size_bound(sizes, bank)) / np.maximum(1, sizes[:, :1] + sizes[:, 1:2])
        if self.kind == "resid":
            return resid
        return np.hstack([normalize(values, sizes, bank), resid])

    def transform(self, es, record):
        raw = self.raw(es, record)
        return {g: self.from_raw(v, s) for g, (v, s) in raw.items()}

    def describe(self):
        return {"name": self.name, "m": self.m, "kind": self.kind, "prototypes": [int(p) for p in self.prototypes]}


# -------------------------------------------------------------------------------------- prefix statistics ---
_ZSEED = 12345
_TRIPLE = types.UniTuple(types.int64, 3)
_U64 = types.uint64
_I64 = types.int64


def _zkeys(L: int):
    rng = np.random.default_rng([_ZSEED, L])
    Z = rng.integers(0, np.iinfo(np.int64).max, size=(3, L), dtype=np.int64).astype(np.uint64) * np.uint64(2)
    return Z[0] + np.uint64(1), Z[1] + np.uint64(1), Z[2] + np.uint64(1)


@njit(cache=True)
def _prefix_stats(src, st, dst, dt, et, record, L, Zt, Zi, Zo, p_off, p_hash, p_mult, p_w, p_size):
    """One pass over the edges of a graph. At every record point: |V|, |E|, #branch classes, #distinct triples,
    edge-type counts (L), vertex-type counts (L), and the no-assignment histogram distance to every prototype
    (half units)."""
    m = p_off.size - 1
    R = record.size
    base = np.zeros((R, 4), dtype=np.int64)
    ecount = np.zeros((R, L), dtype=np.int64)
    vcount = np.zeros((R, L), dtype=np.int64)
    hist = np.zeros((R, m), dtype=np.int64)
    # prototype class multiplicities by hash
    pmaps = []
    for j in range(m):
        d = NDict.empty(key_type=_U64, value_type=_I64)
        for c in range(p_off[j], p_off[j + 1]):
            d[p_hash[c]] = c
        pmaps.append(d)
    vmap = NDict.empty(key_type=_I64, value_type=_I64)
    vhash = np.zeros(src.size + dst.size + 1, dtype=np.uint64)
    vdeg = np.zeros(src.size + dst.size + 1, dtype=np.int64)
    cls = NDict.empty(key_type=_U64, value_type=_I64)
    triples = NDict.empty(key_type=_TRIPLE, value_type=_I64)
    et_c = np.zeros(L, dtype=np.int64)
    vt_c = np.zeros(L, dtype=np.int64)
    # d_hist(G, P_j) = sum over hashes of |n(G) - n(P_j)| w; start: G empty -> size of P_j (half units)
    dh = np.zeros(m, dtype=np.int64)
    for j in range(m):
        dh[j] = p_size[j]
    nv = 0
    nclass = 0
    r = 0
    for k in range(src.size + 1):
        while r < R and record[r] == k:
            base[r, 0] = nv
            base[r, 1] = k
            base[r, 2] = nclass
            base[r, 3] = len(triples)
            ecount[r] = et_c
            vcount[r] = vt_c
            hist[r] = dh
            r += 1
        if k == src.size:
            break
        lab = et[k]
        et_c[lab] += 1
        key = (src[k], dst[k], np.int64(lab))
        if key not in triples:
            triples[key] = 1
        for side in range(2):
            if side == 0:
                x = src[k]
                t = st[k]
            else:
                x = dst[k]
                t = dt[k]
            if x in vmap:
                i = vmap[x]
                old = vhash[i]
                # remove one vertex of class `old`
                c = cls[old]
                cls[old] = c - 1
                if c - 1 == 0:
                    nclass -= 1
                w = 2 + vdeg[i]
                for j in range(m):
                    mp = 0
                    if old in pmaps[j]:
                        mp = p_mult[pmaps[j][old]]
                    dh[j] += (abs(c - 1 - mp) - abs(c - mp)) * w
            else:
                i = nv
                vmap[x] = i
                nv += 1
                vt_c[t] += 1
                vhash[i] = Zt[t]
                vdeg[i] = 0
            if side == 0:
                vhash[i] += Zo[lab]
            else:
                vhash[i] += Zi[lab]
            vdeg[i] += 1
            new = vhash[i]
            c = 0
            if new in cls:
                c = cls[new]
            if c == 0:
                nclass += 1
            cls[new] = c + 1
            w = 2 + vdeg[i]
            for j in range(m):
                mp = 0
                if new in pmaps[j]:
                    mp = p_mult[pmaps[j][new]]
                dh[j] += (abs(c + 1 - mp) - abs(c - mp)) * w
    return base, ecount, vcount, hist


def _bank_hashes(bank: Optional[PrototypeBank], L: int):
    Zt, Zi, Zo = _zkeys(L)
    if bank is None:
        z = np.zeros(1, dtype=np.int64)
        return Zt, Zi, Zo, z, np.zeros(0, np.uint64), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    h = Zt[bank.vtype] + (bank.cin.astype(np.uint64) * Zi[None, :]).sum(axis=1, dtype=np.uint64) + \
        (bank.cout.astype(np.uint64) * Zo[None, :]).sum(axis=1, dtype=np.uint64)
    w = 2 + bank.cin.sum(axis=1) + bank.cout.sum(axis=1)
    size = np.array([int((bank.mult[a:b] * w[a:b]).sum()) for a, b in zip(bank.offsets[:-1], bank.offsets[1:])],
                    dtype=np.int64)
    return Zt, Zi, Zo, bank.offsets, h.astype(np.uint64), bank.mult.astype(np.int64), w.astype(np.int64), size


def prefix_stats(es: EdgeStream, gid: int, record: np.ndarray, bank: Optional[PrototypeBank] = None):
    """Per record point: base (|V|, |E|, #classes, #distinct triples), edge-type counts, vertex-type counts,
    no-assignment histogram distances (half units) to the prototypes of `bank`."""
    record = np.unique(np.asarray(record, dtype=np.int64))
    n = int(record.max()) if record.size else 0
    s, st, d, dt, et = es.edges(gid, n)
    Zt, Zi, Zo, off, h, mult, w, size = _bank_hashes(bank, es.L)
    return _prefix_stats(s.astype(np.int64), st.astype(np.int64), d.astype(np.int64), dt.astype(np.int64),
                         et.astype(np.int64), record, es.L, Zt, Zi, Zo, off.astype(np.int64), h, mult, w, size)


class SizeFeatures(StateFeatures):
    name = "size"

    def transform(self, es, record):
        out = {}
        for g, r in record.items():
            base, _, _, _ = prefix_stats(es, g, r)
            out[g] = np.log1p(base[:, :3].astype(np.float64))
        return out


class TrivialFeatures(StateFeatures):
    name = "trivial"

    def transform(self, es, record):
        out = {}
        for g, r in record.items():
            base, ec, vc, _ = prefix_stats(es, g, r)
            E = np.maximum(base[:, 1:2], 1).astype(np.float64)
            V = np.maximum(base[:, 0:1], 1).astype(np.float64)
            out[g] = np.hstack([np.log1p(base[:, :2].astype(np.float64)), base[:, 3:4] / E, ec / E, vc / V])
        return out


class HistFeatures(StateFeatures):
    def __init__(self, ged: GEDFeatures):
        self.ged = ged  # shares the prototypes of a fitted GEDFeatures
        self.name = f"hist-m{ged.m}"

    def transform(self, es, record):
        bank = self.ged.bank
        out = {}
        for g, r in record.items():
            base, _, _, hist = prefix_stats(es, g, r, bank)
            sizes = base[:, :2]
            out[g] = normalize(hist, sizes, bank)
        return out
