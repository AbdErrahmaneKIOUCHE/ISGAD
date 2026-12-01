"""Cheap lower bounds (relaxations) of the branch distance d_B, and graph-state features built on them.

d_B(G, P) is a transportation problem between the branch classes of G and P, each side completed by an epsilon
vertex (supply |V_P| on the G side, demand |V_G| on the P side; :mod:`isgad.branches`). With the embedding

    phi(b) = (1/2 e_type, 1/4 I, 1/4 |I|, 1/4 O, 1/4 |O|),   phi(eps) = (1/2 e_eps, 0)

(eps has a type of its own and no edge), Gamma(X, Y) = 1/2 ||X - Y||_1 + 1/2 ||X| - |Y|| gives
c(b, b') = ||phi(b) - phi(b')||_1 for substitutions, deletions and insertions alike, so d_B is the Wasserstein-1
distance W_c(mu_G, mu_P) between the two completed branch histograms. Two facts give every bound of this module:

(F1) a cost c' <= c (pointwise) gives W_c' <= W_c (an optimal plan of c is feasible for c');
(F2) for a separable cost c = sum_k c_k(x_k, y_k), W_c >= sum_k W_ck(marginals of mu_G and mu_P on coordinate k)
     (every coupling of mu_G and mu_P projects onto a coupling of the marginals).

The bounds, in half units (2 x edit operations, integers) like d_B everywhere else:

* SIZE = 2 (||V_G| - |V_P|| + ||E_G| - |E_P||).
* LMF (label multiset filter): 2 Gamma(vertex types of G, of P) + 2 Gamma(edge labels of G, of P).
* CPT (compact branches): W1 under the tree (ultra)metric c'(b, b') = 0 if b = b', 1/2 if only the type is
  shared, 1 otherwise, c'(b, eps) = 1. c' <= c (two different branches of the same type differ by at least one
  edge label, hence cost >= 1/2), so CPT <= 2 d_B by (F1). On a tree W1 is the sum over the tree edges of
  weight x |mass difference below the edge|; with leaf edges 1/2, type edges 1/2 and the epsilon edge 1 (half units):
  CPT = 1/2 sum_b |n_b(G) - n_b(P)| + 1/2 sum_t |n_t(G) - n_t(P)| + ||V_G| - |V_P||
  (the cost structure of BRANCH-COMPACT, Zheng et al., TKDE 2015, for directed branches, solved exactly).
* DLB (degree bound): c >= [t != t'] + 1/2 ||I| - |I'|| + 1/2 ||O| - |O'|| (Gamma >= size difference), a separable
  cost, so by (F1) and (F2) 2 d_B >= TYPE + W1(in-degrees) + W1(out-degrees) (in the spirit of the CLB bound of
  EmbAssi, Bause et al. 2022, for directed graphs).
* MLB (marginal bound): c is exactly separable over the coordinates of phi, so by (F2)
  2 d_B >= TYPE + 1/2 sum_{coordinates k of I, O, |I|, |O|} W1(k).

TYPE = sum_t |n_t(G) - n_t(P)| + ||V_G| - |V_P|| is the W1 of the type marginals (epsilon type included) under
the cost 2 [t != t'], and the W1 of a count coordinate is sum_{x >= 0} |S_G(x) - S_P(x)| with S(x) the number of
vertices whose coordinate exceeds x (the epsilon vertices sit at 0 and do not contribute). Orderings: SIZE <= LMF
<= MLB (TYPE = 2 Gamma(types); 1/2 sum_l W1(l) + 1/2 W1(|.|) >= Gamma(edge labels) per side) and SIZE <= DLB;
CPT ignores the edges. Every bound is an integer in half units (parity of the W1 sums), is symmetric and is 0 when
G and P have the same branch histogram.

:func:`relaxations` and :func:`relaxations_batch` compute the bounds from branch classes (numpy, exact class keys).
:func:`prefix_relaxations` computes all of them for every requested prefix of a graph in one pass over its edges
(numba): each end vertex of an edge moves from x to x + 1 on two count coordinates (its number of edges of that
label and its degree, on that side), which changes S_G(x) only, so every bound is updated in O(1) per edge and
prototype. The branch classes of the prefixes (CPT only) are interned with an additive 64-bit hash (as in
:mod:`isgad.engine`) without checking the stored branch: two different branches with the same hash (probability about
(number of branches)^2 / 2^64) would be merged; the prototype classes are checked.
:class:`RelaxFeatures` puts a relaxation in place of d_B in the features of :class:`isgad.features.GEDFeatures`
(same prototypes, same normalisation and residuals).
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from numba import njit, types
from numba.typed import Dict as NDict
from numba.typed import List as NList

from .branches import BranchClasses
from .data import EdgeStream
from .engine import PrototypeBank
from .features import GEDFeatures, StateFeatures

__all__ = ["BOUNDS", "relaxations", "relaxations_batch", "bank_classes", "prefix_relaxations", "RelaxTrajectory",
           "relax_trajectories", "RelaxFeatures"]

BOUNDS = ("SIZE", "LMF", "CPT", "DLB", "MLB")


# ------------------------------------------------------------------------------------- from branch classes ---
@dataclass
class _Profile:
    """What the relaxations need from a graph: sizes, type and label histograms, count coordinates of its classes
    ([I (L), |I|, O (L), |O|]) with multiplicities, and the exact class keys."""

    nV: int
    nE: int
    vt: np.ndarray  # (T,) vertex types
    et: np.ndarray  # (L,) edge labels
    X: np.ndarray  # (A, 2L + 2)
    mult: np.ndarray  # (A,)
    keys: Dict[bytes, int]


def _profile(G: BranchClasses, T: int) -> _Profile:
    L = G.cin.shape[1]
    mult = np.asarray(G.mult, dtype=np.int64)
    cin = np.asarray(G.cin, dtype=np.int64)
    cout = np.asarray(G.cout, dtype=np.int64)
    vtype = np.asarray(G.vtype, dtype=np.int64)
    X = np.hstack([cin, cin.sum(axis=1, keepdims=True), cout, cout.sum(axis=1, keepdims=True)])
    key = np.ascontiguousarray(np.concatenate([vtype[:, None], cin, cout], axis=1))
    keys: Dict[bytes, int] = {}
    for row, k in zip(key, mult):
        b = row.tobytes()
        keys[b] = keys.get(b, 0) + int(k)
    return _Profile(nV=int(mult.sum()), nE=int((mult[:, None] * cout).sum()),
                    vt=np.bincount(vtype, weights=mult, minlength=T).astype(np.int64)[:T],
                    et=(mult[:, None] * cout).sum(axis=0).astype(np.int64), X=X, mult=mult, keys=keys)


def _w1_columns(Xa: np.ndarray, wa: np.ndarray, Xb: np.ndarray, wb: np.ndarray) -> np.ndarray:
    """Per column: sum_{x >= 0} |S_a(x) - S_b(x)|, S(x) = weight of the rows whose value exceeds x (W1 with unit
    spacing between the two weighted point sets, completed at 0 to the same mass)."""
    C = Xa.shape[1]
    V = np.vstack([Xa, Xb, np.zeros((1, C), dtype=np.int64)])
    w = np.concatenate([wa, -wb, [0]]).astype(np.int64)
    order = np.argsort(V, axis=0, kind="stable")
    Vs = np.take_along_axis(V, order, axis=0)
    suf = np.cumsum(w[order][::-1], axis=0)[::-1]  # suf[i] = S_a - S_b on [Vs[i-1], Vs[i])
    return (np.diff(Vs, axis=0) * np.abs(suf[1:])).sum(axis=0)


def _pair(a: _Profile, b: _Profile) -> Dict[str, int]:
    L = a.et.size
    dV, dE = abs(a.nV - b.nV), abs(a.nE - b.nE)
    dtyp = int(np.abs(a.vt - b.vt).sum())
    typ = dtyp + dV
    small, big = (a.keys, b.keys) if len(a.keys) <= len(b.keys) else (b.keys, a.keys)
    common = sum(min(n, big[k]) for k, n in small.items() if k in big)
    dcls = a.nV + b.nV - 2 * common
    cols = np.flatnonzero(a.X.any(axis=0) | b.X.any(axis=0))
    w1 = np.zeros(2 * L + 2, dtype=np.int64)
    if cols.size:
        w1[cols] = _w1_columns(a.X[:, cols], a.mult, b.X[:, cols], b.mult)
    tot = int(w1.sum())
    assert tot % 2 == 0 and (dcls + dtyp) % 2 == 0
    return {
        "SIZE": 2 * (dV + dE),
        "LMF": 2 * (max(a.nV, b.nV) - int(np.minimum(a.vt, b.vt).sum()) + max(a.nE, b.nE)
                    - int(np.minimum(a.et, b.et).sum())),
        "CPT": (dcls + dtyp) // 2 + dV,
        "DLB": typ + int(w1[L] + w1[2 * L + 1]),
        "MLB": typ + tot // 2,
    }


def _num_types(graphs: Sequence[BranchClasses]) -> int:
    T = max(g.cin.shape[1] for g in graphs)
    for g in graphs:
        if g.vtype.size:
            T = max(T, int(np.max(g.vtype)) + 1)
    return T


def relaxations(G: BranchClasses, P: BranchClasses) -> Dict[str, int]:
    """The lower bounds SIZE, LMF, CPT, DLB, MLB of 2 d_B(G, P) (half units, integers)."""
    if G.cin.shape[1] != P.cin.shape[1]:
        raise ValueError("G and P must have the same number of labels")
    T = _num_types([G, P])
    return _pair(_profile(G, T), _profile(P, T))


def bank_classes(bank: PrototypeBank) -> List[BranchClasses]:
    """The branch classes of every prototype of a bank."""
    return [BranchClasses(bank.vtype[a:b].copy(), bank.cin[a:b].copy(), bank.cout[a:b].copy(), bank.mult[a:b].copy())
            for a, b in zip(bank.offsets[:-1], bank.offsets[1:])]


def relaxations_batch(states: Sequence[BranchClasses],
                      prototypes: Union[Sequence[BranchClasses], PrototypeBank]) -> Dict[str, np.ndarray]:
    """Every bound for every (state, prototype) pair: {name: (len(states), m) int64 array, half units}."""
    protos = bank_classes(prototypes) if isinstance(prototypes, PrototypeBank) else list(prototypes)
    states = list(states)
    if len({g.cin.shape[1] for g in states + protos}) > 1:
        raise ValueError("every graph must have the same number of labels")
    if not protos or not states:
        return {k: np.zeros((len(states), len(protos)), dtype=np.int64) for k in BOUNDS}
    T = _num_types(states + protos)
    pp = [_profile(p, T) for p in protos]
    out = {k: np.zeros((len(states), len(protos)), dtype=np.int64) for k in BOUNDS}
    for i, g in enumerate(states):
        pg = _profile(g, T)
        for j, p in enumerate(pp):
            for k, v in _pair(pg, p).items():
                out[k][i, j] = v
    return out


# ------------------------------------------------------------------------------- one pass along the stream ---
_U64 = types.uint64
_I64 = types.int64
_ARR = types.int64[::1]
_ZSEED = 24680


def _zkeys(L: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random odd 64-bit keys of the additive branch hash (vertex types, in-labels, out-labels)."""
    rng = np.random.default_rng([_ZSEED, L])
    Z = rng.integers(0, np.iinfo(np.int64).max, size=(3, L), dtype=np.int64).astype(np.uint64)
    Z = Z * np.uint64(2) + np.uint64(1)
    return Z[0].copy(), Z[1].copy(), Z[2].copy()


@dataclass
class _BankArrays:
    """Prototype side of :func:`_relax_stream`."""

    T: int
    nV: np.ndarray  # (m,)
    nE: np.ndarray  # (m,)
    vt: np.ndarray  # (m, T) vertex types
    et: np.ndarray  # (m, L) edge labels
    u_hash: np.ndarray  # (U,) distinct branch hashes of the prototypes
    u_mult: np.ndarray  # (U, m) multiplicity of every branch in every prototype
    s_off: np.ndarray  # (m, 2L + 2) offsets in s_flat
    s_len: np.ndarray  # (m, 2L + 2) S_P(x) for x < s_len (0 beyond)
    s_flat: np.ndarray
    Zt: np.ndarray
    Zi: np.ndarray
    Zo: np.ndarray


def _bank_arrays(bank: PrototypeBank, T: int) -> _BankArrays:
    L = bank.L
    T = max(T, L, int(bank.vtype.max()) + 1 if bank.vtype.size else 0)
    Zt, Zi, Zo = _zkeys(max(T, L))
    Zt, Zi, Zo = Zt[:T].copy(), Zi[:L].copy(), Zo[:L].copy()
    m = bank.m
    cin = bank.cin.astype(np.int64)
    cout = bank.cout.astype(np.int64)
    h = Zt[bank.vtype] + (cin.astype(np.uint64) * Zi[None, :]).sum(axis=1, dtype=np.uint64) + \
        (cout.astype(np.uint64) * Zo[None, :]).sum(axis=1, dtype=np.uint64)
    keys = np.concatenate([bank.vtype[:, None].astype(np.int64), cin, cout], axis=1)
    if len(np.unique(h)) != len(np.unique(keys, axis=0)):
        raise RuntimeError("branch hash collision between prototype classes")
    u_hash, inv = np.unique(h, return_inverse=True)
    proto = np.repeat(np.arange(m), np.diff(bank.offsets))
    u_mult = np.zeros((u_hash.size, m), dtype=np.int64)
    np.add.at(u_mult, (inv.ravel(), proto), bank.mult.astype(np.int64))
    X = np.hstack([cin, cin.sum(axis=1, keepdims=True), cout, cout.sum(axis=1, keepdims=True)])
    C = 2 * L + 2
    s_off = np.zeros((m, C), dtype=np.int64)
    s_len = np.zeros((m, C), dtype=np.int64)
    chunks = []
    pos = 0
    vt = np.zeros((m, T), dtype=np.int64)
    et = np.zeros((m, L), dtype=np.int64)
    for j, (a, b) in enumerate(zip(bank.offsets[:-1], bank.offsets[1:])):
        mult = bank.mult[a:b].astype(np.int64)
        vt[j] = np.bincount(bank.vtype[a:b], weights=mult, minlength=T)[:T]
        et[j] = (mult[:, None] * cout[a:b]).sum(axis=0)
        for c in range(C):
            x = X[a:b, c]
            top = int(x.max()) if x.size else 0
            # S(k) = number of vertices with value > k, k = 0 .. top - 1
            S = mult.sum() - np.cumsum(np.bincount(x, weights=mult, minlength=top + 1).astype(np.int64))[:top]
            s_off[j, c] = pos
            s_len[j, c] = top
            chunks.append(S)
            pos += top
    s_flat = np.concatenate(chunks).astype(np.int64) if chunks else np.zeros(0, np.int64)
    return _BankArrays(T, bank.nV.astype(np.int64), bank.nE.astype(np.int64), vt, et, u_hash.astype(np.uint64),
                       u_mult, s_off, s_len, s_flat, Zt, Zi, Zo)


@njit(cache=True)
def _class_move(cls, pidx, u_mult, dcls, h, s):
    """n_h(G) += s and the update of sum_b |n_b(G) - n_b(P_j)|."""
    c = 0
    if h in cls:
        c = cls[h]
    cls[h] = c + s
    m = dcls.size
    if h in pidx:
        u = pidx[h]
        for j in range(m):
            mp = u_mult[u, j]
            dcls[j] += abs(c + s - mp) - abs(c - mp)
    else:
        for j in range(m):
            dcls[j] += abs(c + s) - abs(c)


@njit(cache=True)
def _coord_step(SG, c, x, s_off, s_len, s_flat, w1all, w1deg, is_deg):
    """One vertex of G moves from x to x + 1 on coordinate c: S_G(x) += 1 and the update of every W1."""
    a = SG[c]
    if x >= a.size:
        b = np.zeros(max(2 * a.size, x + 1), dtype=np.int64)
        b[:a.size] = a
        SG[c] = b
        a = b
    g = a[x]
    for j in range(w1all.size):
        p = 0
        if x < s_len[j, c]:
            p = s_flat[s_off[j, c] + x]
        d = p - g
        delta = abs(d - 1) - abs(d)
        w1all[j] += delta
        if is_deg:
            w1deg[j] += delta
    a[x] = g + 1


@njit(cache=True)
def _relax_stream(si, st, di, dt, et, r_out_l, r_out, r_in_l, r_in, nvert, record, with_classes, L, T, Zt, Zi, Zo,
                  p_nV, p_nE, p_vt, p_et, u_hash, u_mult, s_off, s_len, s_flat):
    """One pass over the edges of a graph (end vertices 0 .. nvert - 1; r_*[k] = number of earlier edges of the
    same end vertex (and label) on that side). At every record point: the five bounds (R, 5, m) in half units
    (order of BOUNDS; CPT only if with_classes) and the sizes (R, 2) |V|, |E|."""
    m = p_nV.size
    C = 2 * L + 2
    R = record.size
    out = np.zeros((R, 5, m), dtype=np.int64)
    sizes = np.zeros((R, 2), dtype=np.int64)
    pidx = NDict.empty(key_type=_U64, value_type=_I64)
    for u in range(u_hash.size):
        pidx[u_hash[u]] = u
    seen = np.zeros(nvert, dtype=np.bool_)
    vhash = np.zeros(nvert, dtype=np.uint64)
    cls = NDict.empty(key_type=_U64, value_type=_I64)
    SG = NList.empty_list(_ARR)
    for c in range(C):
        SG.append(np.zeros(8, dtype=np.int64))
    vt_c = np.zeros(T, dtype=np.int64)
    et_c = np.zeros(L, dtype=np.int64)
    # G empty: every vertex and edge of P_j is inserted
    typ = 2 * p_nV  # TYPE = sum_t |n_t(G) - n_t(P)| + ||V_G| - |V_P||
    dtyp = p_nV.copy()  # sum_t |n_t(G) - n_t(P)|
    dcls = p_nV.copy()  # sum_b |n_b(G) - n_b(P)|
    cv = np.zeros(m, dtype=np.int64)  # sum_t min(n_t(G), n_t(P))
    ce = np.zeros(m, dtype=np.int64)  # sum_l min(e_l(G), e_l(P))
    w1all = 4 * p_nE  # sum of the W1 of the 2L + 2 count coordinates
    w1deg = 2 * p_nE  # W1(|I|) + W1(|O|)
    nv = 0
    r = 0
    for k in range(si.size + 1):
        while r < R and record[r] == k:
            for j in range(m):
                dV = abs(nv - p_nV[j])
                out[r, 0, j] = 2 * (dV + abs(k - p_nE[j]))
                out[r, 1, j] = 2 * (max(nv, p_nV[j]) - cv[j] + max(k, p_nE[j]) - ce[j])
                out[r, 2, j] = (dcls[j] + dtyp[j]) // 2 + dV
                out[r, 3, j] = typ[j] + w1deg[j]
                out[r, 4, j] = typ[j] + w1all[j] // 2
            sizes[r, 0] = nv
            sizes[r, 1] = k
            r += 1
        if k == si.size:
            break
        lb = et[k]
        for j in range(m):
            if et_c[lb] < p_et[j, lb]:
                ce[j] += 1
        et_c[lb] += 1
        for side in range(2):
            if side == 0:
                x, t, xl, xd, c1, c2, z = si[k], st[k], r_out_l[k], r_out[k], L + 1 + lb, 2 * L + 1, Zo[lb]
            else:
                x, t, xl, xd, c1, c2, z = di[k], dt[k], r_in_l[k], r_in[k], lb, L, Zi[lb]
            if not seen[x]:
                seen[x] = True
                a = vt_c[t]
                for j in range(m):
                    b = p_vt[j, t]
                    dd = abs(a + 1 - b) - abs(a - b)
                    typ[j] += dd + abs(p_nV[j] - nv - 1) - abs(p_nV[j] - nv)
                    dtyp[j] += dd
                    if a < b:
                        cv[j] += 1
                vt_c[t] = a + 1
                nv += 1
                if with_classes:
                    vhash[x] = Zt[t]
                    _class_move(cls, pidx, u_mult, dcls, vhash[x], 1)  # isolated vertex (t, {}, {})
            if with_classes:
                old = vhash[x]
                vhash[x] = old + z
                _class_move(cls, pidx, u_mult, dcls, old, -1)
                _class_move(cls, pidx, u_mult, dcls, old + z, 1)
            _coord_step(SG, c1, xl, s_off, s_len, s_flat, w1all, w1deg, False)
            _coord_step(SG, c2, xd, s_off, s_len, s_flat, w1all, w1deg, True)
    return out, sizes


def _ranks(key: np.ndarray) -> np.ndarray:
    """rank[k] = number of positions k' < k with key[k'] == key[k]."""
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    rank = np.empty(key.size, dtype=np.int64)
    rank[order] = np.arange(key.size) - np.repeat(start, np.diff(np.r_[start, key.size]))
    return rank


def _run_stream(edges, record: np.ndarray, L: int, ba: _BankArrays, bounds: Sequence[str] = BOUNDS):
    s, st, d, dt, et = (np.asarray(a, dtype=np.int64) for a in edges)
    if (st.size and max(int(st.max()), int(dt.max())) >= ba.T) or (et.size and int(et.max()) >= L):
        raise ValueError("vertex type or edge label out of range of the prototype bank")
    E = s.size
    record = np.ascontiguousarray(record, dtype=np.int64)
    if record.size and (np.any(np.diff(record) < 0) or record[0] < 0 or record[-1] > E):
        # as StreamGED.add_edges: a record point outside the edges would give a silent row of zeros
        raise ValueError("record_at must be non-decreasing and within [0, number of edges]")
    ids, inv = np.unique(np.concatenate([s, d]), return_inverse=True)
    inv = inv.ravel().astype(np.int64)
    si, di = inv[:E], inv[E:]
    vals, sizes = _relax_stream(si, st, di, dt, et, _ranks(si * L + et), _ranks(si), _ranks(di * L + et),
                                _ranks(di), ids.size, record, "CPT" in bounds, L, ba.T, ba.Zt, ba.Zi, ba.Zo, ba.nV,
                                ba.nE, ba.vt, ba.et, ba.u_hash, ba.u_mult, ba.s_off, ba.s_len, ba.s_flat)
    return vals[:, [BOUNDS.index(b) for b in bounds], :], sizes


def _stream_types(es: EdgeStream) -> int:
    """Number of vertex types of a stream (types are 0 .. T - 1, T >= L)."""
    T = es.L
    if es.src_type.size:
        T = max(T, int(es.src_type.max()) + 1, int(es.dst_type.max()) + 1)
    return T


def _check(record, n: Optional[int] = None) -> np.ndarray:
    """Record points as int64; sorted, without duplicates and within [0, n] (n = number of edges of the graph)."""
    record = np.asarray(record, dtype=np.int64)
    if record.size and (np.any(np.diff(record) <= 0) or record[0] < 0):
        raise ValueError("record points must be sorted, non-negative and without duplicates")
    if n is not None and record.size and record[-1] > n:
        raise ValueError(f"record point {int(record[-1])} beyond the {n} edges of the graph")
    return record


def _bounds(bounds: Sequence[str]) -> Tuple[str, ...]:
    out = tuple(str(b).upper() for b in bounds)
    for b in out:
        if b not in BOUNDS:
            raise ValueError(f"unknown bound {b!r}; expected one of {BOUNDS}")
    return out


def prefix_relaxations(es: EdgeStream, gid: int, record: np.ndarray, bank: PrototypeBank,
                       bounds: Sequence[str] = BOUNDS) -> Tuple[np.ndarray, np.ndarray]:
    """The bounds of the prefixes of graph `gid` after record[i] edges (sorted, without duplicates) against every
    prototype of `bank`, in one pass: values (R, len(bounds), m) in half units and sizes (R, 2) (|V|, |E|)."""
    record = _check(record, es.num_edges(gid))
    n = int(record.max()) if record.size else 0
    return _run_stream(es.edges(gid, n), record, es.L, _bank_arrays(bank, _stream_types(es)), _bounds(bounds))


@dataclass
class RelaxTrajectory:
    gid: int
    record_at: np.ndarray  # (R,) numbers of edges
    values: np.ndarray  # (R, len(bounds), m) half units
    sizes: np.ndarray  # (R, 2): |V|, |E|
    seconds: float  # time of the pass over the edges


_G: dict = {}


def _init(es: EdgeStream, ba: _BankArrays, bounds: Tuple[str, ...]) -> None:
    _G["es"], _G["ba"], _G["bounds"] = es, ba, bounds
    if len(es.gids):  # load (or compile) the numba pass once per process, outside the timed passes
        g = int(es.gids[0])
        k = min(16, es.num_edges(g))
        try:
            _run_stream(es.edges(g, k), np.array([k], dtype=np.int64), es.L, ba, bounds)
        except ValueError:
            pass


def _work(task) -> RelaxTrajectory:
    gid, record = task
    es, ba = _G["es"], _G["ba"]
    n = int(record.max()) if record.size else 0
    edges = es.edges(gid, n)
    t = time.perf_counter()
    vals, sizes = _run_stream(edges, record, es.L, ba, _G["bounds"])
    return RelaxTrajectory(gid, record, vals, sizes, time.perf_counter() - t)


def relax_trajectories(es: EdgeStream, bank: PrototypeBank, record: Mapping[int, np.ndarray],
                       bounds: Sequence[str] = BOUNDS, workers: Optional[int] = None) -> Dict[int, RelaxTrajectory]:
    """The bounds of every graph of `record` after record[gid] edges (one pass per graph, in parallel over graphs).
    Record points are sorted and deduplicated (as :func:`isgad.embed.trajectories`); a point outside [0, number of
    edges of the graph] raises ValueError."""
    bounds = _bounds(bounds)
    ba = _bank_arrays(bank, _stream_types(es))
    tasks = [(int(g), _check(np.unique(np.asarray(r, dtype=np.int64)), es.num_edges(int(g))))
             for g, r in record.items()]
    tasks.sort(key=lambda t: -(int(t[1].max()) if t[1].size else 0))  # longest graphs first
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1 or len(tasks) < 2:
        _init(es, ba, bounds)
        res = [_work(t) for t in tasks]
    else:
        with mp.get_context("fork").Pool(min(workers, len(tasks)), initializer=_init,
                                         initargs=(es, ba, bounds)) as pool:
            res = list(pool.imap_unordered(_work, tasks, chunksize=1))
    return {tr.gid: tr for tr in res}


# --------------------------------------------------------------------------------------------- features ---
class RelaxFeatures(StateFeatures):
    """:class:`GEDFeatures` with a relaxation of d_B in place of d_B: the same prototypes (those of the fitted `ged`),
    the same normalisation and residuals (``kind`` = "norm", "resid" or "both").

    The residual coordinate (bound / 2 - (|dV| + |dE|)) / (|V_G| + |E_G|) is degenerate for two bounds: it is
    identically 0 for SIZE, and for CPT (which ignores the edges and is below SIZE in about half of the StreamSpot
    pairs) it is negative and of the order of -|E_P| / (|V_G| + |E_G|) on short prefixes (down to about -1e5), so it
    dominates the unstandardised "both" view. Only the "norm" view of these two bounds is a fair ablation;
    :meth:`describe` says so."""

    #: bounds whose residual coordinate is degenerate (see the class docstring)
    DEGENERATE_RESID = {"SIZE": "identically 0 (SIZE is the size part of d_B)",
                        "CPT": "CPT ignores the edges and can be far below SIZE: negative residuals down to about "
                               "-|E_P| / (|V_G| + |E_G|) that dominate the 'both' view unless standardised"}

    def __init__(self, ged: GEDFeatures, bound: str, kind: str = "both", workers: Optional[int] = None):
        bound = str(bound).upper()
        if bound not in BOUNDS:
            raise ValueError(f"unknown bound {bound!r}; expected one of {BOUNDS}")
        if kind not in ("norm", "resid", "both"):
            raise ValueError(kind)
        self.ged = ged
        self.bound = bound
        self.kind = kind
        self.workers = workers
        self.name = f"relax-{bound.lower()}-{kind}-m{ged.m}"
        self.seconds = 0.0  # time of the passes over the edges in the last transform (sum over workers)
        self.edges = 0
        self.stats: dict = {}  # counters of the last transform (stored with the timing by isgad.experiment)

    @property
    def bank(self) -> Optional[PrototypeBank]:
        return self.ged.bank

    def fit(self, es, train, groups, seed=0):
        if self.ged.bank is None:
            self.ged.fit(es, train, groups, seed)
        return self

    def raw(self, es: EdgeStream, record: Mapping[int, np.ndarray]) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """{gid: (relaxation in half units (R, m), sizes (R, 2))} at the sorted, unique record points."""
        if self.ged.bank is None:
            raise RuntimeError("fit the GEDFeatures (or this object) first")
        tr = relax_trajectories(es, self.ged.bank, record, (self.bound,), self.workers or self.ged.workers)
        self.seconds = sum(t.seconds for t in tr.values())
        self.edges = sum(int(t.record_at.max()) for t in tr.values() if t.record_at.size)
        self.stats = {"graphs": len(tr), "states": int(sum(t.record_at.size for t in tr.values())),
                      "prototypes": int(self.ged.bank.m)}
        return {g: (t.values[:, 0, :], t.sizes) for g, t in tr.items()}

    def from_raw(self, values: np.ndarray, sizes: np.ndarray) -> np.ndarray:
        """The layout of :meth:`GEDFeatures.from_raw` (normalised values and / or residuals) for these values."""
        view = copy.copy(self.ged)
        view.kind = self.kind
        return view.from_raw(values, sizes)

    def transform(self, es, record):
        out = {}
        for g, (v, s) in self.raw(es, record).items():
            out[g] = self.from_raw(v, s)
        return out

    def describe(self):
        d = {"name": self.name, "bound": self.bound, "m": self.ged.m, "kind": self.kind,
             "prototypes": [int(p) for p in self.ged.prototypes]}
        if self.bound in self.DEGENERATE_RESID and self.kind != "norm":
            d["note"] = ("residual columns (m .. 2m - 1 in 'both') are degenerate: "
                         + self.DEGENERATE_RESID[self.bound] + "; report the 'norm' view")
        return d
