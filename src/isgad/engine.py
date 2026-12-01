"""Incremental branch-based graph edit distance along an edge stream (dynamic Hungarian on branch classes).

For a growing graph G and m fixed reference graphs (prototypes) P_1..P_m, :class:`StreamGED` keeps, after every
edge of G, the exact optimal value of the bipartite assignment problem d_B(G, P_j) of :mod:`isgad.branches` for
every j, and the corresponding optimal primal (flows) and dual (potentials) solutions.

The assignment problem is solved on branch classes: rows are the classes of G (supply = number of vertices with
that branch) plus an epsilon row (supply |V(P_j)|, insertions); columns are the classes of P_j plus an epsilon
column (demand |V(G)|, deletions). A class is an immutable branch, so its costs never change; every event of the
stream is a change of supplies:

* a new vertex adds one unit of supply to its class and one unit of demand to the epsilon column - the incremental
  assignment step of Toroslu & Ucoluk (new row and new column);
* a new edge u -> v moves u to the class with one more outgoing edge of that label, and v to the class with one
  more incoming edge - the row change of the dynamic Hungarian algorithm of Mills-Tettey et al.: one unit of flow
  of the old class is unmatched, the dual of a new class is initialised to min_c (cost - v_c), and one Hungarian
  stage (shortest augmenting path on reduced costs, with dual update) restores optimality.

Costs are integers in half units. Rules that keep the solution exact (see docs/method.md):

* *delta rows*: the cost row of the class reached by adding one edge of label l differs from the old row by -1, 0
  or +1 in every column (``[|X| >= |Y_c|] - [X(l) < Y_c(l)]``, +1 for epsilon) and is computed in O(B) from it;
* *in-place row change*: a vertex alone in its class changes the row of its class in place; one fused pass
  computes the new costs, the new feasible dual and the reduced cost of the arc carrying its unit of flow, and a
  stage runs only if that arc is no longer admissible;
* *saturated rows*: if the out- (in-) degree of the class and its number of l-edges are at least those of every
  class of prototype j, every cost of the row grows by exactly 1 for that prototype: the row dual grows by 1 and
  the flow does not move (O(1), lazy row offset);
* *released unit*: when a vertex moves to another class (always if its old class keeps other vertices), the unit
  released is preferably on an arc that is admissible for the new class, so that no stage is needed;
* *stage*: on ties the target column is settled first, and the search stops as soon as the target is at the
  current minimum distance.

With ``onesided=True`` the engine maintains the one-sided (containment) distance d_B+ of :mod:`isgad.branches`
instead: substitution costs ``2 [t != t'] + sum_l (X(l) - Y(l))^+`` (in and out), deletions unchanged, insertions
free. Since ``(X - Y)^+`` summed over the labels is ``max(|X|, |Y|) - sum min`` with |Y| replaced by 0, the same code
runs with the prototype degrees of the cost model set to 0 and the insertion costs set to 0: the delta of one more
l-edge becomes ``[X(l) >= Y_c(l)]`` in {0, 1} and a row is saturated as soon as ``X(l) >= max_c Y_c(l)``.

Four of the rules above can be switched off for ablation: delta rows (``delta_rows``), saturated rows
(``saturated``), in-place row change (``inplace``) and the early stop of a stage (``early_stop``); every combination
gives the same optimal values.

Branch classes are interned with an additive 64-bit hash updated in O(1) per edge; a hash hit is always checked
against the stored branch. After a hash collision (or a removal inside a probe chain) the same branch can occupy two
slots: the transportation problem then has two identical rows, which leaves the optimal value unchanged.

Storage: the cost, flow and transposed-flow arrays C, F, F^T hold one block per prototype j, of A_cap x (B_j + 1)
entries (no padding to the largest prototype): row-major (slot, column) in C and F, column-major in F^T, block j
starting at A_cap coff[j] with coff[j] = sum_{i < j} (B_i + 1). The number A_cap of class slots starts at
``class_capacity`` (default 16) and doubles when every slot is live, the live state being copied; since slots are
handed out and recycled in the same order whatever the capacity, every capacity gives the same flows, duals and
values. Inner loops index the blocks with unsigned offsets (numba then omits the negative-index check). Memory is
3 A_cap sum_j (B_j + 1) int32 for these arrays plus O(A_cap (m + L) + |V_G|) for the rest, where A_cap =
class_capacity 2^k is the smallest such value not below the peak number of live classes (A_cap < 2 x peak once the
peak exceeds class_capacity).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from numba import int32, int64, uint64, boolean, types
from numba.experimental import jitclass
from numba.typed import Dict

from .branches import BranchClasses

__all__ = ["PrototypeBank", "StreamGED", "make_bank"]


@dataclass
class PrototypeBank:
    """Branch classes of m prototype graphs, concatenated (class c of prototype j is row offsets[j] + c)."""

    L: int
    offsets: np.ndarray  # (m + 1,)
    vtype: np.ndarray  # (sum B,)
    cin: np.ndarray  # (sum B, L) int32
    cout: np.ndarray
    mult: np.ndarray  # (sum B,)
    nV: np.ndarray  # (m,)
    nE: np.ndarray  # (m,)

    @property
    def m(self) -> int:
        return self.offsets.size - 1

    def size(self, j: int) -> int:
        return int(self.nV[j] + self.nE[j])


def make_bank(prototypes: Sequence[BranchClasses], L: int) -> PrototypeBank:
    sizes = [p.size for p in prototypes]
    return PrototypeBank(
        L=L, offsets=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
        vtype=np.concatenate([p.vtype for p in prototypes]).astype(np.int64),
        cin=np.vstack([p.cin for p in prototypes]).astype(np.int32),
        cout=np.vstack([p.cout for p in prototypes]).astype(np.int32),
        mult=np.concatenate([p.mult for p in prototypes]).astype(np.int64),
        nV=np.array([p.num_vertices for p in prototypes], dtype=np.int64),
        nE=np.array([p.num_edges for p in prototypes], dtype=np.int64))


_spec = [
    ("L", int64), ("m", int64), ("W", int64), ("B", int64[:]),
    # columns of prototype j in C, F and F^T: coff[j] .. coff[j] + B[j] (the last one is epsilon); Wt = coff[m]
    ("coff", int64[:]), ("Wt", int64),
    # cost model (one-sided d_B+) and ablation switches of the rules (all True = default)
    ("onesided", boolean), ("delta_rows", boolean), ("saturated", boolean), ("inplace", boolean),
    ("early_stop", boolean),
    # prototypes, padded to W columns (column B[j] = epsilon): types, degree terms of the cost model (in / out
    # degrees; 0 for d_B+), label counts (label-major), multiplicities, insertion costs (epsilon row; 0 for d_B+)
    ("PT", int64[:, :]), ("PDI", int64[:, :]), ("PDO", int64[:, :]), ("PI", int32[:, :, :]), ("PO", int32[:, :, :]),
    ("PM", int64[:, :]), ("PE", int64[:, :]),
    ("max_din", int64[:]), ("max_dout", int64[:]), ("max_in", int64[:, :]), ("max_out", int64[:, :]),
    ("p_nV", int64[:]), ("p_nE", int64[:]),
    # vertices of G
    ("vmap", types.DictType(int64, int64)), ("nv", int64), ("vclass", int64[:]), ("ne", int64),
    # branch classes of G (slots)
    ("cmap", types.DictType(uint64, int64)), ("ccap", int64), ("c_type", int64[:]), ("c_in", int32[:, :]),
    ("c_out", int32[:, :]), ("c_din", int64[:]), ("c_dout", int64[:]), ("c_hash", uint64[:]), ("c_key", uint64[:]),
    ("c_mult", int64[:]), ("free", int64[:]), ("nfree", int64),
    ("active", int64[:]), ("apos", int64[:]), ("nactive", int64),
    # solvers: rows = class slots (index ccap = epsilon row), columns c = 0..B[j] of prototype j (B[j] = epsilon);
    # C[q + r (B[j] + 1) + c], F[same], FT[ccap (coff[j] + c) + r] with q = ccap coff[j]; per prototype: roff, u
    # (slot), v (column c < W)
    ("C", int32[:]), ("roff", int64[:, :]), ("F", int32[:]), ("FT", int32[:]), ("u", int64[:, :]),
    ("FE", int64[:, :]), ("uE", int64[:]), ("v", int64[:, :]), ("value", int64[:]),
    # hashing
    ("Zt", uint64[:]), ("Zi", uint64[:]), ("Zo", uint64[:]),
    # scratch for the stages
    ("dist", int64[:]), ("done", boolean[:]), ("pred", int64[:]), ("rdist", int64[:]), ("rvia", int64[:]),
    ("reached", int64[:]), ("nreached", int64), ("tmp_in", int32[:]), ("tmp_out", int32[:]), ("cand", int64[:]),
    ("sup_in", int64[:]), ("sup_out", int64[:]),
    # statistics
    ("n_insert", int64), ("n_move", int64), ("n_newclass", int64), ("n_relabel", int64), ("n_hub", int64),
    ("n_hub_move", int64), ("n_tight", int64), ("n_stage", int64), ("n_pops", int64), ("n_reach", int64),
]

_INF = np.int64(1) << np.int64(60)


@jitclass(_spec)
class _Engine:
    def __init__(self, L, off, p_type, p_in, p_out, p_mult, p_nV, p_nE, Zt, Zi, Zo, ccap, onesided, delta_rows,
                 saturated, inplace, early_stop):
        self.L = L
        m = off.size - 1
        self.m = m
        self.onesided = onesided
        self.delta_rows = delta_rows
        self.saturated = saturated
        self.inplace = inplace
        self.early_stop = early_stop
        self.B = np.empty(m, dtype=np.int64)
        W = 0
        for j in range(m):
            self.B[j] = off[j + 1] - off[j]
            if self.B[j] + 1 > W:
                W = self.B[j] + 1
        self.W = W
        self.coff = np.zeros(m + 1, dtype=np.int64)
        for j in range(m):
            self.coff[j + 1] = self.coff[j] + self.B[j] + 1
        self.Wt = self.coff[m]
        self.PT = np.full((m, W), -1, dtype=np.int64)
        self.PDI = np.zeros((m, W), dtype=np.int64)
        self.PDO = np.zeros((m, W), dtype=np.int64)
        self.PI = np.zeros((m, L, W), dtype=np.int32)
        self.PO = np.zeros((m, L, W), dtype=np.int32)
        self.PM = np.zeros((m, W), dtype=np.int64)
        self.PE = np.zeros((m, W), dtype=np.int64)
        self.max_din = np.zeros(m, dtype=np.int64)
        self.max_dout = np.zeros(m, dtype=np.int64)
        self.max_in = np.zeros((m, L), dtype=np.int64)
        self.max_out = np.zeros((m, L), dtype=np.int64)
        for j in range(m):
            for c in range(self.B[j]):
                g = off[j] + c
                self.PT[j, c] = p_type[g]
                self.PM[j, c] = p_mult[g]
                di = 0
                do = 0
                for l in range(L):
                    self.PI[j, l, c] = p_in[g, l]
                    self.PO[j, l, c] = p_out[g, l]
                    di += p_in[g, l]
                    do += p_out[g, l]
                    if p_in[g, l] > self.max_in[j, l]:
                        self.max_in[j, l] = p_in[g, l]
                    if p_out[g, l] > self.max_out[j, l]:
                        self.max_out[j, l] = p_out[g, l]
                if onesided:  # Gamma+(X, Y) = max(|X|, 0) - sum_l min(X(l), Y(l)); insertions are free
                    di = 0
                    do = 0
                    self.PE[j, c] = 0
                else:
                    self.PE[j, c] = 2 + di + do  # insertion cost (epsilon row)
                self.PDI[j, c] = di
                self.PDO[j, c] = do
                if di > self.max_din[j]:
                    self.max_din[j] = di
                if do > self.max_dout[j]:
                    self.max_dout[j] = do
            self.PE[j, self.B[j]] = 0
        self.p_nV = p_nV
        self.p_nE = p_nE
        self.Zt = Zt
        self.Zi = Zi
        self.Zo = Zo
        self.vmap = Dict.empty(key_type=int64, value_type=int64)
        self.nv = 0
        self.ne = 0
        self.vclass = np.empty(1024, dtype=np.int64)
        self.cmap = Dict.empty(key_type=uint64, value_type=int64)
        self._alloc_classes(ccap)
        self.dist = np.empty(W, dtype=np.int64)
        self.done = np.zeros(W, dtype=np.bool_)
        self.pred = np.empty(W, dtype=np.int64)
        self.tmp_in = np.zeros(L, dtype=np.int32)
        self.tmp_out = np.zeros(L, dtype=np.int32)
        self.cand = np.empty(W, dtype=np.int64)
        self.sup_in = np.empty(L, dtype=np.int64)
        self.sup_out = np.empty(L, dtype=np.int64)
        # empty G: every vertex of P_j is inserted from the epsilon row
        self.FE = np.zeros((m, W), dtype=np.int64)
        self.uE = np.zeros(m, dtype=np.int64)
        self.v = np.zeros((m, W), dtype=np.int64)
        self.value = np.zeros(m, dtype=np.int64)
        for j in range(m):
            for c in range(self.B[j]):
                self.FE[j, c] = self.PM[j, c]
                self.v[j, c] = self.PE[j, c]
                self.value[j] += self.PM[j, c] * self.PE[j, c]
        self.n_insert = 0
        self.n_move = 0
        self.n_newclass = 0
        self.n_relabel = 0
        self.n_hub = 0
        self.n_hub_move = 0
        self.n_tight = 0
        self.n_stage = 0
        self.n_pops = 0
        self.n_reach = 0

    # ------------------------------------------------------------------------------------------ storage --
    def _alloc_classes(self, ccap):
        L = self.L
        m = self.m
        Wt = self.Wt
        self.ccap = ccap
        self.c_type = np.zeros(ccap, dtype=np.int64)
        self.c_in = np.zeros((ccap, L), dtype=np.int32)
        self.c_out = np.zeros((ccap, L), dtype=np.int32)
        self.c_din = np.zeros(ccap, dtype=np.int64)
        self.c_dout = np.zeros(ccap, dtype=np.int64)
        self.c_hash = np.zeros(ccap, dtype=np.uint64)
        self.c_key = np.zeros(ccap, dtype=np.uint64)
        self.c_mult = np.zeros(ccap, dtype=np.int64)
        self.free = np.empty(ccap, dtype=np.int64)
        for i in range(ccap):
            self.free[i] = ccap - 1 - i
        self.nfree = ccap
        self.active = np.empty(ccap, dtype=np.int64)
        self.apos = np.full(ccap, -1, dtype=np.int64)
        self.nactive = 0
        self.C = np.zeros(ccap * Wt, dtype=np.int32)
        self.roff = np.zeros((m, ccap), dtype=np.int64)
        self.F = np.zeros(ccap * Wt, dtype=np.int32)
        self.FT = np.zeros(ccap * Wt, dtype=np.int32)
        self.u = np.zeros((m, ccap), dtype=np.int64)
        self.rdist = np.full(ccap + 1, -1, dtype=np.int64)
        self.rvia = np.empty(ccap + 1, dtype=np.int64)
        self.reached = np.empty(ccap + 1, dtype=np.int64)
        self.nreached = 0

    def _grow_classes(self):
        """Doubles the number of class slots (every slot is live), copying the live state. Called only between
        stages (from _new_slot), so the scratch arrays of the stages hold no state. C, F and F^T are replaced one
        after the other (the old one is freed when replaced), so that at most one of them exists in both sizes."""
        old = self.ccap
        new = 2 * old
        L = self.L
        m = self.m
        Wt = self.Wt
        # per-slot arrays (slots old..new-1 are free: zero branch, apos -1)
        c_type = np.zeros(new, dtype=np.int64)
        c_type[:old] = self.c_type
        self.c_type = c_type
        c_in = np.zeros((new, L), dtype=np.int32)
        c_in[:old] = self.c_in
        self.c_in = c_in
        c_out = np.zeros((new, L), dtype=np.int32)
        c_out[:old] = self.c_out
        self.c_out = c_out
        c_din = np.zeros(new, dtype=np.int64)
        c_din[:old] = self.c_din
        self.c_din = c_din
        c_dout = np.zeros(new, dtype=np.int64)
        c_dout[:old] = self.c_dout
        self.c_dout = c_dout
        c_hash = np.zeros(new, dtype=np.uint64)
        c_hash[:old] = self.c_hash
        self.c_hash = c_hash
        c_key = np.zeros(new, dtype=np.uint64)
        c_key[:old] = self.c_key
        self.c_key = c_key
        c_mult = np.zeros(new, dtype=np.int64)
        c_mult[:old] = self.c_mult
        self.c_mult = c_mult
        active = np.empty(new, dtype=np.int64)
        active[:old] = self.active
        self.active = active
        apos = np.full(new, -1, dtype=np.int64)
        apos[:old] = self.apos
        self.apos = apos
        roff = np.zeros((m, new), dtype=np.int64)
        roff[:, :old] = self.roff
        self.roff = roff
        u = np.zeros((m, new), dtype=np.int64)
        u[:, :old] = self.u
        self.u = u
        free = np.empty(new, dtype=np.int64)
        for i in range(new - old):
            free[i] = new - 1 - i
        self.free = free
        self.nfree = new - old
        self.rdist = np.full(new + 1, -1, dtype=np.int64)
        self.rvia = np.empty(new + 1, dtype=np.int64)
        self.reached = np.empty(new + 1, dtype=np.int64)
        self.nreached = 0
        # cost and flow arrays, one at a time. Each is read, copied and replaced inside its own method: numba
        # releases the references a method takes only when it returns, so the old array is freed before the next
        # one is allocated (measured: peak 7/6 instead of 3/2 of the new arrays)
        self._grow_C(old, new)
        self._grow_F(old, new)
        self._grow_FT(old, new)
        self.ccap = new

    def _grow_C(self, old, new):
        """Block j of C (rows of slots 0..old-1) moves from old * coff[j] to new * coff[j]."""
        Y = np.zeros(new * self.Wt, dtype=np.int32)
        X = self.C
        for j in range(self.m):
            o = self.coff[j]
            n = old * (self.B[j] + 1)
            Y[new * o:new * o + n] = X[old * o:old * o + n]
        self.C = Y

    def _grow_F(self, old, new):
        """Block j of F (rows of slots 0..old-1) moves from old * coff[j] to new * coff[j]."""
        Y = np.zeros(new * self.Wt, dtype=np.int32)
        X = self.F
        for j in range(self.m):
            o = self.coff[j]
            n = old * (self.B[j] + 1)
            Y[new * o:new * o + n] = X[old * o:old * o + n]
        self.F = Y

    def _grow_FT(self, old, new):
        """Column k of F^T (every prototype; slots 0..old-1) moves from old * k to new * k."""
        Y = np.zeros(new * self.Wt, dtype=np.int32)
        X = self.FT
        for k in range(self.Wt):
            Y[new * k:new * k + old] = X[old * k:old * k + old]
        self.FT = Y

    def _new_slot(self):
        if self.nfree == 0:
            self._grow_classes()
        self.nfree -= 1
        s = self.free[self.nfree]
        self.apos[s] = self.nactive
        self.active[self.nactive] = s
        self.nactive += 1
        return s

    def _release_slot(self, s):
        del self.cmap[self.c_key[s]]
        p = self.apos[s]
        last = self.active[self.nactive - 1]
        self.active[p] = last
        self.apos[last] = p
        self.nactive -= 1
        self.apos[s] = -1
        self.free[self.nfree] = s
        self.nfree += 1

    # ------------------------------------------------------------------------------------------ classes --
    def _same(self, s, t):
        """Is slot s the branch (t, tmp_in, tmp_out)?"""
        if self.c_type[s] != t:
            return False
        c_in = self.c_in
        c_out = self.c_out
        tin = self.tmp_in
        tout = self.tmp_out
        for l in range(self.L):
            if c_in[s, l] != tin[l] or c_out[s, l] != tout[l]:
                return False
        return True

    def _find(self, h, t):
        """Slot of the branch (t, tmp_in, tmp_out) with hash h, or -1."""
        key = h
        for _ in range(64):
            if key not in self.cmap:
                return -1
            s = self.cmap[key]
            if self._same(s, t):
                return s
            key = key * np.uint64(0x9E3779B97F4A7C15) + np.uint64(1)
        return -1

    def _set_key(self, s, h):
        key = h
        while key in self.cmap:
            key = key * np.uint64(0x9E3779B97F4A7C15) + np.uint64(1)
        self.cmap[key] = s
        self.c_key[s] = key
        self.c_hash[s] = h

    def _register(self, s, h, t):
        """Stores the branch (t, tmp_in, tmp_out) in slot s."""
        self._set_key(s, h)
        self.c_type[s] = t
        din = 0
        dout = 0
        for l in range(self.L):
            self.c_in[s, l] = self.tmp_in[l]
            self.c_out[s, l] = self.tmp_out[l]
            din += self.tmp_in[l]
            dout += self.tmp_out[l]
        self.c_din[s] = din
        self.c_dout[s] = dout
        self.c_mult[s] = 0

    def _saturated(self, j, da, na, lab, out):
        """Does one more edge (lab, out) raise every cost of a class by exactly one for prototype j? da and na are
        the degree of the class on that side and its number of lab-edges before the edge (for d_B+ the degree
        condition always holds: max_din = max_dout = 0)."""
        if out:
            return da >= self.max_dout[j] and na >= self.max_out[j, lab]
        return da >= self.max_din[j] and na >= self.max_in[j, lab]

    def _row_from_scratch(self, j, s):
        """Cost row of slot s for prototype j and its feasible dual u = min_c (cost - v_c). With the degree terms
        PDI = PDO = 0 of d_B+, max(d, 0) - common = sum_l (X(l) - Y(l))^+. The label supports of the branch are
        collected once (O(L)), then every column costs O(|support|) instead of O(L)."""
        t = self.c_type[s]
        din = self.c_din[s]
        dout = self.c_dout[s]
        Bj = self.B[j]
        o = self.coff[j]
        qs = np.uint64(self.ccap * o + s * (Bj + 1))
        C = self.C
        v = self.v
        si = self.sup_in
        so = self.sup_out
        ni = 0
        no = 0
        for l in range(self.L):
            if self.c_in[s, l] > 0:
                si[ni] = l
                ni += 1
            if self.c_out[s, l] > 0:
                so[no] = l
                no += 1
        best = _INF
        for c in range(Bj):
            common_in = 0
            common_out = 0
            for k in range(ni):
                l = si[k]
                a = self.c_in[s, l]
                b = self.PI[j, l, c]
                common_in += a if a < b else b
            for k in range(no):
                l = so[k]
                a = self.c_out[s, l]
                b = self.PO[j, l, c]
                common_out += a if a < b else b
            pdi = self.PDI[j, c]
            pdo = self.PDO[j, c]
            mi = din if din > pdi else pdi
            mo = dout if dout > pdo else pdo
            cost = mi - common_in + mo - common_out
            if t != self.PT[j, c]:
                cost += 2
            C[qs + np.uint64(c)] = cost
            x = cost - v[j, c]
            if x < best:
                best = x
        cost = 2 + din + dout
        C[qs + np.uint64(Bj)] = cost
        x = cost - v[j, Bj]
        if x < best:
            best = x
        self.roff[j, s] = 0
        self.u[j, s] = best

    # ------------------------------------------------------------------------------------------- stages --
    def _cost(self, j, r, c):
        if r == self.ccap:  # epsilon row
            return self.PE[j, c]
        return self.C[self.ccap * self.coff[j] + r * (self.B[j] + 1) + c] + self.roff[j, r]

    def _add_flow(self, j, r, c, x):
        if r == self.ccap:
            self.FE[j, c] += x
        else:
            o = self.coff[j]
            self.F[self.ccap * o + r * (self.B[j] + 1) + c] += x
            self.FT[self.ccap * (o + c) + r] += x

    def _reach_row(self, j, r, d, via):
        """Adds row r to the Hungarian tree at distance d and relaxes its arcs."""
        self.rdist[r] = d
        self.rvia[r] = via
        self.reached[self.nreached] = r
        self.nreached += 1
        self.n_reach += 1
        nc = self.B[j] + 1
        dist = self.dist
        pred = self.pred
        v = self.v
        if r == self.ccap:
            PE = self.PE
            base = d - self.uE[j]
            for c in range(nc):  # final columns have dist <= d <= x: never updated
                x = base + PE[j, c] - v[j, c]
                if x < dist[c]:
                    dist[c] = x
                    pred[c] = r
        else:
            C = self.C
            o = self.coff[j]
            qr = np.uint64(self.ccap * o + r * nc)
            base = d + self.roff[j, r] - self.u[j, r]
            for c in range(nc):
                x = base + C[qr + np.uint64(c)] - v[j, c]
                if x < dist[c]:
                    dist[c] = x
                    pred[c] = r

    def _stage(self, j, s, t):
        """Shortest augmenting path from row s (one unit of excess) to column t (one unit of deficit). Without
        early_stop, the textbook stage: ties are broken by column index, every row on a backward arc of a settled
        column is reached, and the search ends when t is settled."""
        self.n_stage += 1
        early = self.early_stop
        nc = self.B[j] + 1
        dist = self.dist
        done = self.done
        pred = self.pred
        for c in range(nc):
            dist[c] = _INF
            done[c] = False
            pred[c] = -1
        self.nreached = 0
        self._reach_row(j, s, 0, -1)
        FT = self.FT
        FE = self.FE
        o = self.coff[j]
        active = self.active
        rdist = self.rdist
        eps = self.ccap
        D = 0
        while True:
            if early:
                best = dist[t]
                cmin = t
            else:
                best = _INF
                cmin = -1
            for c in range(nc):
                if not done[c] and dist[c] < best:
                    best = dist[c]
                    cmin = c
            if best >= _INF:
                raise RuntimeError("no augmenting path")
            self.n_pops += 1
            done[cmin] = True
            D = best
            if cmin == t:
                break
            qcol = np.uint64(self.ccap * (o + cmin))
            # backward arcs: rows sending flow to column cmin (reduced cost 0). As soon as t is at distance D
            # it is the next column to become final (ties go to t), so the remaining rows need not be reached.
            for k in range(self.nactive):
                r = active[k]
                if rdist[r] < 0 and FT[qcol + np.uint64(r)] > 0:
                    self._reach_row(j, r, D, cmin)
                    if early and dist[t] <= D:
                        break
            if (dist[t] > D or not early) and rdist[eps] < 0 and FE[j, cmin] > 0:
                self._reach_row(j, eps, D, cmin)
        # dual update
        for k in range(self.nreached):
            r = self.reached[k]
            if r == eps:
                self.uE[j] += D - rdist[r]
            else:
                self.u[j, r] += D - rdist[r]
        v = self.v
        for c in range(nc):
            if done[c]:
                v[j, c] -= D - dist[c]
        # augmentation along the path
        c = t
        while True:
            r = pred[c]
            self._add_flow(j, r, c, 1)
            self.value[j] += self._cost(j, r, c)
            if r == s:
                break
            c2 = self.rvia[r]
            self._add_flow(j, r, c2, -1)
            self.value[j] -= self._cost(j, r, c2)
            c = c2
        for k in range(self.nreached):
            rdist[self.reached[k]] = -1

    def _place(self, j, s, cstar):
        """Routes one unit from row s to column cstar (which lacks one unit): admissible arc or one stage."""
        x = self.C[self.ccap * self.coff[j] + s * (self.B[j] + 1) + cstar] + self.roff[j, s]
        if x - self.u[j, s] - self.v[j, cstar] == 0:
            self._add_flow(j, s, cstar, 1)
            self.value[j] += x
            self.n_tight += 1
        else:
            self._stage(j, s, cstar)

    def _unmatch(self, j, a, c):
        self._add_flow(j, a, c, -1)
        self.value[j] -= self.C[self.ccap * self.coff[j] + a * (self.B[j] + 1) + c] + self.roff[j, a]

    # ----------------------------------------------------------------------------------------- row moves --
    def _relabel_row(self, j, a, lab, out, da, na):
        """Row change (Mills-Tettey et al.) of the singleton class a that gains one edge (lab, out); da and na
        are its degree on that side and its number of lab-edges before the edge. One fused pass computes the
        new costs, the new feasible dual and the column of the unit of flow; a stage runs only if that unit is
        no longer on an admissible arc."""
        Bj = self.B[j]
        o = self.coff[j]
        C = self.C
        v = self.v
        F = self.F
        qa = np.uint64(self.ccap * o + a * (Bj + 1))
        if out:
            PD = self.PDO
            P = self.PO
        else:
            PD = self.PDI
            P = self.PI
        ra = self.roff[j, a]
        ua = self.u[j, a]
        minrc = _INF
        cstar = -1
        dstar = 0
        for c in range(Bj):
            delta = 0
            if da >= PD[j, c]:
                delta += 1
            if na < P[j, lab, c]:
                delta -= 1
            x = C[qa + np.uint64(c)] + delta
            C[qa + np.uint64(c)] = x
            rc = x + ra - ua - v[j, c]
            if rc < minrc:
                minrc = rc
            if F[qa + np.uint64(c)] > 0:
                cstar = c
                dstar = delta
        x = C[qa + np.uint64(Bj)] + 1
        C[qa + np.uint64(Bj)] = x
        rc = x + ra - ua - v[j, Bj]
        if rc < minrc:
            minrc = rc
        if F[qa + np.uint64(Bj)] > 0:
            cstar = Bj
            dstar = 1
        self.u[j, a] = ua + minrc
        self.value[j] += dstar
        if dstar != minrc:  # the unit's arc is no longer admissible: unmatch it and repair
            self._unmatch(j, a, cstar)
            self._stage(j, a, cstar)
        else:
            self.n_tight += 1

    def _relabel_scratch(self, j, a):
        """Row change of the singleton class a (whose branch is already updated) without delta rows: the row and a
        feasible dual are recomputed from scratch; a stage runs if the unit's arc is no longer admissible."""
        C = self.C
        F = self.F
        q = self.ccap * self.coff[j] + a * (self.B[j] + 1)
        cstar = 0
        for c in range(self.B[j] + 1):
            if F[q + c] > 0:
                cstar = c
                break
        old = C[q + cstar] + self.roff[j, a]
        self._row_from_scratch(j, a)
        self.value[j] += C[q + cstar] - old
        if C[q + cstar] - self.u[j, a] - self.v[j, cstar] != 0:
            self._unmatch(j, a, cstar)
            self._stage(j, a, cstar)
        else:
            self.n_tight += 1

    def _move_unit(self, j, a, s, new_s, lab, out, da, na):
        """One vertex leaves class a for class s (new if new_s). Class a keeps other members, unless s already
        exists or inplace=False (then a becomes empty and the caller releases it)."""
        Bj = self.B[j]
        nc = Bj + 1
        o = self.coff[j]
        C = self.C
        v = self.v
        F = self.F
        qa = np.uint64(self.ccap * o + a * nc)
        qs = np.uint64(self.ccap * o + s * nc)
        cand = self.cand
        ncand = 0
        if new_s and self.saturated and self._saturated(j, da, na, lab, out):
            for c in range(nc):
                C[qs + np.uint64(c)] = C[qa + np.uint64(c)]
                if F[qa + np.uint64(c)] > 0:
                    cand[ncand] = c
                    ncand += 1
            self.roff[j, s] = self.roff[j, a] + 1
            self.u[j, s] = self.u[j, a] + 1
            # every flow column of a is admissible for a, hence for s
            c = cand[0]
            self._unmatch(j, a, c)
            self._add_flow(j, s, c, 1)
            self.value[j] += C[qs + np.uint64(c)] + self.roff[j, s]
            self.n_tight += 1
            self.n_hub_move += 1
            return
        if new_s and self.delta_rows:
            if out:
                PD = self.PDO
                P = self.PO
            else:
                PD = self.PDI
                P = self.PI
            ra = self.roff[j, a]
            best = _INF
            for c in range(Bj):
                delta = 0
                if da >= PD[j, c]:
                    delta += 1
                if na < P[j, lab, c]:
                    delta -= 1
                x = C[qa + np.uint64(c)] + ra + delta
                C[qs + np.uint64(c)] = x
                y = x - v[j, c]
                if y < best:
                    best = y
                if F[qa + np.uint64(c)] > 0:
                    cand[ncand] = c
                    ncand += 1
            x = C[qa + np.uint64(Bj)] + ra + 1
            C[qs + np.uint64(Bj)] = x
            y = x - v[j, Bj]
            if y < best:
                best = y
            if F[qa + np.uint64(Bj)] > 0:
                cand[ncand] = Bj
                ncand += 1
            self.roff[j, s] = 0
            self.u[j, s] = best
        else:
            if new_s:  # without delta rows: the row of the new class is computed from its branch
                self._row_from_scratch(j, s)
            for c in range(nc):
                if F[qa + np.uint64(c)] > 0:
                    cand[ncand] = c
                    ncand += 1
        # release one unit of a, preferably on a column admissible for s
        rs = self.roff[j, s]
        us = self.u[j, s]
        cstar = cand[0]
        for k in range(ncand):
            c = cand[k]
            if C[qs + np.uint64(c)] + rs - us - v[j, c] == 0:
                cstar = c
                break
        self._unmatch(j, a, cstar)
        self._place(j, s, cstar)

    # ------------------------------------------------------------------------------------------- events --
    def _add_vertex(self, x, s):
        if self.nv == self.vclass.size:
            nvc = np.empty(2 * self.nv, dtype=np.int64)
            nvc[: self.nv] = self.vclass
            self.vclass = nvc
        i = self.nv
        self.vmap[x] = i
        self.vclass[i] = s
        self.nv += 1
        return i

    def _insert(self, x, t, lab, out_side, in_side):
        """New vertex x of type t whose branch already holds the current edge (Toroslu-Ucoluk step)."""
        self.n_insert += 1
        for l in range(self.L):
            self.tmp_in[l] = 0
            self.tmp_out[l] = 0
        h = self.Zt[t]
        if out_side:
            self.tmp_out[lab] += 1
            h += self.Zo[lab]
        if in_side:
            self.tmp_in[lab] += 1
            h += self.Zi[lab]
        s = self._find(h, t)
        if s < 0:
            s = self._new_slot()
            self._register(s, h, t)
            for j in range(self.m):
                self._row_from_scratch(j, s)
            self.n_newclass += 1
        for j in range(self.m):
            # one more unit of supply at s and of demand at the epsilon column
            self._place(j, s, self.B[j])
        self.c_mult[s] += 1
        self._add_vertex(x, s)

    def _move(self, i, lab, out):
        """Vertex i gains one edge of label lab (outgoing if out)."""
        self.n_move += 1
        a = self.vclass[i]
        t = self.c_type[a]
        for l in range(self.L):
            self.tmp_in[l] = self.c_in[a, l]
            self.tmp_out[l] = self.c_out[a, l]
        if out:
            self.tmp_out[lab] += 1
            h = self.c_hash[a] + self.Zo[lab]
            da = self.c_dout[a]
            na = self.c_out[a, lab]
        else:
            self.tmp_in[lab] += 1
            h = self.c_hash[a] + self.Zi[lab]
            da = self.c_din[a]
            na = self.c_in[a, lab]
        s = self._find(h, t)
        if s < 0 and self.c_mult[a] == 1 and self.inplace:
            # the vertex is alone in its class: change the row of the class in place
            self.n_relabel += 1
            del self.cmap[self.c_key[a]]
            self._set_key(a, h)
            if out:
                self.c_out[a, lab] += 1
                self.c_dout[a] += 1
            else:
                self.c_in[a, lab] += 1
                self.c_din[a] += 1
            for j in range(self.m):
                if self.saturated and self._saturated(j, da, na, lab, out):
                    self.roff[j, a] += 1
                    self.u[j, a] += 1
                    self.value[j] += 1
                    self.n_hub += 1
                elif self.delta_rows:
                    self._relabel_row(j, a, lab, out, da, na)
                else:
                    self._relabel_scratch(j, a)
            return
        new_s = s < 0
        if new_s:
            s = self._new_slot()
            self._register(s, h, t)
            self.n_newclass += 1
        for j in range(self.m):
            self._move_unit(j, a, s, new_s, lab, out, da, na)
        self.c_mult[a] -= 1
        self.c_mult[s] += 1
        self.vclass[i] = s
        if self.c_mult[a] == 0:
            self._release_slot(a)

    def add_edge(self, x, tx, y, ty, lab):
        self.ne += 1
        ix = -1
        if x in self.vmap:
            ix = self.vmap[x]
        if x == y:
            if ix < 0:
                self._insert(x, tx, lab, True, True)
            else:
                self._move(ix, lab, True)
                self._move(ix, lab, False)
            return
        if ix < 0:
            self._insert(x, tx, lab, True, False)
        else:
            self._move(ix, lab, True)
        iy = -1
        if y in self.vmap:
            iy = self.vmap[y]
        if iy < 0:
            self._insert(y, ty, lab, False, True)
        else:
            self._move(iy, lab, False)

    def add_edges(self, src, src_type, dst, dst_type, e_type, record_at, out_values, out_sizes):
        """Processes a list of edges; after edge k - 1 for every k in record_at (sorted), stores the values."""
        r = 0
        nrec = record_at.size
        while r < nrec and record_at[r] <= 0:
            for j in range(self.m):
                out_values[r, j] = self.value[j]
            out_sizes[r, 0] = self.nv
            out_sizes[r, 1] = self.ne
            r += 1
        for k in range(src.size):
            self.add_edge(src[k], src_type[k], dst[k], dst_type[k], e_type[k])
            while r < nrec and record_at[r] == k + 1:
                for j in range(self.m):
                    out_values[r, j] = self.value[j]
                out_sizes[r, 0] = self.nv
                out_sizes[r, 1] = self.ne
                r += 1
        return r

    # ------------------------------------------------------------------------------------------ queries --
    def histogram(self):
        """Live classes: (slots, multiplicities)."""
        slots = np.empty(self.nactive, dtype=np.int64)
        mult = np.empty(self.nactive, dtype=np.int64)
        for k in range(self.nactive):
            slots[k] = self.active[k]
            mult[k] = self.c_mult[self.active[k]]
        return slots, mult

    def check(self, j):
        """Max violation of dual feasibility, complementary slackness, flow balance and value (all 0)."""
        viol_feas = 0
        viol_cs = 0
        viol_bal = 0
        nc = self.B[j] + 1
        o = self.coff[j]
        q = self.ccap * o
        colsum = np.zeros(nc, dtype=np.int64)
        total = 0
        for k in range(self.nactive):
            r = self.active[k]
            rs = 0
            for c in range(nc):
                rc = self.C[q + r * nc + c] + self.roff[j, r] - self.u[j, r] - self.v[j, c]
                if -rc > viol_feas:
                    viol_feas = -rc
                f = self.F[q + r * nc + c]
                if f != self.FT[self.ccap * (o + c) + r]:
                    viol_bal = max(viol_bal, 1 + abs(f - self.FT[self.ccap * (o + c) + r]))
                if f < 0:
                    viol_bal = max(viol_bal, -f)
                if f > 0 and rc != 0:
                    viol_cs = max(viol_cs, abs(rc))
                rs += f
                colsum[c] += f
                total += f * (self.C[q + r * nc + c] + self.roff[j, r])
            viol_bal = max(viol_bal, abs(rs - self.c_mult[r]))
        # free slots carry no flow (a released class has given back all its units)
        for r in range(self.ccap):
            if self.apos[r] < 0:
                for c in range(nc):
                    f = self.F[q + r * nc + c]
                    ft = self.FT[self.ccap * (o + c) + r]
                    if f != 0 or ft != 0:
                        viol_bal = max(viol_bal, 1 + abs(f) + abs(ft))
        rs = 0
        for c in range(nc):
            rc = self.PE[j, c] - self.uE[j] - self.v[j, c]
            if -rc > viol_feas:
                viol_feas = -rc
            f = self.FE[j, c]
            if f > 0 and rc != 0:
                viol_cs = max(viol_cs, abs(rc))
            rs += f
            colsum[c] += f
            total += f * self.PE[j, c]
        viol_bal = max(viol_bal, abs(rs - self.p_nV[j]))
        for c in range(self.B[j]):
            viol_bal = max(viol_bal, abs(colsum[c] - self.PM[j, c]))
        viol_bal = max(viol_bal, abs(colsum[self.B[j]] - self.nv))
        viol_val = abs(total - self.value[j])
        return viol_feas, viol_cs, viol_bal, viol_val


class StreamGED:
    """Exact d_B(G, P_j) (or d_B+(G, P_j) with onesided) for a growing multigraph G and m prototypes, updated edge
    by edge.

    >>> eng = StreamGED(bank)
    >>> eng.add_edge(src, src_type, dst, dst_type, edge_type)
    >>> eng.values()        # d_B(G, P_j) for j = 1..m (in edit operations)
    >>> eng.normalized()    # d_B / (|V_G| + |E_G| + |V_P| + |E_P|) in [0, 1]
    """

    def __init__(self, bank: PrototypeBank, seed: int = 0, class_capacity: int = 16, onesided: bool = False,
                 delta_rows: bool = True, saturated: bool = True, inplace: bool = True, early_stop: bool = True):
        """class_capacity: initial number of class slots (>= 1); it doubles whenever every slot is live, so it only
        sets the starting size (the engine was preallocated with 1024 slots before; every capacity gives the same
        values, flows and duals).
        onesided: maintain the one-sided containment distance d_B+ instead of d_B (see :mod:`isgad.branches`).
        delta_rows, saturated, inplace, early_stop: ablation switches of the rules of the module docstring; False
        uses the generic step instead (cost rows recomputed from the branch, no O(1) saturated rule, a singleton
        class that changes is a new class plus a released one, textbook Hungarian stage). Every combination gives
        the same optimal values."""
        if int(class_capacity) < 1:
            raise ValueError("class_capacity must be at least 1")
        rng = np.random.default_rng([seed, 7])
        Z = rng.integers(0, np.iinfo(np.int64).max, size=(3, bank.L), dtype=np.int64).astype(np.uint64)
        Z = Z * np.uint64(2) + np.uint64(1)
        self.bank = bank
        self.onesided = bool(onesided)
        self._e = _Engine(bank.L, bank.offsets, bank.vtype, bank.cin, bank.cout, bank.mult, bank.nV, bank.nE,
                          Z[0].copy(), Z[1].copy(), Z[2].copy(), int(class_capacity), bool(onesided), bool(delta_rows),
                          bool(saturated), bool(inplace), bool(early_stop))

    def _check_types(self, *arrays) -> None:
        L = self.bank.L
        for a in arrays:
            a = np.asarray(a)
            if a.size and (a.min() < 0 or a.max() >= L):
                raise ValueError(f"vertex and edge types must be in 0..{L - 1} (the vocabulary of the prototypes)")

    def add_edge(self, src: int, src_type: int, dst: int, dst_type: int, e_type: int) -> None:
        self._check_types([src_type, dst_type, e_type])
        self._e.add_edge(int(src), int(src_type), int(dst), int(dst_type), int(e_type))

    def add_edges(self, src, src_type, dst, dst_type, e_type, record_at: Optional[np.ndarray] = None):
        """Adds edges; returns (values[n_rec, m] in half units, sizes[n_rec, 2] = (|V|, |E|)) after the
        record_at[r]-th edge of the call (default: after the last one). record_at must be non-decreasing and in
        [0, number of edges]."""
        n = len(src)
        self._check_types(src_type, dst_type, e_type)
        record_at = np.asarray([n] if record_at is None else record_at, dtype=np.int64)
        if record_at.size and (np.any(np.diff(record_at) < 0) or record_at[0] < 0 or record_at[-1] > n):
            raise ValueError("record_at must be non-decreasing and within [0, number of edges]")
        vals = np.zeros((record_at.size, self.bank.m), dtype=np.int64)
        sizes = np.zeros((record_at.size, 2), dtype=np.int64)
        r = self._e.add_edges(np.asarray(src, dtype=np.int64), np.asarray(src_type, dtype=np.int64),
                              np.asarray(dst, dtype=np.int64), np.asarray(dst_type, dtype=np.int64),
                              np.asarray(e_type, dtype=np.int64), record_at, vals, sizes)
        assert r == record_at.size
        return vals, sizes

    @property
    def num_vertices(self) -> int:
        return int(self._e.nv)

    @property
    def num_edges(self) -> int:
        return int(self._e.ne)

    def values_half(self) -> np.ndarray:
        return self._e.value.copy()

    def values(self) -> np.ndarray:
        return self._e.value / 2.0

    def normalized(self) -> np.ndarray:
        size = self.num_vertices + self.num_edges + self.bank.nV + self.bank.nE
        return self._e.value / (2.0 * size)

    def classes(self) -> BranchClasses:
        e = self._e
        slots, mult = e.histogram()
        return BranchClasses(e.c_type[slots].copy(), e.c_in[slots].copy(), e.c_out[slots].copy(), mult)

    def check(self) -> np.ndarray:
        """(m, 4) violations: dual feasibility, complementary slackness, flow balance, value (all must be 0)."""
        return np.array([self._e.check(j) for j in range(self.bank.m)])

    def blocks(self, j: int):
        """Views (C_j, F_j, FT_j) of the cost, flow and transposed-flow arrays of prototype j, of shapes (slots,
        B_j + 1), (slots, B_j + 1) and (B_j + 1, slots); rows of free slots are meaningless in C_j and 0 in F_j."""
        e = self._e
        cap, o, nc = int(e.ccap), int(e.coff[j]), int(e.B[j]) + 1
        blk = slice(cap * o, cap * (o + nc))
        return e.C[blk].reshape(cap, nc), e.F[blk].reshape(cap, nc), e.FT[blk].reshape(nc, cap)

    def memory(self) -> dict:
        """Bytes of the arrays of the engine ("arrays_bytes"; the typed dicts of vertex and class ids are not
        included), of which the cost and flow arrays C, F, F^T ("cost_flow_bytes"), and their shape: class slots
        ("class_capacity"), live classes, columns (sum_j (B_j + 1)) and padded width W."""
        e = self._e
        tot = 0
        for name, typ in _spec:
            if hasattr(typ, "ndim"):
                tot += int(getattr(e, name).nbytes)
        big = int(e.C.nbytes + e.F.nbytes + e.FT.nbytes)
        return {"arrays_bytes": tot, "cost_flow_bytes": big, "class_capacity": int(e.ccap),
                "live_classes": int(e.nactive), "columns": int(e.Wt), "W": int(e.W)}

    def stats(self) -> dict:
        """Counters. "saturated": O(1) saturated in-place row changes; "saturated_moves": saturated rows of a new
        class reached by a move (a vertex leaving a class that keeps other members, or any changing class when
        inplace=False; also counted in "admissible")."""
        e = self._e
        return {"insertions": e.n_insert, "moves": e.n_move, "new_classes": e.n_newclass,
                "in_place_relabels": e.n_relabel, "saturated": e.n_hub, "admissible": e.n_tight, "stages": e.n_stage,
                "pops": e.n_pops, "reached_rows": e.n_reach, "live_classes": e.nactive,
                "saturated_moves": e.n_hub_move}
