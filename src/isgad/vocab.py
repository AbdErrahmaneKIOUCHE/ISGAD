"""Vocabulary baselines: what a graph state contains that never occurs in the benign training graphs.

The *vocabulary* is built from the complete benign training graphs (a prefix of a graph only contains what the
complete graph contains, so the complete graphs cover every training state).

* :class:`TripleFeatures` works on the edge triples (source type, edge type, destination type).
  ``mode="whitelist"``: per state ``[log1p(#edges whose triple is not in the vocabulary),
  log1p(#distinct such triples)]``; both are monotone along the stream. ``mode="hist"``: the histogram of the
  triples of the edges, normalised by the number of edges, over one "unseen" bucket (column 0) followed by the
  triples of the vocabulary (sorted).
* :class:`NoveltyFeatures` works on the branches. With the one-sided (containment) branch cost of ISGAD, in half
  units, ``c+(b, b') = 2 [t != t'] + sum_l (I(l) - I'(l))+ + sum_l (O(l) - O'(l))+`` (only what b has in excess of
  b' is paid), the novelty of a vertex is ``nov(b) = min(2 + |I| + |O|, min_{b' in vocabulary} c+(b, b'))`` (the
  first term is the cost of deleting it). Per state: ``[log1p(#vertices with nov > 0), log1p(sum of nov in edit
  units)]``; a vertex is novel iff its branch has a positive cost to every branch of its type in the vocabulary.
  Both are monotone: a branch only grows, and c+ is non-decreasing in b. As c+ is non-increasing in b', only the
  maximal branches of every vertex type are kept. Along the stream, one more edge raises nov by 0 or 1 half unit;
  every vertex keeps a *witness* (a vocabulary branch, or the deletion, of cost nov), the vocabulary is scanned only
  when the witness does not absorb the new edge, and the results of these scans are memoised by branch hash (64-bit
  additive hash, as in :func:`isgad.features.prefix_stats`).

Out-of-fold training states: inside the training set every triple and every branch occurs in the vocabulary, so the
states of the training graphs would all score 0 and the stage thresholds would be meaningless. ``transform_oof``
therefore computes the states of a training graph with the vocabulary of the training graphs of the *other* folds
(the folds of :func:`isgad.detectors.fold_assignment`, i.e. those of the out-of-fold thresholds); the test graphs
use the vocabulary of all training graphs (:meth:`transform`). The experiment (:func:`isgad.experiment.run`)
does this for every representation with ``oof = True``. The cross-fitting has one level: the reference states
against which a training graph is scored out of fold were computed with vocabularies that contain its own fold (a
nested scheme would recompute them without it). Their vocabularies hold (folds - 1) / folds of the training graphs,
those of the test graphs all of them, so the training states can be slightly more novel than benign test states
(thresholds somewhat higher than the full vocabulary would give). No test graph enters a vocabulary.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from numba import njit, types
from numba.typed import Dict as NDict

from .branches import class_histogram
from .data import EdgeStream
from .features import StateFeatures, _zkeys

__all__ = ["VocabFeatures", "TripleFeatures", "NoveltyFeatures", "triple_codes", "maximal_branches",
           "branch_novelty"]

_U64 = types.uint64
_I64 = types.int64


class VocabFeatures(StateFeatures):
    """A representation that depends on a vocabulary of the training graphs (training states out of fold).

    Subclasses give the vocabulary of one complete graph (``_graph_vocab``), the union of several (``_merge``) and
    the states of graphs against a vocabulary (``_transform``)."""

    oof = True

    def __init__(self):
        self.train: List[int] = []
        self._parts: Dict[int, object] = {}
        self._full = None

    def _graph_vocab(self, es: EdgeStream, gid: int):
        raise NotImplementedError

    def _merge(self, parts: Sequence):
        raise NotImplementedError

    def _transform(self, es: EdgeStream, record: Mapping[int, np.ndarray], vocab) -> Dict[int, np.ndarray]:
        raise NotImplementedError

    def fit(self, es, train, groups, seed=0):
        self.train = [int(g) for g in train]
        self._parts = {g: self._graph_vocab(es, g) for g in self.train}
        self._full = self._merge([self._parts[g] for g in self.train])
        return self

    def vocabulary(self, exclude: Sequence[int] = ()):
        """Vocabulary of the training graphs not in `exclude`."""
        ex = set(int(g) for g in exclude)
        if not ex:
            return self._full
        return self._merge([self._parts[g] for g in self.train if g not in ex])

    def transform(self, es, record):
        return self._transform(es, record, self._full)

    def transform_oof(self, es, record, folds):
        """States of training graphs, each with the vocabulary of the training graphs of the other folds."""
        folds = {int(g): int(f) for g, f in folds.items()}
        missing = [int(g) for g in record if int(g) not in folds]
        if missing:
            raise ValueError(f"graphs without a fold (not training graphs?): {missing[:5]}")
        out: Dict[int, np.ndarray] = {}
        for f in sorted(set(folds[int(g)] for g in record)):
            fold_graphs = [g for g in self.train if folds.get(g) == f]
            vocab = self.vocabulary(exclude=fold_graphs)
            out.update(self._transform(es, {g: r for g, r in record.items() if folds[int(g)] == f}, vocab))
        return out


# ------------------------------------------------------------------------------------------------ triples ---
def triple_codes(src_type, e_type, dst_type, L: int) -> np.ndarray:
    """Code (src type * L + edge type) * L + dst type of every edge."""
    return (np.asarray(src_type, dtype=np.int64) * L + np.asarray(e_type, dtype=np.int64)) * L + \
        np.asarray(dst_type, dtype=np.int64)


def _member(codes: np.ndarray, vocab: np.ndarray) -> np.ndarray:
    """codes in the sorted array vocab."""
    if vocab.size == 0:
        return np.zeros(codes.size, dtype=bool)
    pos = np.minimum(np.searchsorted(vocab, codes), vocab.size - 1)
    return vocab[pos] == codes


def _at(cum: np.ndarray, record: np.ndarray) -> np.ndarray:
    """cum[i] = value after i edges (cum[0] = 0) at the record points."""
    return cum[np.asarray(record, dtype=np.int64)]


class TripleFeatures(VocabFeatures):
    """Unseen (source type, edge type, destination type) triples: whitelist counts or triple histogram."""

    def __init__(self, mode: str = "whitelist"):
        super().__init__()
        if mode not in ("whitelist", "hist"):
            raise ValueError(mode)
        self.mode = mode
        self.name = "whitelist" if mode == "whitelist" else "triplehist"

    def _graph_vocab(self, es, gid):
        _, st, _, dt, et = es.edges(gid)
        return np.unique(triple_codes(st, et, dt, es.L))

    def _merge(self, parts):
        parts = [p for p in parts if p.size]
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)

    def _transform(self, es, record, vocab):
        cols = self._full  # histogram columns: the triples of the complete vocabulary
        out = {}
        for g, r in record.items():
            r = np.asarray(r, dtype=np.int64)
            n = int(r.max()) if r.size else 0
            _, st, _, dt, et = es.edges(g, n)
            code = triple_codes(st, et, dt, es.L)
            seen = _member(code, vocab)
            if self.mode == "whitelist":
                unseen = np.flatnonzero(~seen)
                cnt = np.zeros(code.size + 1, dtype=np.int64)
                cnt[unseen + 1] = 1
                _, first = np.unique(code[unseen], return_index=True)
                new = np.zeros(code.size + 1, dtype=np.int64)
                new[unseen[first] + 1] = 1
                out[g] = np.log1p(np.stack([_at(np.cumsum(cnt), r), _at(np.cumsum(new), r)], axis=1)
                                  .astype(np.float64))
            else:
                col = np.zeros(code.size, dtype=np.int64)
                col[seen] = 1 + np.searchsorted(cols, code[seen])
                H = np.zeros((r.size, cols.size + 1), dtype=np.float64)
                acc = np.zeros(cols.size + 1, dtype=np.int64)
                prev = 0
                for i, k in enumerate(r):
                    if k > prev:
                        acc += np.bincount(col[prev:k], minlength=cols.size + 1)
                        prev = int(k)
                    H[i] = acc / max(int(k), 1)
                out[g] = H
        return out

    def describe(self):
        d = {"name": self.name, "mode": self.mode, "oof": True}
        if self._full is not None:
            d["vocabulary_size"] = int(self._full.size)
        return d


# ------------------------------------------------------------------------------------------------ novelty ---
@njit(cache=True)
def _maximal(K: np.ndarray) -> np.ndarray:
    """Rows of K (sorted by type, then by decreasing degree, without duplicates; column 0 = type) that no other
    row of the same type dominates componentwise. Returns a boolean mask."""
    n = K.shape[0]
    D = K.shape[1]
    keep = np.zeros(n, dtype=np.bool_)
    kept = np.empty(n, dtype=np.int64)
    nk = 0
    start = 0  # first kept row of the current type
    for i in range(n):
        if i > 0 and K[i, 0] != K[i - 1, 0]:
            start = nk
        dominated = False
        for jj in range(start, nk):
            j = kept[jj]
            ok = True
            for c in range(1, D):
                if K[j, c] < K[i, c]:
                    ok = False
                    break
            if ok:
                dominated = True
                break
        if not dominated:
            keep[i] = True
            kept[nk] = i
            nk += 1
    return keep


def maximal_branches(vtype: np.ndarray, cin: np.ndarray, cout: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Maximal branches per vertex type. Returns (types (K,), label counts (K, 2L) = [in | out]), sorted by type."""
    K = np.concatenate([np.asarray(vtype, dtype=np.int64)[:, None], np.asarray(cin, dtype=np.int64),
                        np.asarray(cout, dtype=np.int64)], axis=1)
    if K.shape[0] == 0:
        return np.zeros(0, np.int64), np.zeros((0, cin.shape[1] + cout.shape[1]), np.int32)
    K = np.unique(K, axis=0)
    deg = K[:, 1:].sum(axis=1)
    K = K[np.lexsort((-deg, K[:, 0]))]
    K = K[_maximal(K)]
    return K[:, 0].copy(), K[:, 1:].astype(np.int32)


@njit(cache=True)
def _cost_le(b, t, V, vt, e, bound):
    """c+(b, V[e]) <= bound (half units)?"""
    s = 0 if vt[e] == t else 2
    if s > bound:
        return False
    for c in range(b.size):
        d = b[c] - V[e, c]
        if d > 0:
            s += d
            if s > bound:
                return False
    return True


@njit(cache=True)
def _search(b, t, V, vt, voff, bound):
    """A vocabulary branch e with c+(b, e) <= bound, same type first (-1 if none, the deletion costs 2 + deg)."""
    for e in range(voff[t], voff[t + 1]):
        if _cost_le(b, t, V, vt, e, bound):
            return e
    if bound >= 2:
        for e in range(V.shape[0]):
            if vt[e] != t and _cost_le(b, t, V, vt, e, bound):
                return e
    return -1


@njit(cache=True)
def _novelty_pass(si, st, di, dt, et, nv, record, L, V, vt, voff, Zt, Zi, Zo, memo):
    """One pass over the edges of a graph (vertices 0..nv-1). At every record point: number of vertices with
    nov > 0 and sum of nov (half units). memo: branch hash -> nov * 2^32 + (witness + 1), shared across calls."""
    B = np.zeros((nv, 2 * L), dtype=np.int32)
    vtyp = np.zeros(nv, dtype=np.int64)
    nov = np.zeros(nv, dtype=np.int64)
    wit = np.full(nv, -1, dtype=np.int64)
    h = np.zeros(nv, dtype=np.uint64)
    alive = np.zeros(nv, dtype=np.bool_)
    R = record.size
    out = np.zeros((R, 2), dtype=np.int64)
    n_novel = 0
    total = 0
    r = 0
    E = si.size
    shift = np.int64(1) << np.int64(32)
    for k in range(E + 1):
        while r < R and record[r] == k:
            out[r, 0] = n_novel
            out[r, 1] = total
            r += 1
        if k == E:
            break
        lab = et[k]
        for side in range(2):
            if side == 0:
                i = si[k]
                t = st[k]
                col = L + lab  # out
                z = Zo[lab]
            else:
                i = di[k]
                t = dt[k]
                col = lab  # in
                z = Zi[lab]
            if not alive[i]:
                # the empty branch of type t (the type of the first appearance): cost 0 to any branch of type t,
                # else 2 (deletion)
                alive[i] = True
                vtyp[i] = t
                h[i] = Zt[t]
                if voff[t + 1] > voff[t]:
                    nov[i] = 0
                    wit[i] = voff[t]
                else:
                    nov[i] = 2
                    wit[i] = -1
                total += nov[i]
                if nov[i] > 0:
                    n_novel += 1
            x = B[i, col]
            B[i, col] = x + 1
            h[i] += z
            old = nov[i]
            key = h[i]
            if wit[i] >= 0 and V[wit[i], col] > x:
                new = old  # the witness absorbs the new edge (O(1), not memoised)
                w = wit[i]
            elif key in memo:
                v = memo[key]
                new = v // shift
                w = v % shift - 1
            else:
                # is there a branch of cost old (= the minimum before the edge) for the new branch?
                w = _search(B[i], vtyp[i], V, vt, voff, old)
                if w >= 0:
                    new = old
                else:
                    new = old + 1
                    w = wit[i]
                memo[key] = new * shift + (w + 1)
            nov[i] = new
            wit[i] = w
            total += new - old
            if old == 0 and new > 0:
                n_novel += 1
    return out


def branch_novelty(vt_voc: np.ndarray, V: np.ndarray, vtype: np.ndarray, cin: np.ndarray, cout: np.ndarray,
                   L: int) -> np.ndarray:
    """nov(b) in half units of branches given explicitly (reference implementation, no pruning)."""
    b = np.concatenate([np.asarray(cin, np.int64), np.asarray(cout, np.int64)], axis=1)
    out = 2 + b.sum(axis=1)
    if V.shape[0]:
        c = 2 * (np.asarray(vtype)[:, None] != vt_voc[None, :]) + \
            np.maximum(b[:, None, :] - V[None, :, :].astype(np.int64), 0).sum(axis=2)
        out = np.minimum(out, c.min(axis=1))
    return out


class _Vocabulary:
    """Maximal branches of a set of graphs, grouped by type, and the memo of their novelty."""

    def __init__(self, vtype: np.ndarray, V: np.ndarray, L: int):
        self.vtype = vtype.astype(np.int64)
        self.V = np.ascontiguousarray(V, dtype=np.int32)
        self.offsets = np.searchsorted(self.vtype, np.arange(L + 1)).astype(np.int64)
        self.memo = NDict.empty(key_type=_U64, value_type=_I64)

    @property
    def size(self) -> int:
        return int(self.vtype.size)


class NoveltyFeatures(VocabFeatures):
    """Branch novelty against the maximal branches of the training graphs (count of novel vertices, total)."""

    name = "novelty"

    def _graph_vocab(self, es, gid):
        H = class_histogram(*es.edges(gid), es.L)
        return maximal_branches(H.vtype, H.cin, H.cout)

    def _merge(self, parts):
        parts = [p for p in parts if p[0].size]
        if not parts:
            return None
        vt = np.concatenate([p[0] for p in parts])
        V = np.vstack([p[1] for p in parts])
        L = V.shape[1] // 2
        t, K = maximal_branches(vt, V[:, :L], V[:, L:])
        return t, K

    def _transform(self, es, record, vocab):
        L = es.L
        if vocab is None:
            voc = _Vocabulary(np.zeros(0, np.int64), np.zeros((0, 2 * L), np.int32), L)
        else:
            voc = _Vocabulary(vocab[0], vocab[1], L)
        Zt, Zi, Zo = _zkeys(L)
        out = {}
        for g, r in record.items():
            r = np.asarray(r, dtype=np.int64)
            n = int(r.max()) if r.size else 0
            s, st, d, dt, et = es.edges(g, n)
            ids, inv = np.unique(np.concatenate([np.asarray(s, np.int64), np.asarray(d, np.int64)]),
                                 return_inverse=True)
            inv = inv.ravel().astype(np.int64)
            res = _novelty_pass(inv[:s.size], np.asarray(st, np.int64), inv[s.size:], np.asarray(dt, np.int64),
                                np.asarray(et, np.int64), ids.size, r, L, voc.V, voc.vtype, voc.offsets,
                                Zt, Zi, Zo, voc.memo)
            out[g] = np.log1p(np.stack([res[:, 0], res[:, 1] / 2.0], axis=1).astype(np.float64))
        return out

    def describe(self):
        d = {"name": self.name, "oof": True}
        if self._full is not None:
            d["vocabulary_size"] = int(self._full[0].size)
        return d
