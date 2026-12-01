"""Decision gate E0 for the UNICORN SC-1 / SC-2 and ProvMirage host datasets.

Before running ISGAD on a new dataset, checks whether it can show anything a structural distance adds, and whether
ISGAD is affordable on it:

* **baselines** (UNICORN protocol: 5 folds of the benign graphs, train on 100 benign graphs, test on the 25 others
  and the 25 attack graphs; ProvMirage also with folds of consecutive benign graphs, since its graphs are slices of
  a few traces). On complete graphs and on equal prefixes (SC: 1k, 10k, 100k, 300k edges; ProvMirage: 250, 500, 1k,
  2k, 5k edges): sizes of benign and attack graphs; AUC of the edge count, of a kNN on (|V|, |E|), of a kNN on the
  trivial features of :class:`isgad.features.TrivialFeatures` (and of the stage-wise LOF of the repository on the
  same features), of the triple whitelist (number of edges whose (source type, edge type, destination type) triple
  never occurs in the complete training graphs), of a kNN on the triple histogram, and of the number of vertices
  whose branch never occurs in the training graphs at the same stage; share of test graphs with unseen triples /
  branches (attack and benign).
* **engine** (SC): :class:`isgad.engine.StreamGED` on a few test graphs against m = 5 and 10 benign training graphs:
  live branch classes along the stream, memory of the engine arrays, edges per second, exactness check; time of a
  from-scratch d_B (prototype selection); extrapolation of a full ISGAD run.
* **report**: results/gate0/GATE0.md (tables; the section "Conclusions" of an existing file is kept).

    python scripts/gate0.py baselines --datasets sc1 sc2 provmirage --workers 4
    python scripts/gate0.py engine --datasets sc1 --graphs 3 --m 5 10 --workers 6   # one process per dataset
    python scripts/gate0.py report
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from isgad.data import EdgeStream, load_edges  # noqa: E402
from isgad.datasets import provmirage, unicorn  # noqa: E402
from isgad.features import _zkeys, prefix_stats  # noqa: E402

OUT = ROOT / "results" / "gate0"
CACHE = ROOT / "data" / "cache"
K = 5  # neighbours of the kNN baselines

DATASETS = {
    "sc1": {"edges": ROOT / "data" / "unicorn_sc1.tsv", "prefixes": [1000, 10000, 100000, 300000],
            "protocols": {"random5": lambda: unicorn.folds(5, 0)}, "title": "UNICORN SC-1 (wget)"},
    "sc2": {"edges": ROOT / "data" / "unicorn_sc2.tsv", "prefixes": [1000, 10000, 100000, 300000],
            "protocols": {"random5": lambda: unicorn.folds(5, 0)}, "title": "UNICORN SC-2 (Shellshock)"},
    "provmirage": {"edges": ROOT / "data" / "provmirage_host.tsv", "prefixes": [250, 500, 1000, 2000, 5000],
                   "protocols": {"random5": lambda: provmirage.folds(5, 0),
                                 "blocked5": lambda: provmirage.folds(5, 0, blocked=True)},
                   "title": "ProvMirage host"},
}
N_BENIGN, N_ATTACK = 125, 25


def _r(x, d=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), d)


def _load(name: str) -> EdgeStream:
    return load_edges(DATASETS[name]["edges"], cache_dir=CACHE, verbose=True)


# ------------------------------------------------------------------------------------ per-graph statistics ---
_G: dict = {}


def _branch_hashes(s, st, d, dt, et, Z):
    """Distinct branch classes (additive 64-bit hashes) and their multiplicities."""
    Zt, Zi, Zo = Z
    ids, inv = np.unique(np.concatenate([s, d]), return_inverse=True)
    E = s.size
    h = np.zeros(ids.size, dtype=np.uint64)
    h[inv[:E]] = Zt[st]
    h[inv[E:]] = Zt[dt]
    np.add.at(h, inv[:E], Zo[et])
    np.add.at(h, inv[E:], Zi[et])
    return np.unique(h, return_counts=True)


def _graph_stats(gid: int) -> tuple:
    """Statistics of a graph after every prefix of the grid (shorter than the graph) and when complete."""
    es: EdgeStream = _G["es"]
    prefixes = _G["prefixes"]
    n = es.num_edges(gid)
    pts = sorted(set([q for q in prefixes if q < n] + [n]))
    base, ec, vc, _ = prefix_stats(es, gid, np.array(pts, dtype=np.int64))
    s, st, d, dt, et = (np.asarray(a).astype(np.int64) for a in es.edges(gid))
    L = es.L
    code = (st * L + et) * L + dt
    Z = _zkeys(L)
    out = {}
    for i, q in enumerate(pts):
        tc, tn = np.unique(code[:q], return_counts=True)
        bh, bn = _branch_hashes(s[:q], st[:q], d[:q], dt[:q], et[:q], Z)
        out[q] = {"V": int(base[i, 0]), "E": int(base[i, 1]), "classes": int(base[i, 2]),
                  "distinct_triples": int(base[i, 3]), "ec": ec[i].astype(np.float64), "vc": vc[i].astype(np.float64),
                  "tri": (tc, tn), "br": (bh, bn)}
    return gid, n, out


def graph_stats(es: EdgeStream, prefixes: Sequence[int], workers: int) -> Dict[int, tuple]:
    _G["es"], _G["prefixes"] = es, list(prefixes)
    gids = [int(g) for g in es.gids]
    res = {}
    if workers <= 1:
        for g in gids:
            gid, n, o = _graph_stats(g)
            res[gid] = (n, o)
        return res
    with mp.get_context("fork").Pool(workers) as pool:
        for gid, n, o in pool.imap_unordered(_graph_stats, gids, chunksize=1):
            res[gid] = (n, o)
    return res


# ---------------------------------------------------------------------------------------------- detectors ---
def knn_score(Xtr: np.ndarray, Xte: np.ndarray, k: int = K, standardize: bool = True) -> np.ndarray:
    """Mean distance to the k nearest training states (features z-scored with the training mean / std)."""
    from sklearn.neighbors import NearestNeighbors

    Xtr = np.asarray(Xtr, dtype=np.float64)
    Xte = np.asarray(Xte, dtype=np.float64)
    if standardize:
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0)
        sd[sd == 0] = 1.0
        Xtr = (Xtr - mu) / sd
        Xte = (Xte - mu) / sd
    nn = NearestNeighbors(n_neighbors=min(k, len(Xtr))).fit(Xtr)
    return nn.kneighbors(Xte)[0].mean(axis=1)


def lof_score(Xtr: np.ndarray, Xte: np.ndarray, groups: Sequence[int], k: int = K):
    """Stage model of the repository (log LOF, k = 5, raw features, 99 % out-of-fold threshold)."""
    from isgad.detectors import StageModel

    m = StageModel("lof", k=k, alpha=0.01, folds=5, seed=0).fit(Xtr, np.asarray(groups))
    s = m.score(Xte)
    return s, m.alarm(s)


def auc(y, s) -> Optional[float]:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, np.asarray(s, dtype=np.float64)))


def trivial_vec(st: dict) -> np.ndarray:
    """isgad.features.TrivialFeatures of a state."""
    E = max(st["E"], 1)
    V = max(st["V"], 1)
    return np.concatenate([[np.log1p(st["V"]), np.log1p(st["E"]), st["distinct_triples"] / E], st["ec"] / E,
                           st["vc"] / V])


def _hist(tri, vocab: np.ndarray, q: int) -> np.ndarray:
    """Triple counts over the vocabulary (+ one bin for unseen triples), divided by the number of edges."""
    codes, counts = tri
    pos = np.searchsorted(vocab, codes)
    pos = np.minimum(pos, vocab.size - 1) if vocab.size else pos
    seen = (vocab[pos] == codes) if vocab.size else np.zeros(codes.size, bool)
    h = np.zeros(vocab.size + 1)
    np.add.at(h, pos[seen], counts[seen])
    h[-1] = counts[~seen].sum()
    return h / max(q, 1)


def _unseen(items, vocab: np.ndarray) -> int:
    """Total multiplicity of the items (values, counts) absent from the sorted vocabulary."""
    v, c = items
    if not vocab.size:
        return int(c.sum())
    pos = np.minimum(np.searchsorted(vocab, v), vocab.size - 1)
    return int(c[vocab[pos] != v].sum())


def evaluate_fold(stats: Dict[int, tuple], test_benign: Sequence[int], points: List[str]) -> dict:
    """AUC of every baseline at every point ('full' or a prefix) for one fold."""
    tb = set(test_benign)
    train = [g for g in range(N_BENIGN) if g not in tb]
    attack = list(range(N_BENIGN, N_BENIGN + N_ATTACK))

    def state(g, p):
        n, o = stats[g]
        return o[n] if p == "full" else o[min(int(p), n)]

    # whitelist vocabulary: triples of the complete training graphs
    wl = np.unique(np.concatenate([state(g, "full")["tri"][0] for g in train]))
    res = {}
    for p in points:
        test = [g for g in list(test_benign) + attack if p == "full" or stats[g][0] >= int(p)]
        y = np.array([g >= N_BENIGN for g in test], dtype=int)
        S_tr = [state(g, p) for g in train]
        S_te = [state(g, p) for g in test]
        r = {"n_test": len(test), "n_attack": int(y.sum())}
        E_te = np.array([s["E"] for s in S_te], dtype=np.float64)
        logE_tr = np.log([s["E"] for s in S_tr])
        r["edges"] = auc(y, E_te) if p == "full" else None
        r["edges_two_sided"] = auc(y, np.abs(np.log(E_te) - np.median(logE_tr))) if p == "full" else None
        r["vertices"] = auc(y, [s["V"] for s in S_te])
        size = lambda S: np.array([[np.log1p(s["V"]), np.log1p(s["E"])] for s in S])  # noqa: E731
        r["size_knn"] = auc(y, knn_score(size(S_tr), size(S_te)))
        Xtr = np.vstack([trivial_vec(s) for s in S_tr])
        Xte = np.vstack([trivial_vec(s) for s in S_te])
        r["trivial_knn"] = auc(y, knn_score(Xtr, Xte))
        r["trivial_knn_raw"] = auc(y, knn_score(Xtr, Xte, standardize=False))
        sc, al = lof_score(Xtr, Xte, train)
        r["trivial_lof"] = auc(y, sc)
        r["trivial_lof_tpr"] = float(al[y == 1].mean())
        r["trivial_lof_fpr"] = float(al[y == 0].mean())
        # triple whitelist (vocabulary of the complete training graphs)
        u = np.array([_unseen(s["tri"], wl) for s in S_te], dtype=np.float64)
        r["whitelist"] = auc(y, u)
        r["whitelist_frac"] = auc(y, u / np.maximum(E_te, 1))
        r["unseen_triple_attack"] = float((u[y == 1] > 0).mean())
        r["unseen_triple_benign"] = float((u[y == 0] > 0).mean())
        # triple histogram (vocabulary of the training states at this point)
        tv = np.unique(np.concatenate([s["tri"][0] for s in S_tr]))
        Htr = np.vstack([_hist(s["tri"], tv, s["E"]) for s in S_tr])
        Hte = np.vstack([_hist(s["tri"], tv, s["E"]) for s in S_te])
        r["triplehist_knn"] = auc(y, knn_score(Htr, Hte, standardize=False))
        # branch novelty (vocabulary of the training states at this point)
        bv = np.unique(np.concatenate([s["br"][0] for s in S_tr]))
        ub = np.array([_unseen(s["br"], bv) for s in S_te], dtype=np.float64)
        r["branch_novelty"] = auc(y, ub)
        r["branch_novelty_frac"] = auc(y, ub / np.maximum([s["V"] for s in S_te], 1))
        r["unseen_branch_attack"] = float((ub[y == 1] > 0).mean())
        r["unseen_branch_benign"] = float((ub[y == 0] > 0).mean())
        r["unseen_branch_vertices_attack_median"] = float(np.median(ub[y == 1]))
        r["unseen_branch_vertices_benign_median"] = float(np.median(ub[y == 0]))
        res[p] = r
    return res


def _describe(v) -> dict:
    v = np.asarray(v, dtype=np.float64)
    return {"mean": _r(v.mean(), 1), "median": _r(np.median(v), 1), "min": _r(v.min(), 1), "max": _r(v.max(), 1)}


def size_table(stats: Dict[int, tuple], points: List[str]) -> dict:
    out = {}
    for p in points:
        row = {}
        for cls, gids in (("benign", range(N_BENIGN)), ("attack", range(N_BENIGN, N_BENIGN + N_ATTACK))):
            S = [stats[g][1][stats[g][0] if p == "full" else int(p)] for g in gids
                 if p == "full" or stats[g][0] >= int(p)]
            row[cls] = {"n": len(S), **{k: _describe([s[k] for s in S]) for k in ("E", "V", "classes",
                                                                                 "distinct_triples")}}
        out[p] = row
    return out


def global_vocab(stats: Dict[int, tuple]) -> dict:
    """Triples, vertex types and branches of the complete graphs that occur in attack graphs and in no benign graph."""
    full = {g: stats[g][1][stats[g][0]] for g in stats}
    out = {}
    for key in ("tri", "br"):
        ben = np.unique(np.concatenate([full[g][key][0] for g in range(N_BENIGN)]))
        att = [full[g][key][0] for g in range(N_BENIGN, N_BENIGN + N_ATTACK)]
        only = np.setdiff1d(np.unique(np.concatenate(att)), ben)
        out[key] = {"benign_distinct": int(ben.size), "attack_only_distinct": int(only.size),
                    "attack_graphs_with_attack_only": int(sum(np.intersect1d(a, only).size > 0 for a in att))}
        # in how many benign graphs does an item occur
        cnt = np.unique(np.concatenate([full[g][key][0] for g in range(N_BENIGN)]), return_counts=True)[1]
        out[key]["benign_items_in_1_graph"] = int((cnt == 1).sum())
        out[key]["benign_items_in_all_graphs"] = int((cnt == N_BENIGN).sum())
    vt = [np.flatnonzero(full[g]["vc"] > 0) for g in stats]
    ben_vt = np.unique(np.concatenate(vt[:N_BENIGN]))
    out["vertex_types"] = {"benign_distinct": int(ben_vt.size),
                           "per_graph_median": float(np.median([v.size for v in vt])),
                           "attack_only_distinct": int(np.setdiff1d(np.unique(np.concatenate(vt[N_BENIGN:])),
                                                                    ben_vt).size)}
    return out


def _agg(folds: List[dict], points: List[str]) -> dict:
    out = {}
    for p in points:
        out[p] = {}
        for k in folds[0][p]:
            v = [f[p][k] for f in folds if f[p][k] is not None]
            out[p][k] = None if not v else {"mean": _r(np.mean(v)), "std": _r(np.std(v)), "folds": [_r(x) for x in v]}
    return out


def run_baselines(name: str, workers: int) -> dict:
    cfg = DATASETS[name]
    t0 = time.perf_counter()
    es = _load(name)
    assert list(es.gids) == list(range(N_BENIGN + N_ATTACK)), "unexpected gids"
    stats = graph_stats(es, cfg["prefixes"], workers)
    print(f"[{name}] per-graph statistics in {time.perf_counter() - t0:.0f} s", flush=True)
    points = [str(q) for q in cfg["prefixes"]] + ["full"]
    res = {"dataset": name, "title": cfg["title"], "edges_file": str(cfg["edges"].relative_to(ROOT)),
           "labels": es.L, "total_edges": int(es.src.size), "points": points, "k": K,
           "sizes": size_table(stats, points), "global_vocabulary": global_vocab(stats), "protocols": {}}
    for proto, make in cfg["protocols"].items():
        folds = make()
        per = []
        for i, tb in enumerate(folds):
            per.append(evaluate_fold(stats, tb, points))
            print(f"[{name}] {proto} fold {i}: " + " ".join(
                f"{p}: tri {per[-1][p]['trivial_knn']:.3f} wl {per[-1][p]['whitelist']:.3f}"
                for p in points if per[-1][p]['trivial_knn'] is not None), flush=True)
        res["protocols"][proto] = {"benign_test_folds": folds, "auc": _agg(per, points)}
    res["seconds"] = time.perf_counter() - t0
    return res


# ------------------------------------------------------------------------------------------------- engine ---
_ARRAYS = ("PT", "PDI", "PDO", "PI", "PO", "PM", "PE", "max_in", "max_out", "vclass", "c_type", "c_in", "c_out",
           "c_din", "c_dout", "c_hash", "c_key", "c_mult", "free", "active", "apos", "C", "roff", "F", "FT", "u",
           "FE", "v", "dist", "done", "pred", "rdist", "rvia", "reached", "cand")
_GROWN = ("c_type", "c_in", "c_out", "c_din", "c_dout", "c_hash", "c_key", "c_mult", "free", "active", "apos", "C",
          "roff", "F", "FT", "u", "rdist", "rvia", "reached")  # arrays reallocated (doubled) when the slots run out
CHECKPOINTS = (1000, 10000, 100000, 300000)  # + the complete graph
MODELS = {"dB": False, "dB+": True}  # cost model -> StreamGED(onesided=...)


def engine_bytes(eng) -> Dict[str, int]:
    e = eng._e
    b = {}
    for a in _ARRAYS:
        try:
            b[a] = int(getattr(e, a).nbytes)
        except AttributeError:
            pass
    return b


def peak_engine_bytes(mem: Dict[str, int]) -> int:
    """Engine bytes while the class slots are doubled: the grown arrays exist twice (old and new) for a moment."""
    return int(sum(mem.values()) + sum(v for k, v in mem.items() if k in _GROWN) // 2)


def _rss_kib() -> Dict[str, int]:
    """Current and peak resident set size of this process (KiB, /proc/self/status)."""
    out = {}
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    out[line.split(":")[0]] = int(line.split()[1])
    except OSError:
        pass
    return out


def fast_classes(es: EdgeStream, gid: int, n: Optional[int] = None):
    """Branch classes of a graph (or of its first n edges), equal to isgad.branches.class_histogram (same rows, same
    order) without its dense (|V|, L) arrays, which take minutes and about 10 GB on a complete SC graph (265 k
    vertices, L = 931): vertices are grouped by their number k of distinct (direction, label) entries, then by
    np.unique on (type, k entries, k counts)."""
    from isgad.branches import BranchClasses

    s, st, d, dt, et = (np.asarray(a).astype(np.int64) for a in es.edges(gid, n))
    L = es.L
    E = s.size
    ids, inv = np.unique(np.concatenate([s, d]), return_inverse=True)
    V = ids.size
    vt = np.empty(V, dtype=np.int64)
    vt[inv[:E]] = st
    vt[inv[E:]] = dt
    # sparse entries: code = label (incoming) or L + label (outgoing); sorted by vertex then code
    uk, cnt = np.unique(np.concatenate([inv[E:] * (2 * L) + et, inv[:E] * (2 * L) + L + et]), return_counts=True)
    v, code = uk // (2 * L), uk % (2 * L)
    k = np.bincount(v, minlength=V)
    start = np.concatenate([[0], np.cumsum(k)[:-1]])
    rows = []
    for kk in np.unique(k):
        idx = np.flatnonzero(k == kk)
        pos = start[idx][:, None] + np.arange(kk)[None, :]
        u, c = np.unique(np.concatenate([vt[idx][:, None], code[pos], cnt[pos]], axis=1), axis=0, return_counts=True)
        for r, mult in zip(u, c):
            rows.append((r[0], r[1:1 + kk], r[1 + kk:], mult))
    B = len(rows)
    key = np.zeros((B, 1 + 2 * L), dtype=np.int64)
    mult = np.zeros(B, dtype=np.int64)
    for i, (t, codes, counts, mu) in enumerate(rows):
        key[i, 0] = t
        key[i, 1 + codes] = counts  # cin = columns 1..L, cout = columns L+1..2L, as in class_histogram
        mult[i] = mu
    _, order = np.unique(key, axis=0, return_index=True)  # lexicographic order of class_histogram
    key, mult = key[order], mult[order]
    return BranchClasses(key[:, 0].copy(), key[:, 1:L + 1].astype(np.int32), key[:, L + 1:].astype(np.int32), mult)


def _cost_rows(G, H, onesided: bool) -> np.ndarray:
    """Substitution block of branches.cost_matrix(G, H, onesided), in chunks and on the labels that occur in G or H
    only (the dense (A, B, L) temporary of branches.cost_matrix does not fit for SC graphs)."""
    cols = np.flatnonzero(G.cin.any(axis=0) | G.cout.any(axis=0) | H.cin.any(axis=0) | H.cout.any(axis=0))
    gi, go = G.cin[:, cols].astype(np.int32), G.cout[:, cols].astype(np.int32)
    hi, ho = H.cin[:, cols].astype(np.int32), H.cout[:, cols].astype(np.int32)
    sy_in, sy_out = hi.sum(axis=1, dtype=np.int64), ho.sum(axis=1, dtype=np.int64)
    A = G.size
    out = []
    for a in range(0, A, 64):
        b = min(A, a + 64)
        ci = np.minimum(gi[a:b, None, :], hi[None, :, :]).sum(axis=2, dtype=np.int64)
        co = np.minimum(go[a:b, None, :], ho[None, :, :]).sum(axis=2, dtype=np.int64)
        sx_in, sx_out = gi[a:b].sum(axis=1, dtype=np.int64), go[a:b].sum(axis=1, dtype=np.int64)
        if onesided:
            gam = sx_in[:, None] - ci + sx_out[:, None] - co
        else:
            gam = (np.maximum(sx_in[:, None], sy_in[None, :]) - ci + np.maximum(sx_out[:, None], sy_out[None, :])
                   - co)
        out.append(2 * (G.vtype[a:b, None] != H.vtype[None, :]) + gam)
    return np.vstack(out) if out else np.zeros((0, H.size), dtype=np.int64)


def d_branch_chunked(G, H, onesided: bool = False) -> tuple:
    """d_B (d_B+ if onesided) in half units from scratch, like isgad.branches.d_branch (network simplex of POT on the
    class transportation problem), with the cost matrix of _cost_rows. Returns (value, seconds of the cost matrix,
    seconds of the network simplex)."""
    import ot

    t = time.perf_counter()
    A, B = G.size, H.size
    M = np.zeros((A + 1, B + 1), dtype=np.int64)
    M[:A, :B] = _cost_rows(G, H, onesided)
    M[:A, B] = 2 + G.cin.sum(axis=1) + G.cout.sum(axis=1)
    if not onesided:
        M[A, :B] = 2 + H.cin.sum(axis=1) + H.cout.sum(axis=1)
    t_cost = time.perf_counter() - t
    a = np.concatenate([G.mult, [H.num_vertices]]).astype(np.float64)
    b = np.concatenate([H.mult, [G.num_vertices]]).astype(np.float64)
    t = time.perf_counter()
    F = ot.emd(a, b, M.astype(np.float64), numItermax=100_000_000)
    t_emd = time.perf_counter() - t
    return int(round(float((F * M).sum()))), t_cost, t_emd


def _engine_task(task) -> dict:
    """Streams one graph through StreamGED against one prototype bank; measures at the checkpoints."""
    from isgad.engine import StreamGED, make_bank

    gid, protos, model, verify = task["gid"], task["protos"], task["model"], task["verify"]
    onesided = MODELS[model]
    es: EdgeStream = _G["es"]
    bank = make_bank([_G["classes"][p] for p in protos], es.L)
    n = es.num_edges(gid)
    edges = es.edges(gid)
    # warm-up compile on a throw-away engine
    w = StreamGED(bank, onesided=onesided)
    w.add_edges(*(a[:100] for a in edges))
    del w
    rss0 = _rss_kib()
    eng = StreamGED(bank, onesided=onesided)
    marks = sorted(set([q for q in CHECKPOINTS if q < n] + list(range(task["trace_every"], n, task["trace_every"]))
                       + [n]))
    points, trace = [], []
    t_total, a = 0.0, 0
    for b in marks:
        t = time.perf_counter()
        eng.add_edges(*(x[a:b] for x in edges))
        dt = time.perf_counter() - t
        t_total += dt
        st = {k: int(v) for k, v in eng.stats().items()}
        mem = engine_bytes(eng)
        row = {"edges": b, "vertices": eng.num_vertices, "live_classes": st["live_classes"],
               "class_capacity": int(eng._e.ccap), "engine_bytes": int(sum(mem.values())),
               "seconds": t_total, "edges_per_s": round(b / max(t_total, 1e-9), 1),
               "segment_from": a, "segment_seconds": dt,
               "segment_edges_per_s": round((b - a) / max(dt, 1e-9), 1)}
        trace.append({"edges": b, "vertices": row["vertices"], "live_classes": row["live_classes"],
                      "seconds": round(t_total, 3), "segment_edges_per_s": row["segment_edges_per_s"]})
        a = b
        if b in CHECKPOINTS or b == n:
            row.update(stats=st, values_half=[int(x) for x in eng.values_half()], rss_kib=_rss_kib())
            points.append(row)
    # the segments of the table are between checkpoints (the trace splits them further)
    prev = (0, 0.0)
    for p in points:
        p["segment_from"] = prev[0]
        p["segment_seconds"] = p["seconds"] - prev[1]
        p["segment_edges_per_s"] = round((p["edges"] - prev[0]) / max(p["seconds"] - prev[1], 1e-9), 1)
        prev = (p["edges"], p["seconds"])
    mem = engine_bytes(eng)
    out = {"gid": int(gid), "attack": gid >= N_BENIGN, "model": model, "m": len(protos),
           "prototypes": [int(p) for p in protos],
           "prototype_classes": [int(bank.offsets[j + 1] - bank.offsets[j]) for j in range(bank.m)],
           "prototype_edges": [int(x) for x in bank.nE], "L": int(es.L), "edges": n, "seconds": t_total,
           "us_per_edge": 1e6 * t_total / max(n, 1), "edges_per_s": n / max(t_total, 1e-9),
           "us_per_edge_prototype": 1e6 * t_total / max(n, 1) / bank.m,
           "class_capacity": int(eng._e.ccap), "W": int(eng._e.W), "engine_bytes": int(sum(mem.values())),
           "engine_bytes_peak": peak_engine_bytes(mem),
           "engine_bytes_by_array": {k: v for k, v in sorted(mem.items(), key=lambda kv: -kv[1])[:6]},
           "rss_kib_before": rss0, "rss_kib_after": _rss_kib(), "stats": {k: int(v) for k, v in eng.stats().items()},
           "points": points, "trace": trace, "values_half": [int(v) for v in eng.values_half()]}
    t = time.perf_counter()
    viol = eng.check()
    out["check_max_violation"] = int(np.abs(viol).max())
    out["check_seconds"] = time.perf_counter() - t
    if verify:
        t = time.perf_counter()
        G = fast_classes(es, gid)
        t_cls = time.perf_counter() - t
        H = _G["classes"][protos[0]]
        v, tc, te = d_branch_chunked(G, H, onesided)
        out["from_scratch"] = {"prototype": int(protos[0]), "value_half": v, "engine_value_half": int(
            eng.values_half()[0]), "equal": v == int(eng.values_half()[0]), "classes": [G.size, H.size],
            "classes_s": t_cls, "cost_matrix_s": tc, "network_simplex_s": te,
            "dense_temporary_bytes_of_branches_cost_matrix": int(G.size) * int(H.size) * int(es.L) * 4}
    return out


def pick_prototypes(es: EdgeStream, train: Sequence[int], m: int) -> List[int]:
    """m training graphs at evenly spaced quantiles of the edge count (stand-in for the class-wise spanning selection,
    which needs all pairwise d_B of the training graphs)."""
    tr = sorted(train, key=lambda g: (es.num_edges(g), g))
    idx = np.unique(np.round(np.linspace(0, len(tr) - 1, m + 2)[1:-1]).astype(int))
    return [int(tr[i]) for i in idx]


def _check_fast_classes(es: EdgeStream, gids: Sequence[int], n: int) -> None:
    """fast_classes equals isgad.branches.class_histogram (on prefixes small enough for the dense version)."""
    from isgad.embed import graph_classes

    for g in gids:
        A, B = fast_classes(es, g, n), graph_classes(es, g, n)
        for x, y in ((A.vtype, B.vtype), (A.cin, B.cin), (A.cout, B.cout), (A.mult, B.mult)):
            assert x.shape == y.shape and np.array_equal(x, y), f"fast_classes differs on gid {g}"


def run_engine(name: str, n_graphs: int, ms: Sequence[int], workers: int, models: Sequence[str],
               trace_every: int, time_dense: bool = True) -> dict:
    es = _load(name)
    _G["es"] = es
    folds = DATASETS[name]["protocols"]["random5"]()
    test_benign = folds[0]
    train = [g for g in range(N_BENIGN) if g not in set(test_benign)]
    # test graphs of fold 0: the median benign graph, the median attack graph, the largest benign graph
    tb = sorted(test_benign, key=lambda g: (es.num_edges(g), g))
    ta = sorted(range(N_BENIGN, N_BENIGN + N_ATTACK), key=lambda g: (es.num_edges(g), g))
    picks = [tb[len(tb) // 2], ta[len(ta) // 2], tb[-1]][:n_graphs]
    _check_fast_classes(es, [picks[0], picks[-1]], 30000)
    protos = {m: pick_prototypes(es, train, m) for m in ms}
    # branch classes of the prototypes, timed
    _G["classes"], class_s = {}, {}
    for p in sorted(set(p for ps in protos.values() for p in ps)):
        t = time.perf_counter()
        _G["classes"][p] = fast_classes(es, p)
        class_s[p] = time.perf_counter() - t
        print(f"[{name} engine] classes of prototype {p}: {_G['classes'][p].size} in {class_s[p]:.1f} s", flush=True)
    ch = None
    if time_dense:  # the dense class histogram of the repository on one complete graph (time, memory, equality)
        from isgad.embed import graph_classes

        p0 = protos[min(ms)][0]
        h0 = _rss_kib().get("VmHWM", 0)
        t = time.perf_counter()
        Hd = graph_classes(es, p0)
        ch = {"gid": p0, "L": es.L, "seconds": time.perf_counter() - t,
              "rss_increase_gib": (_rss_kib().get("VmHWM", 0) - h0) / 2 ** 20,
              "equal_fast_classes": all(np.array_equal(x, y) for x, y in (
                  (Hd.vtype, _G["classes"][p0].vtype), (Hd.cin, _G["classes"][p0].cin),
                  (Hd.cout, _G["classes"][p0].cout), (Hd.mult, _G["classes"][p0].mult)))}
        del Hd
        print(f"[{name} engine] graph_classes of {p0}: {ch['seconds']:.1f} s, +{ch['rss_increase_gib']:.1f} GiB, "
              f"equal to fast_classes: {ch['equal_fast_classes']}", flush=True)
        assert ch["equal_fast_classes"]
    tasks = [{"gid": g, "protos": protos[m], "model": model, "verify": i == 0, "trace_every": trace_every}
             for m in ms for model in models for i, g in enumerate(picks)]
    tasks.sort(key=lambda t: (-len(t["protos"]), -es.num_edges(t["gid"])))  # longest first
    runs = []
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(min(workers, len(tasks))) as pool:
        for r in pool.imap_unordered(_engine_task, tasks):
            runs.append(r)
            print(f"[{name} engine] gid {r['gid']} {r['model']} m={r['m']}: {r['edges']:,} edges, "
                  f"{r['us_per_edge']:.1f} us/edge ({r['edges_per_s']:.0f} edges/s), "
                  f"{r['engine_bytes'] / 2**30:.2f} GiB, live classes {r['points'][-1]['live_classes']}, check "
                  f"{r['check_max_violation']}"
                  + (f", from scratch equal {r['from_scratch']['equal']}" if "from_scratch" in r else "")
                  + f" ({time.perf_counter() - t0:.0f} s)", flush=True)
    runs.sort(key=lambda r: (r["m"], list(MODELS).index(r["model"]), picks.index(r["gid"])))
    lengths = np.array([es.num_edges(g) for g in es.gids], dtype=np.int64)
    return {"test_graphs": picks, "train_fold": 0, "workers": workers, "trace_every": trace_every,
            "checkpoints": list(CHECKPOINTS),
            "prototypes": {str(m): [{"gid": p, "edges": es.num_edges(p), "classes": int(_G["classes"][p].size),
                                     "vertices": int(_G["classes"][p].num_vertices)} for p in ps]
                           for m, ps in protos.items()},
            "prototype_classes_s": {str(k): _r(v, 2) for k, v in class_s.items()}, "class_histogram": ch,
            "runs": runs,
            "extrapolation": extrapolate(runs, lengths, class_s)}


def extrapolate(runs: List[dict], lengths: np.ndarray, class_s: Dict[int, float], ram_gib: float = 78.0,
                reserve_gib: float = 8.0, folds: int = 5) -> dict:
    """Cost of a full run of the UNICORN protocol: every graph streamed once per fold against the m prototypes of the
    fold (the prototypes are training graphs, so they change with the fold), once per cost model; plus the
    from-scratch pairwise d_B of the class-wise spanning selection (all pairs of the 125 benign graphs, computed once
    and shared by the folds) and the branch classes of the graphs."""
    out = {}
    total = int(lengths.sum())
    rss_base = max(r["rss_kib_before"].get("VmRSS", 0) for r in runs) / 2 ** 20  # process without engine (GiB)
    for model in [k for k in MODELS if any(r["model"] == k for r in runs)]:
        for m in sorted(set(r["m"] for r in runs if r["model"] == model)):
            rs = [r for r in runs if r["m"] == m and r["model"] == model]
            us = 1e6 * sum(r["seconds"] for r in rs) / sum(r["edges"] for r in rs)  # edge-weighted
            us_max = max(r["us_per_edge"] for r in rs)
            gib = max(r["engine_bytes"] for r in rs) / 2 ** 30
            peak = max(r["engine_bytes_peak"] for r in rs) / 2 ** 30
            cpu_h = folds * total * us * 1e-6 / 3600
            row = {"model": model, "m": m, "graphs_measured": len(rs), "us_per_edge": _r(us, 1),
                   "us_per_edge_slowest_graph": _r(us_max, 1), "edges_per_fold": total, "folds": folds,
                   "cpu_hours_one_pass": _r(total * us * 1e-6 / 3600, 1), "cpu_hours": _r(cpu_h, 1),
                   "cpu_hours_slowest": _r(folds * total * us_max * 1e-6 / 3600, 1),
                   "engine_gib_per_worker": _r(gib, 2), "engine_gib_peak_per_worker": _r(peak, 2),
                   "rss_without_engine_gib": _r(rss_base, 2)}
            for w in (4, 8, 12):
                row[f"wall_hours_{w}_workers"] = _r(cpu_h / w, 1)
                row[f"engine_gib_{w}_workers"] = _r(w * peak, 1)
            row["max_workers_in_ram"] = int(max(0, (ram_gib - reserve_gib) // max(peak, 1e-9)))
            out[f"{model} m={m}"] = row
    v = [r["from_scratch"] for r in runs if "from_scratch" in r and r["model"] == "dB"]
    pairs = N_BENIGN * (N_BENIGN - 1) // 2
    if v:
        t_pair = float(np.mean([x["cost_matrix_s"] + x["network_simplex_s"] for x in v]))
        out["selection"] = {"from_scratch_pair_s": _r(t_pair, 2), "pairs": pairs,
                            "cpu_hours": _r(pairs * t_pair / 3600, 1),
                            "classes_s_per_graph": _r(float(np.mean(list(class_s.values()))), 2)}
    return out


# ------------------------------------------------------------------------------------------------- report ---
METHODS = [("edges", "edge count"), ("edges_two_sided", "edge count (two-sided)"), ("vertices", "\\|V\\| (signed)"),
           ("size_knn", "kNN (\\|V\\|, \\|E\\|)"), ("trivial_knn", "kNN trivial"),
           ("trivial_knn_raw", "kNN trivial (raw features)"), ("trivial_lof", "stage LOF trivial (raw features)"),
           ("whitelist", "triple whitelist"), ("triplehist_knn", "kNN triple histogram"),
           ("branch_novelty", "unseen branches")]


def _fmt(cell) -> str:
    if cell is None:
        return "-"
    return f"{cell['mean']:.3f} ± {cell['std']:.3f}"


def _pt(p: str) -> str:
    return "complete" if p == "full" else (f"{int(p) // 1000}k" if int(p) % 1000 == 0 else p)


def _cnt(x: float) -> str:
    return f"{x / 1e6:.1f} M" if x >= 1e6 else (f"{x / 1e3:.0f} k" if x >= 1e4 else f"{x:,.0f}")


def engine_report(E: dict, title: str) -> List[str]:
    runs = E["runs"]
    picks = E["test_graphs"]
    kind = {g: ("attack" if g >= N_BENIGN else "benign") for g in picks}
    cps = E.get("checkpoints", list(CHECKPOINTS))
    pts = [_pt(str(q)) for q in cps] + ["complete"]

    def at(r):  # points of a run by column (checkpoints, then the complete graph)
        by = {p["edges"]: p for p in r["points"]}
        return [by.get(q) if q < r["edges"] else None for q in cps] + [r["points"][-1]]

    L = [f"**Engine** ({title}). `StreamGED` (default rules) on {len(picks)} test graphs of fold 0 (median benign, "
         "median attack, largest benign graph) against m complete benign training graphs at evenly spaced quantiles "
         f"of the edge count (stand-in for SPS-C); one process per run, {E['workers']} runs at a time per dataset. "
         "Edges/s: "
         "wall time of `add_edges` (compilation excluded).", ""]
    for m, ps in E["prototypes"].items():
        cl = [p["classes"] for p in ps]
        L.append(f"* m = {m}: prototypes {', '.join(str(p['gid']) for p in ps)}; {min(cl):,}-{max(cl):,} branch "
                 f"classes (mean {np.mean(cl):,.0f}), {min(p['edges'] for p in ps):,}-{max(p['edges'] for p in ps):,} "
                 "edges.")
    ch = E.get("class_histogram")
    cs = list(E["prototype_classes_s"].values())
    L.append(f"* Branch classes of a complete graph: {np.mean(cs):.1f} s with the sparse grouping of "
             "`gate0.fast_classes`"
             + (f"; {ch['seconds']:.0f} s and {ch['rss_increase_gib']:.1f} GiB of extra memory with "
                f"`isgad.embed.graph_classes` (dense (|V|, L) arrays, L = {ch['L']}, gid {ch['gid']})" if ch else "")
             + ".")
    L += ["", "Live branch classes of the test graphs (and vertices) at every checkpoint (the same for every m and "
          "cost model):", "", "| graph | " + " | ".join(pts) + " |", "|---|" + "---|" * len(pts)]
    for g in picks:
        r = next(r for r in runs if r["gid"] == g)
        cells = ["-" if p is None else f"{p['live_classes']:,} ({p['vertices']:,})" for p in at(r)]
        L.append(f"| {g} ({kind[g]}, {r['edges']:,} edges) | " + " | ".join(cells) + " |")
    L += ["", "Engine arrays (GiB; class slots doubled when full, peak = during the doubling) at every checkpoint:", "",
          "| m | " + " | ".join(pts) + " | peak |", "|---|" + "---|" * (len(pts) + 1)]
    for m in sorted(set(r["m"] for r in runs)):
        rs = [r for r in runs if r["m"] == m]
        cells = []
        for i in range(len(pts)):
            b = [at(r)[i]["engine_bytes"] for r in rs if at(r)[i] is not None]
            cells.append(f"{max(b) / 2**30:.2f}" if b else "-")
        L.append(f"| {m} | " + " | ".join(cells) + f" | {max(r['engine_bytes_peak'] for r in rs) / 2**30:.2f} |")
    seg = [f"{_pt(str(a)) if a else 0}-{_pt(str(b))}" for a, b in zip([0] + cps[:-1], cps)]
    seg.append(f"{_pt(str(cps[-1]))}-end")
    L += ["", "Edges per second, per segment and overall (µs per edge and prototype in the last column but one):", "",
          "| graph | model | m | " + " | ".join(seg) + " | overall | µs/edge/proto | check |",
          "|---|---|---|" + "---|" * (len(seg) + 3)]
    for r in runs:
        cells = ["-" if p is None else f"{p['segment_edges_per_s']:,.0f}" for p in at(r)]
        L.append(f"| {r['gid']} ({kind[r['gid']]}) | {r['model']} | {r['m']} | " + " | ".join(cells)
                 + f" | {r['edges_per_s']:,.0f} | {r['us_per_edge_prototype']:.1f} | {r['check_max_violation']} |")
    L += ["", "Engine counters on the complete graphs (per edge; stages, pops and reached rows per edge and "
          "prototype):", "", "| graph | model | m | insertions | new classes | in-place relabels | saturated | stages "
          "| pops | reached rows |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        st, n, m = r["stats"], r["edges"], r["m"]
        L.append(f"| {r['gid']} ({kind[r['gid']]}) | {r['model']} | {m} | {st['insertions'] / n:.3f} | "
                 f"{st['new_classes'] / n:.3f} | {st['in_place_relabels'] / n:.3f} | {st['saturated'] / n / m:.3f} | "
                 f"{st['stages'] / n / m:.3f} | {st['pops'] / n / m:.2f} | {st['reached_rows'] / n / m:.2f} |")
    L.append("")
    for r in runs:
        if "from_scratch" in r:
            f = r["from_scratch"]
            L.append(f"* From scratch ({r['model']}, gid {r['gid']}, m = {r['m']}, prototype {f['prototype']}, "
                     f"{f['classes'][0]:,} x {f['classes'][1]:,} classes): {f['value_half'] / 2:,.1f} (engine "
                     f"{f['engine_value_half'] / 2:,.1f}, equal: {f['equal']}); cost matrix "
                     f"{f['cost_matrix_s']:.1f} s, "
                     f"network simplex {f['network_simplex_s']:.1f} s (`branches.cost_matrix` would allocate a "
                     f"{f['dense_temporary_bytes_of_branches_cost_matrix'] / 2**30:.1f} GiB temporary).")
    X = E["extrapolation"]
    L += ["", "Extrapolation of a full run of the UNICORN protocol: all 150 graphs (" + next(
          f"{x['edges_per_fold']:,}" for x in X.values() if "edges_per_fold" in x) + " edges) streamed once per fold "
          "against the prototypes of the fold (5 folds), for one cost model; µs/edge = total time / total edges of the "
          "measured graphs (slowest graph in parentheses).", "",
          "| model | m | µs/edge | CPU h (one pass) | CPU h (5 folds) | wall h, 4 / 8 / 12 workers | peak engine GiB "
          "per worker | workers in 70 GiB |", "|---|---|---|---|---|---|---|---|"]
    for key, x in X.items():
        if key == "selection":
            continue
        L.append(f"| {x['model']} | {x['m']} | {x['us_per_edge']:,.0f} ({x['us_per_edge_slowest_graph']:,.0f}) | "
                 f"{x['cpu_hours_one_pass']:,.0f} | {x['cpu_hours']:,.0f} | {x['wall_hours_4_workers']:,.0f} / "
                 f"{x['wall_hours_8_workers']:,.0f} / {x['wall_hours_12_workers']:,.0f} | "
                 f"{x['engine_gib_peak_per_worker']:.2f} | {x['max_workers_in_ram']} |")
    if "selection" in X:
        x = X["selection"]
        L += ["", f"SPS-C selection (pairwise d_B of complete benign graphs from scratch, all {x['pairs']:,} pairs of "
              f"the 125 benign graphs once, shared by the folds): {x['from_scratch_pair_s']:.1f} s per pair, "
              f"{x['cpu_hours']:,.1f} CPU h; branch classes {x['classes_s_per_graph']:.1f} s per graph."]
    L.append("")
    return L


def report(names: Sequence[str]) -> str:
    lines = ["# Gate E0: UNICORN SC-1 / SC-2 and ProvMirage host", "",
             "Generated by `scripts/gate0.py` (data: see `data/README.md`). AUCs are mean ± std over the 5 folds of "
             "the "
             "UNICORN protocol (train on 100 benign graphs, test on 25 benign + 25 attack graphs; folds: "
             "`isgad.datasets.unicorn.folds(5, 0)`). kNN: mean distance to the 5 nearest training states, z-scored "
             "features (triple histogram: raw frequencies). Prefix columns: every graph truncated to the same number "
             "of edges, training graphs too. Whitelist: number of edges whose (source type, edge type, destination "
             "type) triple never occurs in the complete training graphs. Unseen branches: number of vertices whose "
             "branch (type, in-label multiset, out-label multiset) occurs in no training graph at the same stage.", ""]
    for name in names:
        p = OUT / f"{name}.json"
        if not p.exists():
            continue
        R = json.loads(p.read_text())
        if "baselines" in R:
            B = R["baselines"]
            pts = B["points"]
            lines += [f"## {B['title']}", "",
                      f"{B['total_edges']:,} edges, {B['labels']} type labels (vertex and edge types).", "",
                      "**Sizes** (mean / median; complete graphs and prefixes)", "",
                      "| point | benign \\|E\\| | attack \\|E\\| | benign \\|V\\| | attack \\|V\\| | benign classes | "
                      "attack classes |", "|---|---|---|---|---|---|---|"]
            for q in pts:
                s = B["sizes"][q]
                f = lambda c, k: f"{s[c][k]['mean']:,.0f} / {s[c][k]['median']:,.0f}"  # noqa: E731
                lines.append(f"| {_pt(q)} | {f('benign', 'E')} | {f('attack', 'E')} | {f('benign', 'V')} | "
                             f"{f('attack', 'V')} | {f('benign', 'classes')} | {f('attack', 'classes')} |")
            g = B["global_vocabulary"]
            lines += ["", f"Vocabulary of the complete graphs: {g['vertex_types']['benign_distinct']} vertex types in "
                      f"benign graphs (median {g['vertex_types']['per_graph_median']:.0f} per graph), "
                      f"{g['vertex_types']['attack_only_distinct']} only in attack graphs; "
                      f"{g['tri']['benign_distinct']:,} benign triples, {g['tri']['attack_only_distinct']:,} triples "
                      "only "
                      f"in attack graphs (in {g['tri']['attack_graphs_with_attack_only']} of 25 attack graphs); "
                      f"{g['br']['benign_distinct']:,} benign branches ({g['br']['benign_items_in_1_graph']:,} of them "
                      f"in a single benign graph), {g['br']['attack_only_distinct']:,} branches only in attack graphs "
                      f"(in {g['br']['attack_graphs_with_attack_only']} attack graphs).", ""]
            for proto, P in B["protocols"].items():
                A = P["auc"]
                lines += [f"**AUC, folds `{proto}`**", "", "| method | " + " | ".join(_pt(q) for q in pts) + " |",
                          "|---|" + "---|" * len(pts)]
                for key, label in METHODS:
                    lines.append(f"| {label} | " + " | ".join(_fmt(A[q].get(key)) for q in pts) + " |")
                lines += ["", "Share of test graphs with at least one unseen triple / unseen branch (attack vs "
                          "benign), and the stage LOF at its 99 % threshold:", "",
                          "| point | unseen triple: attack | benign | unseen branch: attack | benign | "
                          "LOF trivial TPR | FPR |", "|---|---|---|---|---|---|---|"]
                for q in pts:
                    a = A[q]
                    v = lambda k: "-" if a.get(k) is None else f"{a[k]['mean']:.2f}"  # noqa: E731
                    lines.append(f"| {_pt(q)} | {v('unseen_triple_attack')} | {v('unseen_triple_benign')} | "
                                 f"{v('unseen_branch_attack')} | {v('unseen_branch_benign')} | "
                                 f"{v('trivial_lof_tpr')} | {v('trivial_lof_fpr')} |")
                lines.append("")
        if "engine" in R:
            lines += engine_report(R["engine"], R.get("baselines", {}).get("title", name))
    return "\n".join(lines)


def write_report(names: Sequence[str]) -> None:
    path = OUT / "GATE0.md"
    keep = "## Conclusions\n\n(to be written)\n"
    if path.exists():
        txt = path.read_text()
        i = txt.find("## Conclusions")
        if i >= 0:
            keep = txt[i:]
    path.write_text(report(names) + "\n" + keep)
    print(f"[gate0] wrote {path}", flush=True)


def _update(name: str, key: str, value: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    R = json.loads(p.read_text()) if p.exists() else {}
    R[key] = value
    p.write_text(json.dumps(R, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="*", default=["baselines", "engine", "report"],
                    choices=["baselines", "engine", "report"])
    ap.add_argument("--datasets", nargs="+", default=["sc1", "sc2", "provmirage"], choices=sorted(DATASETS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--graphs", type=int, default=3, help="engine: test graphs per dataset")
    ap.add_argument("--m", nargs="+", type=int, default=[5, 10], help="engine: numbers of prototypes")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS),
                    help="engine: cost models (d_B, one-sided d_B+)")
    ap.add_argument("--trace-every", type=int, default=50000, help="engine: edges between two trace points")
    ap.add_argument("--no-dense-classes", action="store_true",
                    help="engine: do not time isgad.embed.graph_classes on a complete graph (~1 min, ~9 GB on SC)")
    a = ap.parse_args()
    for name in a.datasets:
        if "baselines" in a.what:
            _update(name, "baselines", run_baselines(name, a.workers))
        if "engine" in a.what and name in ("sc1", "sc2"):
            _update(name, "engine", run_engine(name, a.graphs, a.m, a.workers, a.models, a.trace_every,
                                                    not a.no_dense_classes))
    if "report" in a.what:
        write_report(["sc1", "sc2", "provmirage"])


if __name__ == "__main__":
    main()
