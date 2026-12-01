"""Robustness to mimicry: ISGAD against LEADS on the protocol of LEADS (corrected NDSS 2023 protocol + dilution).

Part A - corrected NDSS protocol. Every evasion graph of Goyal et al. (NDSS 2023) is the benign CNN graph 574 for its
first 716,176 edges, followed by the edges of one drive-by-download graph (checked here edge by edge). The published
protocol trained on CNN 500-574, i.e. on the benign part of every evasion graph. Here graph 574 is left out of
everything (training, prototypes, reference sets, thresholds, test set): training on CNN 500-573, test on CNN 575-599
and the 100 evasion graphs (control: the 100 original drive-by graphs). Graph 574 alone is scored as a control: a
flag that 574 alone also gets is not evidence of the attack.

Part B - controlled dilution. 50 drive-by (300-399) and 50 Java (600-699) attack graphs A (seeded choice), padded
with p = round(k |A|) benign edges, k in {0, 0.5, 1, 2, 4, 8}: the first p edges of a held-out benign CNN graph
(575-599, long enough for k = 8, assigned round-robin), with fresh vertex ids except the 4 system vertices 0-3 shared
by every StreamSpot graph. This is how the NDSS StreamSpot evasion graphs are composed: a plain concatenation whose
benign and attack parts share only the vertices 0-3 (no edge is added). Two layouts: padding BEFORE the attack (NDSS
layout) and AFTER it; both give the same complete graph.

Methods (same graphs, same training graphs, seed 23):

* LEADS through its own pipeline (`leads run`, configuration extending the StreamSpot configurations of LEADS, fixed
  split file, M = 25): original detector (clusters of complete graphs), stage-wise detection with per-cluster
  thresholds and with out-of-fold thresholds. The decision of every test graph at every stage is recomputed with
  LEADS's own code (`leads-core prefixes`, `leads.stages`, `leads.clustering`) and checked against the first alarms
  of `leads-core detect` (detect_stats.json) and its complete test vectors.
* ISGAD with m = 10 prototype graphs (class-wise spanning selection on CNN 500-573): d_B features (`both`:
  normalised distances and size residuals) and d_B+ features (`plus`: log1p of min_j d_B+ and of every d_B+) with
  ISGAD's stage-wise detectors (LOF k = 5, kNN k = 1, out-of-fold thresholds alpha = 0.01, prototype graphs left out
  of every reference set, tie rule), and their complete-graph (static) models; min_j d_B+ with stage thresholds
  (`value` detector); raw min_j d_B+ (edit operations) with one fixed threshold, the largest value of the complete
  non-prototype training graphs, and a sticky alarm. min_j rather than the sum: min_j d_B+(G, P_j) = 0 iff G is
  contained (branch-wise) in one benign prototype, it is the distance to the benign set; both are monotone under
  supergraphs, the sum is also reported (JSON).

Steps (each one caches its outputs in --work):

    prepare   graphs of both parts, TSV edge files for LEADS, manifest
    isgad     prototypes and d_B / d_B+ trajectories (the engine state is cloned at the end of shared prefixes;
              clones are checked against runs from scratch)
    leads     LEADS runs and per-stage decisions
    controls  negative controls with the composition of the attack graphs and a benign tail instead of the attack
              (574 + benign tail; benign padding + benign tail for every k): edge file, ISGAD trajectories, LEADS runs
    evaluate  metrics (JSON)
    report    MIMICRY.md (tables; the hand-written verdict between its markers is kept) and the figure

    python scripts/run_mimicry_leads.py all --work <dir> --workers 3 --out results/leads_protocol/mimicry
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from isgad.data import EdgeStream, load_edges  # noqa: E402
from isgad.detectors import StageModel, StagewiseDetector, fold_assignment, stages  # noqa: E402
from isgad.evaluation import round_scores  # noqa: E402

SEED = 23
TRAIN = list(range(500, 574))
BENIGN_TEST = list(range(575, 600))
NDSS_BASE, NDSS_PREFIX = 574, 716_176
DRIVEBY, JAVA = list(range(300, 400)), list(range(600, 700))
EVASION_OFFSET = 1000
KS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
LAYOUTS = ("before", "after")
N_PER_FAMILY = 50
M_PROTOTYPES = 10
SYSTEM_VERTICES = (0, 1, 2, 3)
PAD_ID_OFFSET = 1_000_000_000
PADDED_GID0 = 10_000
TAIL_ID_OFFSET = 2_000_000_000  # fresh vertex ids of the benign tails of the negative controls
CTRL574_GID0, CTRLPAD_GID0 = 20_000, 21_000
PER_DOUBLING = 4
ALPHA, FOLDS = 0.01, 5
KINDS = ("dB", "dBplus")
LEADS_DETECTORS = ("original", "stagewise", "stagewise_oof")
LEADS_PARTS = ("A-evasion", "A-driveby", "B")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_streamspot() -> EdgeStream:
    return load_edges(ROOT / "data" / "streamspot-dataset-001.tsv", cache_dir=ROOT / "data" / "cache", verbose=True)


def leads_repo() -> Path:
    import leads

    return Path(leads.__file__).resolve().parents[1]


# ============================================================================================== prepare ====
def evasion_graphs(es: EdgeStream):
    """The NDSS evasion graphs (isgad.datasets.mimicry) and, for each one, the drive-by graph it ends with; checks
    that every evasion graph is exactly the edges of 574 followed by the edges of that drive-by graph."""
    from isgad.datasets import mimicry

    em, _ = mimicry.load(es)
    base = es.edges(NDSS_BASE)
    assert base[0].size == NDSS_PREFIX
    by_len: Dict[int, List[int]] = {}
    for d in DRIVEBY:
        by_len.setdefault(es.num_edges(d), []).append(d)
    out = {}
    for e in sorted(int(g) for g in em.gids if g >= EVASION_OFFSET):
        E = em.edges(e)
        if not all(np.array_equal(a[:NDSS_PREFIX], b) for a, b in zip(E, base)):
            raise AssertionError(f"evasion graph {e} does not start with the edges of {NDSS_BASE}")
        tail = [a[NDSS_PREFIX:] for a in E]
        found = [d for d in by_len.get(tail[0].size, [])
                 if all(np.array_equal(t, x) for t, x in zip(tail, es.edges(d)))]
        if len(found) != 1:
            raise AssertionError(f"evasion graph {e}: tail matches {found}")
        out[e] = found[0]
    if len(set(out.values())) != len(out):
        raise AssertionError("two evasion graphs end with the same drive-by graph")
    return em, out


def padding_edges(es: EdgeStream, source: int, n: int):
    """First n edges of a benign graph with fresh vertex ids (system vertices 0-3 kept)."""
    s, st, d, dt, et = es.edges(source, n)
    s, d = s.astype(np.int64).copy(), d.astype(np.int64).copy()
    for x in (s, d):
        m = ~np.isin(x, SYSTEM_VERTICES)
        x[m] += PAD_ID_OFFSET
    return s, st, d, dt, et


def padded_edges(es: EdgeStream, e: dict):
    A = es.edges(e["attack"])
    if e["pad"] == 0:
        return A
    B = padding_edges(es, e["source"], e["pad"])
    first, second = (B, A) if e["layout"] == "before" else (A, B)
    return tuple(np.concatenate([x.astype(np.int64), y.astype(np.int64)]) for x, y in zip(first, second))


def tail_edges(es: EdgeStream, spec):
    """Benign tail of a negative control: the first T edges of benign graph C, fresh vertex ids (0-3 kept)."""
    C, T = int(spec[0]), int(spec[1])
    s, st, d, dt, et = es.edges(C, T)
    s, d = s.astype(np.int64).copy(), d.astype(np.int64).copy()
    for x in (s, d):
        m = ~np.isin(x, SYSTEM_VERTICES)
        x[m] += TAIL_ID_OFFSET
    return s, st, d, dt, et


def control_edges(es: EdgeStream, c: dict):
    T = tail_edges(es, (c["tail"], c["tail_edges"]))
    if c["base"] == "574":
        B = es.edges(NDSS_BASE)
    elif c["pad"]:
        B = padding_edges(es, c["source"], c["pad"])
    else:
        return T
    return tuple(np.concatenate([x.astype(np.int64), y.astype(np.int64)]) for x, y in zip(B, T))


def build_controls(es: EdgeStream, man: dict) -> list:
    """Negative controls with the composition of the attack graphs and a benign tail instead of the attack.

    * Part A ("574+benign"): graph 574 followed by the first T_i edges of benign test graph 575 + i, T_i = length of
      the drive-by tail of evasion graph 1000 + i (same sizes as the evasion graphs 1000-1024);
    * Part B ("pad+benign"): for every k, round(k T_i) padding edges of a held-out CNN graph followed by the first
      T_i edges of another benign test graph C = 575 + i, BEFORE layout (25 per k); T_i = |A| of the attack graph
      4 i of the Part B list (13 drive-by and 12 Java sizes), so that the controls have the sizes of the attacks
      (and the same chance of a grid stage between the end of the padding and the end of the graph)."""
    out = []
    for i, C in enumerate(BENIGN_TEST):
        T = es.num_edges(int(man["evasion"][str(EVASION_OFFSET + i)]))
        out.append({"gid": CTRL574_GID0 + i, "set": "574+benign", "base": "574", "k": None, "pad": NDSS_PREFIX,
                    "source": NDSS_BASE, "tail": C, "tail_edges": T, "edges": NDSS_PREFIX + T})
    attacks = man["attacks"]["drive-by"] + man["attacks"]["java"]
    for j, k in enumerate(KS):
        for i, C in enumerate(BENIGN_TEST):
            a = attacks[4 * i]
            T = es.num_edges(a)
            p = int(round(k * T))
            cands = [b for b in BENIGN_TEST if b != C and es.num_edges(b) >= int(round(max(KS) * T))]
            b = cands[i % len(cands)] if p else None
            out.append({"gid": CTRLPAD_GID0 + 100 * j + i, "set": "pad+benign", "base": "pad" if p else "none",
                        "k": k, "pad": p, "source": b, "tail": C, "tail_edges": T, "size_of_attack": a,
                        "edges": p + T})
    return out


def build_manifest(es: EdgeStream, ev_map: Dict[int, int]) -> dict:
    rng = np.random.default_rng(SEED)
    db = sorted(int(x) for x in rng.choice(DRIVEBY, N_PER_FAMILY, replace=False))
    jv = sorted(int(x) for x in rng.choice(JAVA, N_PER_FAMILY, replace=False))
    padded = []
    gid = PADDED_GID0
    sources = sorted(BENIGN_TEST)
    for i, a in enumerate(db + jv):
        La = es.num_edges(a)
        cands = [b for b in sources if es.num_edges(b) >= int(round(max(KS) * La))]
        b = cands[i % len(cands)]
        for k in KS:
            p = int(round(k * La))
            for layout in (("none",) if p == 0 else LAYOUTS):
                padded.append({"gid": gid, "attack": a, "family": "drive-by" if a in DRIVEBY else "java", "k": k,
                               "layout": layout, "source": b if p else None, "pad": p, "attack_edges": La,
                               "edges": La + p})
                gid += 1
    real = sorted(set(TRAIN + BENIGN_TEST + [NDSS_BASE] + DRIVEBY + jv))
    lengths = {int(g): es.num_edges(g) for g in real}
    for e, d in ev_map.items():
        lengths[int(e)] = NDSS_PREFIX + es.num_edges(d)
    for p in padded:
        lengths[p["gid"]] = p["edges"]
    return {"seed": SEED, "train": TRAIN, "benign_test": BENIGN_TEST, "ndss_base": NDSS_BASE,
            "ndss_prefix_edges": NDSS_PREFIX, "evasion": {str(e): d for e, d in ev_map.items()},
            "attacks": {"drive-by": db, "java": jv}, "ks": list(KS), "padded": padded,
            "padding": {"vertex_id_offset": PAD_ID_OFFSET, "system_vertices": list(SYSTEM_VERTICES),
                        "rule": "first round(k |A|) edges of a held-out CNN graph (575-599) long enough for k = 8, "
                                "round-robin over the attacks; vertex ids + offset except 0-3"},
            "lengths": {str(g): int(n) for g, n in lengths.items()}}


def write_tsv(path: Path, graphs, labels: Sequence[str]) -> Dict[int, int]:
    """StreamSpot-format TSV (src, src type, dst, dst type, edge type, gid), graphs in the given order."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv

    lab = pa.array(list(labels), type=pa.string())
    schema = pa.schema([("s", pa.int64()), ("st", pa.string()), ("d", pa.int64()), ("dt", pa.string()),
                        ("e", pa.string()), ("g", pa.int64())])
    opts = pacsv.WriteOptions(include_header=False, delimiter="\t", quoting_style="none")
    counts: Dict[int, int] = {}
    tmp = path.with_suffix(".tmp")
    with pacsv.CSVWriter(str(tmp), schema, write_options=opts) as w:
        buf, n = [], 0

        def flush():
            cols = [np.concatenate([b[i] for b in buf]) for i in range(6)]
            w.write_table(pa.table([pa.array(cols[0]), pc.take(lab, pa.array(cols[1])), pa.array(cols[2]),
                                    pc.take(lab, pa.array(cols[3])), pc.take(lab, pa.array(cols[4])),
                                    pa.array(cols[5])], schema=schema))

        for gid, (s, st, d, dt, et) in graphs:
            buf.append((np.asarray(s, np.int64), np.asarray(st, np.int32), np.asarray(d, np.int64),
                        np.asarray(dt, np.int32), np.asarray(et, np.int32), np.full(len(s), gid, np.int64)))
            counts[int(gid)] = len(s)
            n += len(s)
            if n >= 5_000_000:
                flush()
                buf, n = [], 0
        if buf:
            flush()
    tmp.rename(path)
    return counts


def cmd_prepare(a) -> None:
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    if (work / "manifest.json").exists() and (work / "partA.tsv").exists() and (work / "partB.tsv").exists():
        log("prepare: done already")
        return
    es = load_streamspot()
    em, ev_map = evasion_graphs(es)
    log(f"prepare: 100 evasion graphs = 574 ({NDSS_PREFIX} edges) + drive-by graph (checked edge by edge)")
    man = build_manifest(es, ev_map)
    # vertex ids: StreamSpot ids below the padding offset; system vertices 0-3 have one type in every graph used
    used = sorted(set(TRAIN + BENIGN_TEST + [NDSS_BASE] + DRIVEBY + JAVA))
    vtype: Dict[int, set] = {v: set() for v in SYSTEM_VERTICES}
    mx = 0
    shared_ok = True
    for g in used:
        s, st, d, dt, _ = es.edges(g)
        mx = max(mx, int(s.max()), int(d.max()))
        for v in SYSTEM_VERTICES:
            vtype[v].update(st[s == v].tolist() + dt[d == v].tolist())
    for p in man["padded"]:
        if p["pad"]:
            va = set(np.concatenate(es.edges(p["attack"])[0:3:2]).tolist())
            vb = set(np.concatenate(es.edges(p["source"], p["pad"])[0:3:2]).tolist())
            shared_ok &= (va & vb) <= set(SYSTEM_VERTICES)
    assert mx < PAD_ID_OFFSET, mx
    man["checks"] = {"max_vertex_id": mx, "system_vertex_types": {str(v): sorted(int(t) for t in ts)
                                                                  for v, ts in vtype.items()},
                     "attack_and_padding_share_only_system_vertices_in_original_ids": bool(shared_ok)}
    log(f"prepare: system vertex types {man['checks']['system_vertex_types']}, max vertex id {mx}, "
        f"attack/padding originally share only 0-3: {shared_ok}")
    (work / "train_cnn.txt").write_text("# CNN 500-573 (574 left out)\n" + "".join(f"{g}\n" for g in TRAIN))
    order_a = TRAIN + BENIGN_TEST + [NDSS_BASE] + DRIVEBY

    def graphs_a():
        for g in order_a:
            yield g, es.edges(g)
        for e in sorted(ev_map):
            yield e, em.edges(e)

    t = time.time()
    ca = write_tsv(work / "partA.tsv", graphs_a(), es.labels)
    log(f"prepare: partA.tsv {sum(ca.values()):,} edges, {len(ca)} graphs ({time.time() - t:.0f} s)")

    def graphs_b():
        for g in TRAIN + BENIGN_TEST:
            yield g, es.edges(g)
        for p in man["padded"]:
            yield p["gid"], padded_edges(es, p)

    t = time.time()
    cb = write_tsv(work / "partB.tsv", graphs_b(), es.labels)
    log(f"prepare: partB.tsv {sum(cb.values()):,} edges, {len(cb)} graphs ({time.time() - t:.0f} s)")
    for c in (ca, cb):
        for g, n in c.items():
            assert man["lengths"][str(g)] == n, (g, n)
    man["tsv"] = {"A": {"graphs": len(ca), "edges": int(sum(ca.values()))},
                  "B": {"graphs": len(cb), "edges": int(sum(cb.values()))}}
    (work / "manifest.json").write_text(json.dumps(man, indent=1))


def read_manifest(work: Path) -> dict:
    return json.loads((Path(work) / "manifest.json").read_text())


# ================================================================================================ ISGAD ====
_W: dict = {}


def clone_engine(eng):
    """Independent copy of a StreamGED (every member of the jitclass state)."""
    import numba
    from isgad.engine import StreamGED, _spec

    new = StreamGED(eng.bank, onesided=eng.onesided)
    a, b = eng._e, new._e
    for name, _ in _spec:
        v = getattr(a, name)
        if isinstance(v, np.ndarray):
            setattr(b, name, v.copy())
        elif isinstance(v, numba.typed.Dict):
            setattr(b, name, v.copy())
        else:
            setattr(b, name, v)
    return new


def _engine(kind: str):
    from isgad.engine import StreamGED

    return StreamGED(_W["bank"], seed=0, onesided=(kind == "dBplus"))


def record_points(L: int, grid: np.ndarray) -> np.ndarray:
    return np.unique(np.concatenate([grid[grid <= L], [L]])).astype(np.int64)


def _tail_record(start: int, La: int, grid: np.ndarray) -> np.ndarray:
    q = grid[(grid > start) & (grid <= start + La)] - start
    return np.unique(np.concatenate([q, [La]])).astype(np.int64)


def _task(task):
    kind, typ, payload = task
    es, grid = _W["es"], _W["grid"]
    t0 = time.process_time()
    out = {}
    n_edges = 0
    if typ == "plain":
        g = int(payload)
        E = es.edges(g)
        rec = record_points(E[0].size, grid)
        v, s = _engine(kind).add_edges(*E, record_at=rec)
        out[g] = (rec, v, s)
        n_edges = E[0].size
    elif typ == "evasion":  # 574, then every drive-by tail from a clone of the engine at 716,176 edges
        eng = _engine(kind)
        brec = grid[grid <= NDSS_PREFIX].astype(np.int64)
        bv, bs = eng.add_edges(*es.edges(NDSS_BASE), record_at=brec)
        n_edges = NDSS_PREFIX
        for e, d in payload:
            T = es.edges(d)
            rel = _tail_record(NDSS_PREFIX, T[0].size, grid)
            tv, ts = clone_engine(eng).add_edges(*T, record_at=rel)
            out[int(e)] = (np.concatenate([brec, NDSS_PREFIX + rel]), np.vstack([bv, tv]), np.vstack([bs, ts]))
            n_edges += T[0].size
    elif typ == "before":  # padding source once, a clone at every padding length, then the attack
        source, items = payload
        maxpad = max(p for _, p, _ in items)
        B = padding_edges(es, source, maxpad)
        brec = grid[grid <= maxpad].astype(np.int64)
        eng = _engine(kind)
        bv = np.zeros((brec.size, _W["bank"].m), np.int64)
        bs = np.zeros((brec.size, 2), np.int64)
        pos = 0
        for pad in sorted(set(p for _, p, _ in items)):
            sel = (brec > pos) & (brec <= pad)
            v, s = eng.add_edges(*(x[pos:pad] for x in B), record_at=brec[sel] - pos)
            bv[sel], bs[sel] = v, s
            n_edges += pad - pos
            pos = pad
            for pg, p, att in items:
                if p != pad:
                    continue
                A = es.edges(att)
                rel = _tail_record(pad, A[0].size, grid)
                tv, ts = clone_engine(eng).add_edges(*A, record_at=rel)
                keep = brec <= pad
                out[int(pg)] = (np.concatenate([brec[keep], pad + rel]), np.vstack([bv[keep], tv]),
                                np.vstack([bs[keep], ts]))
                n_edges += A[0].size
        out[("base", int(source))] = (brec, bv, bs)
    elif typ == "after":  # attack, then the longest padding: every k is a prefix of the same stream
        att, source, items = payload
        A = es.edges(att)
        La = A[0].size
        maxpad = max(p for _, p in items)
        B = padding_edges(es, source, maxpad)
        S = tuple(np.concatenate([x.astype(np.int64), y.astype(np.int64)]) for x, y in zip(A, B))
        rec = np.unique(np.concatenate([grid[grid <= La + maxpad], [La + p for _, p in items]])).astype(np.int64)
        v, s = _engine(kind).add_edges(*S, record_at=rec)
        n_edges = S[0].size
        ingrid = np.isin(rec, grid)
        for pg, p in items:
            n = La + p
            sel = (rec <= n) & (ingrid | (rec == n))
            out[int(pg)] = (rec[sel], v[sel], s[sel])
    elif typ == "composed":  # negative controls: a base (574, benign padding or nothing), then a benign tail
        base_kind, base_arg, items = payload
        maxpad = max(p for _, p, _ in items)
        if base_kind == "574":
            B = es.edges(NDSS_BASE)
        elif base_kind == "pad":
            B = padding_edges(es, base_arg, maxpad)
        else:
            B = es.edges(int(items[0][2][0]), 0)
        brec = grid[grid <= maxpad].astype(np.int64)
        eng = _engine(kind)
        bv = np.zeros((brec.size, _W["bank"].m), np.int64)
        bs = np.zeros((brec.size, 2), np.int64)
        pos = 0
        for pad in sorted(set(p for _, p, _ in items)):
            sel = (brec > pos) & (brec <= pad)
            v, s = eng.add_edges(*(x[pos:pad] for x in B), record_at=brec[sel] - pos)
            bv[sel], bs[sel] = v, s
            n_edges += pad - pos
            pos = pad
            for pg, p, spec in items:
                if p != pad:
                    continue
                T = tail_edges(es, spec)
                rel = _tail_record(pad, T[0].size, grid)
                tv, ts = clone_engine(eng).add_edges(*T, record_at=rel)
                keep = brec <= pad
                out[int(pg)] = (np.concatenate([brec[keep], pad + rel]), np.vstack([bv[keep], tv]),
                                np.vstack([bs[keep], ts]))
                n_edges += T[0].size
    elif typ == "direct":  # check of the clones: the same graph from scratch
        label, edges = payload
        rec = record_points(edges[0].size, grid)
        v, s = _engine(kind).add_edges(*edges, record_at=rec)
        out[("direct", label)] = (rec, v, s)
        n_edges = edges[0].size
    else:
        raise ValueError(typ)
    return kind, typ, out, time.process_time() - t0, n_edges


def isgad_tasks(es: EdgeStream, man: dict, kinds: Sequence[str]) -> list:
    padded = [p for p in man["padded"] if p["pad"] > 0]
    plain = sorted(set(TRAIN + BENIGN_TEST + [NDSS_BASE] + DRIVEBY + man["attacks"]["java"]))
    tasks = []
    for kind in kinds:
        for g in plain:
            tasks.append((es.num_edges(g), (kind, "plain", g)))
        ev = sorted((int(e), int(d)) for e, d in man["evasion"].items())
        tasks.append((NDSS_PREFIX + sum(es.num_edges(d) for _, d in ev), (kind, "evasion", ev)))
        by_src: Dict[int, list] = {}
        for p in padded:
            if p["layout"] == "before":
                by_src.setdefault(p["source"], []).append((p["gid"], p["pad"], p["attack"]))
        for b, items in by_src.items():
            cost = max(i[1] for i in items) + sum(es.num_edges(i[2]) for i in items)
            tasks.append((cost, (kind, "before", (b, items))))
        by_att: Dict[int, list] = {}
        for p in padded:
            if p["layout"] == "after":
                by_att.setdefault((p["attack"], p["source"]), []).append((p["gid"], p["pad"]))
        for (att, b), items in by_att.items():
            tasks.append((es.num_edges(att) + max(i[1] for i in items), (kind, "after", (att, b, items))))
        # checks of the clones: one evasion graph and the largest padding of the first attack, from scratch
        e0 = ev[0]
        tasks.append((man["lengths"][str(e0[0])], (kind, "direct", (
            f"evasion:{e0[0]}", tuple(np.concatenate([x.astype(np.int64), y.astype(np.int64)])
                                      for x, y in zip(es.edges(NDSS_BASE), es.edges(e0[1])))))))
        p0 = max((p for p in padded if p["layout"] == "before" and p["attack"] == padded[0]["attack"]),
                 key=lambda p: p["pad"])
        tasks.append((p0["edges"], (kind, "direct", (f"padded:{p0['gid']}", padded_edges(es, p0)))))
    tasks.sort(key=lambda t: -t[0])
    return [t for _, t in tasks]


def save_traj(path: Path, traj: Dict[int, tuple], extra: dict) -> None:
    gids = sorted(traj)
    ptr = np.concatenate([[0], np.cumsum([traj[g][0].size for g in gids])]).astype(np.int64)
    np.savez(path, gids=np.array(gids, np.int64), ptr=ptr,
             q=np.concatenate([traj[g][0] for g in gids]).astype(np.int64),
             values=np.vstack([traj[g][1] for g in gids]).astype(np.int64),
             sizes=np.vstack([traj[g][2] for g in gids]).astype(np.int64), **extra)


def load_traj(path: Path) -> Dict[int, tuple]:
    with np.load(path) as z:
        gids, ptr = z["gids"], z["ptr"]
        q, v, s = z["q"], z["values"], z["sizes"]
    return {int(g): (q[ptr[i]:ptr[i + 1]], v[ptr[i]:ptr[i + 1]], s[ptr[i]:ptr[i + 1]]) for i, g in enumerate(gids)}


def cmd_isgad(a) -> None:
    from isgad.embed import bank_of, select_prototypes

    work = Path(a.work)
    idir = work / "isgad"
    idir.mkdir(parents=True, exist_ok=True)
    man = read_manifest(work)
    kinds = [k for k in KINDS if not (idir / f"traj_{k}.npz").exists()]
    if not kinds:
        log("isgad: done already")
        return
    es = load_streamspot()
    pfile = idir / "prototypes.json"
    if pfile.exists():
        protos = json.loads(pfile.read_text())["prototypes"]
    else:
        t = time.time()
        protos = select_prototypes(es, {"cnn": TRAIN}, M_PROTOTYPES, a.workers, verbose=True)
        pfile.write_text(json.dumps({"prototypes": [int(p) for p in protos], "seconds": time.time() - t,
                                     "rule": "isgad.embed.select_prototypes on the complete CNN graphs 500-573"}))
    assert NDSS_BASE not in protos and set(protos) <= set(TRAIN)
    log(f"isgad: prototypes {protos}")
    lengths = {int(g): int(n) for g, n in man["lengths"].items()}
    grid = stages(max(lengths.values()), PER_DOUBLING)
    _W.update(es=es, bank=bank_of(es, protos), grid=grid)
    tasks = isgad_tasks(es, man, kinds)
    log(f"isgad: {len(tasks)} tasks ({kinds}) on {a.workers} workers")
    import pickle

    raw = idir / ("raw_" + "_".join(kinds) + ".pkl")
    t0 = time.time()
    if raw.exists():  # engine outputs of an interrupted run (before the checks)
        res, cpu = pickle.loads(raw.read_bytes())
    else:
        res = {k: {} for k in kinds}
        cpu = {k: {} for k in kinds}
        done = 0
        with mp.get_context("fork").Pool(a.workers) as pool:
            for kind, typ, out, sec, ne in pool.imap_unordered(_task, tasks, chunksize=1):
                res[kind].update(out)
                c = cpu[kind].setdefault(typ, {"tasks": 0, "cpu_s": 0.0, "edges": 0})
                c["tasks"] += 1
                c["cpu_s"] += sec
                c["edges"] += int(ne)
                done += 1
                if done % 25 == 0 or done == len(tasks):
                    log(f"isgad: {done}/{len(tasks)} tasks, {time.time() - t0:.0f} s")
        raw.write_bytes(pickle.dumps((res, cpu)))
    for kind in kinds:
        r = res[kind]
        checks = {}
        # clones against runs from scratch
        for key in [k for k in r if isinstance(k, tuple) and k[0] == "direct"]:
            label = key[1]
            g = int(label.split(":")[1])
            q1, v1, s1 = r[key]
            q2, v2, s2 = r[g]
            checks[label] = bool(np.array_equal(q1, q2) and np.array_equal(v1, v2) and np.array_equal(s1, s2))
        # padding states of the BEFORE layout = states of the source graph itself (vertex ids do not matter)
        nb = 0
        for key in [k for k in r if isinstance(k, tuple) and k[0] == "base"]:
            q1, v1, s1 = r[key]
            q2, v2, s2 = r[key[1]]
            idx = np.searchsorted(q2, q1)
            nb += int(not (np.array_equal(q2[idx], q1) and np.array_equal(v2[idx], v1) and np.array_equal(s2[idx], s1)))
        checks["before_padding_states_equal_source_states"] = nb == 0
        # same complete graph in both layouts; k = 0 graphs are the attacks themselves
        by = {}
        for p in man["padded"]:
            if p["pad"] == 0:
                r[p["gid"]] = r[p["attack"]]
            by.setdefault((p["attack"], p["k"]), {})[p["layout"]] = p["gid"]
        bad = 0
        for d in by.values():
            if "before" in d:
                b, f = r[d["before"]], r[d["after"]]
                bad += int(not (b[0][-1] == f[0][-1] and np.array_equal(b[1][-1], f[1][-1])
                                and np.array_equal(b[2][-1], f[2][-1])))
        checks["complete_graph_equal_in_both_layouts"] = bad == 0
        for g, (q, _, _) in r.items():
            if not isinstance(g, tuple):
                assert np.array_equal(q, record_points(lengths[g], grid)), g
        log(f"isgad {kind}: checks {checks}")
        if not all(checks.values()):
            raise AssertionError(f"isgad {kind}: failed checks {checks}")
        traj = {g: v for g, v in r.items() if not isinstance(g, tuple)}
        save_traj(idir / f"traj_{kind}.npz", traj, {"prototypes": np.array(protos, np.int64)})
        (idir / f"meta_{kind}.json").write_text(json.dumps({"checks": checks, "cpu": cpu[kind],
                                                             "wall_s": time.time() - t0}, indent=1))


# ================================================================================================ LEADS ====
def leads_classes(part: str, man: dict) -> list:
    cnn = {"name": "cnn", "gids": "500-573,575-599"}
    if part == "A-evasion":
        return [cnn, {"name": "evasion", "gids": f"{EVASION_OFFSET}-{EVASION_OFFSET + 99}", "attack": True}]
    if part == "A-driveby":
        return [cnn, {"name": "drive-by-download", "gids": "300-399", "attack": True}]
    if part == "C":
        return [cnn, {"name": "control", "gids": [int(c["gid"]) for c in man["controls"]], "attack": True}]
    g = [p["gid"] for p in man["padded"]]
    assert g == list(range(g[0], g[-1] + 1))
    return [cnn, {"name": "padded", "gids": f"{g[0]}-{g[-1]}", "attack": True}]


def write_leads_config(work: Path, part: str, det: str, man: dict) -> Path:
    import yaml

    base = "streamspot.yaml" if det == "original" else "streamspot_stagewise.yaml"
    cfg = {"extends": str(leads_repo() / "configs" / base),
           "name": f"mimicry_{part}",
           "dataset": {"edges": str(work / {"B": "partB.tsv", "C": "partC.tsv"}.get(part, "partA.tsv")),
                       "classes": leads_classes(part, man), "subsets": {"CNN": ["cnn"]}},
           "experiment": {"subset": "CNN", "tau": 0.75, "split_file": str(work / "train_cnn.txt"), "seed": SEED},
           "evaluation": {"plot": False}}
    if det != "original":
        cfg["stagewise"] = {"workers": 1, "threshold": "oof" if det == "stagewise_oof" else "cluster"}
    path = work / "leads" / "configs" / f"{part}_{det}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def leads_prefix_vectors(work: Path, tsv: str, gids: Sequence[int], proto: Path, max_len: int) -> dict:
    from leads.core import core_binary
    from leads.stages import read_prefix_vectors, write_stage_file

    d = work / "leads" / "prefix"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{tsv}_vectors.tsv"
    if not out.exists():
        write_stage_file(d / f"{tsv}_stages.txt", stages(max_len, PER_DOUBLING))
        (d / f"{tsv}_gids.txt").write_text("".join(f"{g}\n" for g in gids))
        subprocess.run([str(core_binary()), "prefixes", "--edges", str(work / f"part{tsv}.tsv"),
                        "--gids", str(d / f"{tsv}_gids.txt"), "--prototypes", str(proto),
                        "--stages", str(d / f"{tsv}_stages.txt"), "--vectors-out", str(out.with_suffix(".tmp")),
                        "--complete"], check=True)
        out.with_suffix(".tmp").rename(out)
    return read_prefix_vectors(out)


def leads_decisions(run: Path, prefix: dict, gids: Sequence[int], lengths: Dict[int, int], grid: np.ndarray) -> dict:
    """Per graph: complete-graph decision of the original model, and for a stage-wise run the decision at every
    grid stage <= |G| (leads-core detect classifies a graph exactly there)."""
    from leads.clustering import ClusterModel
    from leads.evaluation import ratio_score
    from leads.stages import TOLERANCE, model_for_stage, read_stage_models

    model = ClusterModel.load(run)
    stagewise = (run / "stage_models.tsv").exists()
    out = {}
    comp = np.vstack([prefix[g][1][int(np.flatnonzero(prefix[g][0] == lengths[g])[-1])] for g in gids])
    d, cl, an = model.classify(comp)
    for i, g in enumerate(gids):
        out[g] = {"complete_distance": float(d[i]), "complete_alarm": bool(an[i]),
                  "complete_ratio": float(ratio_score(d[i:i + 1], model.effective_thresholds()[cl[i:i + 1]])[0])}
    if stagewise:
        st_list, st_index, st_models = read_stage_models(run / "stage_models.tsv")
        per = {g: ([], [], [], []) for g in gids}
        qs = sorted(set(int(q) for g in gids for q in grid[grid <= lengths[g]]))
        for q in qs:
            gg = [g for g in gids if lengths[g] >= q]
            X = np.vstack([prefix[g][1][int(np.flatnonzero(prefix[g][0] == q)[0])] for g in gg])
            mdl = model_for_stage(q, st_list, st_index, st_models)
            dd, cc, aa = mdl.classify(X, TOLERANCE)
            rr = ratio_score(dd, mdl.effective_thresholds()[cc], TOLERANCE)
            for j, g in enumerate(gg):
                per[g][0].append(q)
                per[g][1].append(float(dd[j]))
                per[g][2].append(float(rr[j]))
                per[g][3].append(bool(aa[j]))
        for g in gids:
            out[g].update(q=per[g][0], distance=per[g][1], ratio=per[g][2], alarm=per[g][3])
    return out


def cmd_leads(a) -> None:
    work = Path(a.work)
    man = read_manifest(work)
    lengths = {int(g): int(n) for g, n in man["lengths"].items()}
    env = dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    runs = {}
    for part in LEADS_PARTS:
        for det in LEADS_DETECTORS:
            run = work / "leads" / "runs" / f"{part}_{det}"
            runs[(part, det)] = run
            if (run / "summary.json").exists():
                continue
            cfg = write_leads_config(work, part, det, man)
            t = time.time()
            log(f"leads: {part} {det}...")
            with open(work / "leads" / f"{part}_{det}.log", "w") as fh:
                subprocess.run([sys.executable, "-m", "leads", "run", str(cfg), "--out", str(run), "--quiet"],
                               check=True, env=env, stdout=fh, stderr=subprocess.STDOUT)
            log(f"leads: {part} {det} done in {time.time() - t:.0f} s")
    ref = runs[("A-evasion", "original")]
    same = {f"{p}_{d}": all((r / f).read_bytes() == (ref / f).read_bytes()
                            for f in ("prototypes.tsv", "train_vectors.tsv", "model.tsv"))
            for (p, d), r in runs.items()}
    log(f"leads: same prototypes, training vectors and model as A-evasion_original: {same}")
    if not all(same.values()):
        raise AssertionError("the LEADS runs do not share their training")
    grid = stages(max(lengths.values()), PER_DOUBLING)
    gA = BENIGN_TEST + [NDSS_BASE] + DRIVEBY + sorted(int(e) for e in man["evasion"])
    gB = BENIGN_TEST + [p["gid"] for p in man["padded"]]
    pref = {"A": leads_prefix_vectors(work, "A", gA, ref / "prototypes.tsv", max(lengths[g] for g in gA)),
            "B": leads_prefix_vectors(work, "B", gB, ref / "prototypes.tsv", max(lengths[g] for g in gB))}
    records, checks = {}, {}
    for (part, det), run in runs.items():
        tsv = "B" if part == "B" else "A"
        gids = gB if tsv == "B" else gA
        key = f"{tsv}_{det}"
        if key not in records:
            records[key] = leads_decisions(run, pref[tsv], gids, lengths, grid)
        rec = records[key]
        stats = json.loads((run / "detect_stats.json").read_text())
        tg = [int(g) for g in stats["gids"]]
        n_ok = sum(int(stats["graph_num_edges"][i]) == lengths[g] for i, g in enumerate(tg))
        c = {"test_graphs": len(tg), "edge_counts_match": n_ok}
        if det != "original":
            mine = [next((q for q, al in zip(rec[g]["q"], rec[g]["alarm"]) if al), -1) for g in tg]
            c["first_alarm_mismatches"] = int(sum(int(m != int(f)) for m, f in zip(mine, stats["first_alarm_edges"])))
            from leads.clustering import read_vectors

            vg, V = read_vectors(run / "test_vectors.tsv")
            mine_v = np.vstack([pref[tsv][int(g)][1][int(np.flatnonzero(pref[tsv][int(g)][0] == lengths[int(g)])[-1])]
                                for g in vg])
            c["complete_vectors_max_abs_diff"] = float(np.abs(mine_v - V).max())
        else:
            import csv

            with open(run / "final_scores.csv") as fh:
                fin = {int(r["gid"]): int(r["anomaly"]) for r in csv.DictReader(fh)}
            c["complete_decision_mismatches"] = int(sum(int(fin[g] != int(rec[g]["complete_alarm"])) for g in tg))
            c["first_alarm_edges_max"] = int(max(stats["first_alarm_edges"]))
        checks[f"{part}_{det}"] = c
    log(f"leads: checks {json.dumps(checks)}")
    out = {"records": {k: {str(g): v for g, v in r.items()} for k, r in records.items()}, "checks": checks,
           "runs": {f"{p}_{d}": str(r) for (p, d), r in runs.items()}}
    (work / "leads" / "decisions.json").write_text(json.dumps(out))


# ============================================================================================= controls ====
def cmd_controls(a) -> None:
    """Negative controls (benign tail instead of the attack): edge file, ISGAD trajectories, LEADS runs."""
    from isgad.embed import bank_of

    work = Path(a.work)
    man = read_manifest(work)
    cfile = work / "controls.json"
    es = None
    if not cfile.exists():
        es = load_streamspot()
        cfile.write_text(json.dumps(build_controls(es, man), indent=1))
    ctrl = json.loads(cfile.read_text())
    man["controls"] = ctrl
    clen = {int(c["gid"]): int(c["edges"]) for c in ctrl}
    if not (work / "partC.tsv").exists():
        es = es or load_streamspot()

        def graphs():
            for g in TRAIN + BENIGN_TEST:
                yield g, es.edges(g)
            for c in ctrl:
                yield c["gid"], control_edges(es, c)

        cnt = write_tsv(work / "partC.tsv", graphs(), es.labels)
        assert all(cnt[g] == n for g, n in clen.items())
        log(f"controls: partC.tsv {sum(cnt.values()):,} edges, {len(cnt)} graphs")
    # ISGAD ------------------------------------------------------------------------------------------------
    idir = work / "isgad"
    kinds = [k for k in KINDS if not (idir / f"traj_ctrl_{k}.npz").exists()]
    if kinds:
        es = es or load_streamspot()
        protos = json.loads((idir / "prototypes.json").read_text())["prototypes"]
        all_len = {**{int(g): int(n) for g, n in man["lengths"].items()}, **clen}
        grid = stages(max(all_len.values()), PER_DOUBLING)
        _W.update(es=es, bank=bank_of(es, protos), grid=grid)
        c1 = [c for c in ctrl if c["base"] == "574"]
        tasks = []
        for kind in kinds:
            tasks.append((kind, "composed", ("574", None, [(c["gid"], c["pad"], (c["tail"], c["tail_edges"]))
                                                          for c in c1])))
            by: Dict[int, list] = {}
            for c in ctrl:
                if c["base"] == "pad":
                    by.setdefault(c["source"], []).append((c["gid"], c["pad"], (c["tail"], c["tail_edges"])))
            for b, items in by.items():
                tasks.append((kind, "composed", ("pad", b, items)))
            tasks.append((kind, "composed", ("none", None, [(c["gid"], 0, (c["tail"], c["tail_edges"]))
                                                           for c in ctrl if c["base"] == "none"])))
            for c in (max((c for c in ctrl if c["base"] == "pad"), key=lambda c: c["pad"]), c1[0]):
                tasks.append((kind, "direct", (f"ctrl:{c['gid']}", control_edges(es, c))))
        log(f"controls: {len(tasks)} ISGAD tasks on {a.workers} workers")
        res = {k: {} for k in kinds}
        t0 = time.time()
        with mp.get_context("fork").Pool(a.workers) as pool:
            for kind, typ, out, sec, ne in pool.imap_unordered(_task, tasks, chunksize=1):
                res[kind].update(out)
        for kind in kinds:
            r = res[kind]
            checks = {}
            for key in [k for k in r if isinstance(k, tuple)]:
                g = int(key[1].split(":")[1])
                checks[key[1]] = all(np.array_equal(x, y) for x, y in zip(r[key], r[g]))
            traj = {g: v for g, v in r.items() if not isinstance(g, tuple)}
            checks["record_points"] = all(np.array_equal(q, record_points(clen[g], grid))
                                          for g, (q, _, _) in traj.items())
            log(f"controls ISGAD {kind}: checks {checks} ({time.time() - t0:.0f} s)")
            if not all(checks.values()):
                raise AssertionError(checks)
            save_traj(idir / f"traj_ctrl_{kind}.npz", traj, {})
            (idir / f"meta_ctrl_{kind}.json").write_text(json.dumps({"checks": checks}))
    # LEADS ------------------------------------------------------------------------------------------------
    dfile = work / "leads" / "decisions_C.json"
    if dfile.exists():
        return
    env = dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    ref = work / "leads" / "runs" / "A-evasion_original"
    lengths = {**{int(g): int(n) for g, n in man["lengths"].items()}, **clen}
    grid = stages(max(lengths.values()), PER_DOUBLING)
    gC = BENIGN_TEST + [int(c["gid"]) for c in ctrl]
    pref = None
    records, checks = {}, {}
    for det in LEADS_DETECTORS:
        run = work / "leads" / "runs" / f"C_{det}"
        if not (run / "summary.json").exists():
            cfg = write_leads_config(work, "C", det, man)
            log(f"leads: C {det}...")
            with open(work / "leads" / f"C_{det}.log", "w") as fh:
                subprocess.run([sys.executable, "-m", "leads", "run", str(cfg), "--out", str(run), "--quiet"],
                               check=True, env=env, stdout=fh, stderr=subprocess.STDOUT)
        same = all((run / f).read_bytes() == (ref / f).read_bytes()
                   for f in ("prototypes.tsv", "train_vectors.tsv", "model.tsv"))
        if not same:
            raise AssertionError(f"C_{det} does not share the training of the other runs")
        if pref is None:
            pref = leads_prefix_vectors(work, "C", gC, ref / "prototypes.tsv", max(lengths[g] for g in gC))
        rec = leads_decisions(run, pref, gC, lengths, grid)
        records[f"C_{det}"] = rec
        stats = json.loads((run / "detect_stats.json").read_text())
        tg = [int(g) for g in stats["gids"]]
        c = {"test_graphs": len(tg), "edge_counts_match": sum(int(stats["graph_num_edges"][i]) == lengths[g]
                                                               for i, g in enumerate(tg)), "same_training": same}
        if det != "original":
            mine = [next((q for q, al in zip(rec[g]["q"], rec[g]["alarm"]) if al), -1) for g in tg]
            c["first_alarm_mismatches"] = int(sum(int(m != int(f)) for m, f in zip(mine, stats["first_alarm_edges"])))
        checks[f"C_{det}"] = c
    log(f"controls LEADS: checks {checks}")
    dfile.write_text(json.dumps({"records": {k: {str(g): v for g, v in r.items()} for k, r in records.items()},
                                 "checks": checks}))


# ============================================================================================= evaluate ====
class GraphRec:
    """Decisions of one method on one graph: per evaluated state (q, score, alarm) and on the complete graph."""

    __slots__ = ("q", "score", "alarm", "c_score", "c_alarm")

    def __init__(self, q, score, alarm, c_score=None, c_alarm=None):
        self.q = np.asarray(q, np.int64)
        self.score = np.asarray(score, np.float64)
        self.alarm = np.asarray(alarm, bool)
        self.c_score, self.c_alarm = c_score, c_alarm


def isgad_methods(work: Path, man: dict, test: Sequence[int]) -> Tuple[Dict[str, Dict[int, GraphRec]], dict]:
    from isgad.embed import bank_of
    from isgad.features import GEDFeatures

    lengths = {int(g): int(n) for g, n in man["lengths"].items()}
    lengths.update({int(c["gid"]): int(c["edges"]) for c in man.get("controls", [])})
    es = load_streamspot()
    protos = json.loads((work / "isgad" / "prototypes.json").read_text())["prototypes"]
    bank = bank_of(es, protos)
    del es
    refg = [g for g in TRAIN if g not in protos]
    folds = {int(g): int(f) for g, f in fold_assignment(np.array(TRAIN), FOLDS, SEED).items()}
    grid = stages(max(lengths.values()), PER_DOUBLING)
    needed = sorted(set(int(q) for g in test for q in grid[grid <= lengths[g]]))
    methods: Dict[str, Dict[int, GraphRec]] = {}
    info: dict = {"prototypes": protos, "reference_graphs": refg, "thresholds": {}}
    for kind in KINDS:
        traj = load_traj(work / "isgad" / f"traj_{kind}.npz")
        if man.get("controls"):
            traj.update(load_traj(work / "isgad" / f"traj_ctrl_{kind}.npz"))
        feat = GEDFeatures(m=M_PROTOTYPES, kind="both" if kind == "dB" else "plus", prototypes=protos)
        feat.bank = bank
        X = {g: feat.from_raw(v, s) for g, (q, v, s) in traj.items()}
        row = {g: {int(x): i for i, x in enumerate(traj[g][0])} for g in traj}

        def state(g, n, cols=None):
            x = X[g][row[g][int(n)]]
            return x if cols is None else x[cols]

        views = [("lof", 5, None), ("knn", 1, None)]
        if kind == "dBplus":
            views.append(("value", 0, [0]))
        for det, k, cols in views:
            name = f"isgad-{kind}-{det}{k if det != 'value' else ''}" if det != "value" else "isgad-dBplus-min-stage"
            ref = {q: (np.vstack([state(g, min(q, lengths[g]), cols) for g in refg]), np.array(refg)) for q in needed}
            sd = StagewiseDetector(det, k, ALPHA, FOLDS, SEED, tie_rule=True).fit(ref, folds)
            sm = None
            if det != "value":
                sm = StageModel(det, k, ALPHA, FOLDS, SEED, tie_rule=True).fit(
                    np.vstack([state(g, lengths[g]) for g in refg]), np.array(refg), folds)
            S = {g: ([], [], []) for g in test}
            for q in needed:
                gg = [g for g in test if lengths[g] >= q]
                sc = sd.score(q, np.vstack([state(g, q, cols) for g in gg]))
                th = sd.threshold(q)
                for g, s in zip(gg, sc):
                    S[g][0].append(q)
                    S[g][1].append(float(s) - th)  # margin: alarm iff > 0
                    S[g][2].append(bool(s > th))
            recs = {}
            if sm is not None:
                csc = sm.score(np.vstack([state(g, lengths[g]) for g in test]))
                cal = sm.alarm(csc)
            for i, g in enumerate(test):
                recs[g] = GraphRec(*S[g], None if sm is None else float(csc[i]), None if sm is None else bool(cal[i]))
            methods[name] = recs
            info["thresholds"][name] = {"stages": {str(q): sd.threshold(q) for q in needed},
                                        "complete": None if sm is None else sm.threshold}
        if kind == "dBplus":  # raw min_j d_B+ (edit operations), one fixed threshold, sticky
            for agg in ("min", "sum"):
                f = (lambda v: v.min(axis=1) / 2.0) if agg == "min" else (lambda v: v.sum(axis=1) / 2.0)
                train_vals = {g: float(f(traj[g][1][-1:])[0]) for g in refg}
                theta = max(train_vals.values())
                name = f"isgad-dBplus-raw-{agg}-fixed"
                recs = {}
                for g in test:
                    q, v, _ = traj[g]
                    val = f(v)
                    recs[g] = GraphRec(q, val, val > theta, float(val[-1]), bool(val[-1] > theta))
                methods[name] = recs
                info["thresholds"][name] = {"fixed": theta, "train_values": {str(g): x for g, x in train_vals.items()},
                                            "rule": "largest value of the complete non-prototype training graphs"}
                # same score at the grid stages only (the evaluation points of the stage-wise detectors)
                methods[name + "-grid"] = {g: GraphRec(r.q[np.isin(r.q, grid)], r.score[np.isin(r.q, grid)],
                                                       r.alarm[np.isin(r.q, grid)], r.c_score, r.c_alarm)
                                           for g, r in recs.items()}
    return methods, info


def leads_methods(work: Path) -> Tuple[Dict[str, Dict[int, GraphRec]], dict]:
    d = json.loads((work / "leads" / "decisions.json").read_text())
    if (work / "leads" / "decisions_C.json").exists():
        c = json.loads((work / "leads" / "decisions_C.json").read_text())
        d["records"].update(c["records"])
        d["checks"].update(c["checks"])
    methods: Dict[str, Dict[int, GraphRec]] = {}
    for det, name in (("original", "leads-original"), ("stagewise", "leads-sw-cluster"),
                      ("stagewise_oof", "leads-sw-oof")):
        recs = {}
        for tsv in [t for t in ("A", "B", "C") if f"{t}_{det}" in d["records"]]:
            for g, r in d["records"][f"{tsv}_{det}"].items():
                g = int(g)
                if g in recs:
                    continue
                if det == "original":
                    recs[g] = GraphRec([], [], [], r["complete_distance"], r["complete_alarm"])
                else:
                    recs[g] = GraphRec(r["q"], r["ratio"], r["alarm"], r["complete_distance"], r["complete_alarm"])
        methods[name] = recs
    return methods, d["checks"]


def auc_ties(pos, neg) -> Tuple[float, float]:
    """AUC (ties count 1/2) on scores at the tie rule of isgad.evaluation.round_scores, and the fraction of
    (attack, benign) pairs that are tied."""
    p = round_scores(np.asarray(pos, float))
    n = round_scores(np.asarray(neg, float))
    if p.size == 0 or n.size == 0:
        return math.nan, math.nan
    gt = (p[:, None] > n[None, :]).mean()
    eq = (p[:, None] == n[None, :]).mean()
    return float(gt + 0.5 * eq), float(eq)


def graph_view(r: GraphRec, start: int) -> dict:
    """Sticky decisions of a graph whose attack starts after `start` edges (0: every state contains attack edges)."""
    att = r.q > start
    out = {"evaluated_states": int(r.q.size), "attack_states": int(att.sum()),
           "any": bool(r.alarm.any()), "attack": bool(r.alarm[att].any()), "padding": bool(r.alarm[~att].any()),
           "first_attack_q": int(r.q[att][r.alarm[att]][0]) if r.alarm[att].any() else None,
           "sticky_attack": float(r.score[att].max()) if att.any() else -math.inf,
           "sticky_all": float(r.score.max()) if r.q.size else -math.inf,
           "complete_score": r.c_score, "complete_alarm": r.c_alarm}
    out["delay"] = None if out["first_attack_q"] is None else out["first_attack_q"] - start
    return out


def set_metrics(views: List[dict], benign: List[dict]) -> dict:
    n = len(views)
    out = {"n": n}
    if not n:
        return out
    stage = views[0]["evaluated_states"] > 0 or any(v["evaluated_states"] for v in views)
    if stage:
        out["detected_attack_states"] = float(np.mean([v["attack"] for v in views]))
        out["alarmed_any_state"] = float(np.mean([v["any"] for v in views]))
        out["alarmed_padding_states"] = float(np.mean([v["padding"] for v in views]))
        out["no_attack_state_evaluated"] = int(sum(v["attack_states"] == 0 for v in views))
        dl = [v["delay"] for v in views if v["delay"] is not None]
        out["delay_median"] = float(np.median(dl)) if dl else None
        out["auc_sticky"], out["auc_sticky_ties"] = auc_ties([v["sticky_attack"] for v in views],
                                                             [b["sticky_all"] for b in benign])
    if views[0]["complete_alarm"] is not None:
        out["detected_complete"] = float(np.mean([v["complete_alarm"] for v in views]))
        if stage:  # stage-wise detection, plus the complete-graph model when the graph ends
            out["detected_attack_states_or_complete"] = float(np.mean([v["attack"] or v["complete_alarm"]
                                                                       for v in views]))
        out["auc_complete"], out["auc_complete_ties"] = auc_ties([v["complete_score"] for v in views],
                                                                 [b["complete_score"] for b in benign])
    return out


def vs_control(attack: List[dict], control: List[dict]) -> dict:
    """AUC of attack graphs against negative controls of the same composition: complete-graph scores, and sticky
    scores over the states that contain the attack (resp. the benign tail)."""
    out = {}
    if attack and attack[0]["complete_score"] is not None:
        out["auc_complete"], out["auc_complete_ties"] = auc_ties([v["complete_score"] for v in attack],
                                                                 [v["complete_score"] for v in control])
    if attack and any(v["evaluated_states"] for v in attack):
        out["auc_sticky"], out["auc_sticky_ties"] = auc_ties([v["sticky_attack"] for v in attack],
                                                             [v["sticky_attack"] for v in control])
    return out


def benign_metrics(benign: List[dict]) -> dict:
    out = {"n": len(benign)}
    if benign and (benign[0]["evaluated_states"] or any(b["evaluated_states"] for b in benign)):
        out["fpr_any_state"] = float(np.mean([b["any"] for b in benign]))
        out["fpr_any_state_count"] = int(sum(b["any"] for b in benign))
    if benign and benign[0]["complete_alarm"] is not None:
        out["fpr_complete"] = float(np.mean([b["complete_alarm"] for b in benign]))
        out["fpr_complete_count"] = int(sum(b["complete_alarm"] for b in benign))
        if "fpr_any_state" in out:
            out["fpr_any_state_or_complete"] = float(np.mean([b["any"] or b["complete_alarm"] for b in benign]))
    return out


METHOD_ORDER = ["leads-original", "leads-sw-cluster", "leads-sw-oof", "isgad-dB-lof5", "isgad-dB-knn1",
                "isgad-dBplus-lof5", "isgad-dBplus-knn1", "isgad-dBplus-min-stage", "isgad-dBplus-raw-min-fixed",
                "isgad-dBplus-raw-min-fixed-grid", "isgad-dBplus-raw-sum-fixed", "isgad-dBplus-raw-sum-fixed-grid"]
LABEL = {"leads-original": "LEADS original (complete graphs)",
         "leads-sw-cluster": "LEADS stage-wise, cluster thresholds",
         "leads-sw-oof": "LEADS stage-wise, out-of-fold thresholds",
         "isgad-dB-lof5": "ISGAD d_B, LOF k=5", "isgad-dB-knn1": "ISGAD d_B, kNN k=1",
         "isgad-dBplus-lof5": "ISGAD d_B+, LOF k=5", "isgad-dBplus-knn1": "ISGAD d_B+, kNN k=1",
         "isgad-dBplus-min-stage": "ISGAD min d_B+, stage thresholds",
         "isgad-dBplus-raw-min-fixed": "ISGAD raw min d_B+, fixed threshold",
         "isgad-dBplus-raw-min-fixed-grid": "ISGAD raw min d_B+, fixed threshold, grid stages only",
         "isgad-dBplus-raw-sum-fixed": "ISGAD raw sum d_B+, fixed threshold",
         "isgad-dBplus-raw-sum-fixed-grid": "ISGAD raw sum d_B+, fixed threshold, grid stages only"}


def _finite(x):
    """JSON-safe copy: NaN and infinite floats become None."""
    if isinstance(x, dict):
        return {str(k): _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def cmd_evaluate(a) -> None:
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = read_manifest(work)
    lengths = {int(g): int(n) for g, n in man["lengths"].items()}
    evasion = sorted(int(e) for e in man["evasion"])
    padded = man["padded"]
    ctrl = json.loads((work / "controls.json").read_text()) if (work / "controls.json").exists() else []
    if ctrl and not (work / "leads" / "decisions_C.json").exists():
        raise FileNotFoundError("controls are incomplete: run the controls step")
    man["controls"] = ctrl
    lengths.update({int(c["gid"]): int(c["edges"]) for c in ctrl})
    c1 = [int(c["gid"]) for c in ctrl if c["set"] == "574+benign"]
    test = sorted(set(BENIGN_TEST + [NDSS_BASE] + DRIVEBY + evasion + [p["gid"] for p in padded]
                      + [int(c["gid"]) for c in ctrl]))
    t = time.time()
    im, iinfo = isgad_methods(work, man, test)
    log(f"evaluate: ISGAD detectors in {time.time() - t:.0f} s")
    lm, lchecks = leads_methods(work)
    methods = {**lm, **im}
    names = [m for m in METHOD_ORDER if m in methods]
    start = {g: 0 for g in test}  # edges before the attack starts
    start.update({g: NDSS_PREFIX for g in evasion})
    start.update({p["gid"]: p["pad"] for p in padded if p["layout"] == "before"})
    start.update({int(c["gid"]): int(c["pad"]) for c in ctrl})
    res = {"protocol": {"seed": SEED, "train": TRAIN, "benign_test": BENIGN_TEST, "left_out": NDSS_BASE,
                        "evasion_prefix_edges": NDSS_PREFIX, "ks": list(KS), "alpha": ALPHA, "folds": FOLDS,
                        "per_doubling": PER_DOUBLING, "m_prototypes": M_PROTOTYPES, "leads_M": 25,
                        "attacks": man["attacks"], "padding": man["padding"], "prepare_checks": man.get("checks")},
           "labels": {m: LABEL[m] for m in names}, "isgad": iinfo, "leads_checks": lchecks,
           "isgad_checks": {k: json.loads((work / "isgad" / f"meta_{k}.json").read_text()) for k in KINDS},
           "isgad_control_checks": {k: json.loads((work / "isgad" / f"meta_ctrl_{k}.json").read_text())
                                    for k in KINDS if (work / "isgad" / f"meta_ctrl_{k}.json").exists()},
           "controls": ctrl,
           "A": {}, "B": {}, "per_graph": {}}
    for m in names:
        R = methods[m]
        benign = [graph_view(R[g], 0) for g in BENIGN_TEST]
        A = {"benign": benign_metrics(benign),
             "evasion": set_metrics([graph_view(R[g], NDSS_PREFIX) for g in evasion], benign),
             "driveby": set_metrics([graph_view(R[g], 0) for g in DRIVEBY], benign),
             "control_574": graph_view(R[NDSS_BASE], 0)}
        c574 = R[NDSS_BASE].c_score
        if c574 is not None:
            A["evasion"]["complete_score_above_574"] = float(np.mean([R[g].c_score > c574 for g in evasion]))
        if c1:  # negative control: 574 followed by a benign tail of the size of the drive-by tails
            cv = [graph_view(R[g], NDSS_PREFIX) for g in c1]
            ev = [graph_view(R[g], NDSS_PREFIX) for g in evasion]
            A["control_574_benign"] = set_metrics(cv, benign)
            A["evasion_vs_control"] = vs_control(ev, cv)
        res["A"][m] = A
        B = {}
        for layout in LAYOUTS:
            for k in KS:
                for fam in ("all", "drive-by", "java"):
                    sel = [p for p in padded if p["k"] == k and p["layout"] in (layout, "none")
                           and fam in ("all", p["family"])]
                    v = [graph_view(R[p["gid"]], p["pad"] if layout == "before" else 0) for p in sel]
                    B[f"{layout}|{k}|{fam}"] = set_metrics(v, benign)
        for k in (KS if ctrl else ()):
            cg = [int(c["gid"]) for c in ctrl if c["set"] == "pad+benign" and c["k"] == k]
            cv = [graph_view(R[g], start[g]) for g in cg]
            av = [graph_view(R[p["gid"]], p["pad"]) for p in padded
                  if p["k"] == k and p["layout"] in ("before", "none")]
            B[f"control|{k}"] = set_metrics(cv, benign)
            B[f"before_vs_control|{k}"] = vs_control(av, cv)
        res["B"][m] = B
        res["per_graph"][m] = {str(g): {kk: vv for kk, vv in graph_view(R[g], start[g]).items()
                                        if kk in ("first_attack_q", "any", "attack", "complete_alarm",
                                                  "complete_score", "sticky_attack")}
                               for g in test}
    # raw min_j d_B+ (edit operations) of the complete graphs, per set: where the fixed threshold sits
    raw = methods.get("isgad-dBplus-raw-min-fixed")
    if raw is not None:
        def q5(gs):
            v = np.array([raw[g].c_score for g in gs], float)
            return {"n": int(v.size), "min": float(v.min()), "q25": float(np.quantile(v, 0.25)),
                    "median": float(np.median(v)), "q75": float(np.quantile(v, 0.75)), "max": float(v.max())}

        tv = iinfo["thresholds"]["isgad-dBplus-raw-min-fixed"]["train_values"]
        summ = {"threshold": iinfo["thresholds"]["isgad-dBplus-raw-min-fixed"]["fixed"],
                "train_non_prototype": {"n": len(tv), "min": min(tv.values()),
                                        "median": float(np.median(list(tv.values()))), "max": max(tv.values())},
                "benign_test": q5(BENIGN_TEST), "graph_574": raw[NDSS_BASE].c_score, "evasion": q5(evasion),
                "driveby": q5(DRIVEBY),
                "java_sampled": q5([p["gid"] for p in padded if p["k"] == 0 and p["family"] == "java"])}
        for k in KS:
            summ[f"padded_k{_kstr(k)}"] = q5([p["gid"] for p in padded
                                              if p["k"] == k and p["layout"] in ("before", "none")])
        res["isgad"]["raw_min_summary"] = summ
        # Prop. 5 in the data: every d_B+(G_n, P_j) is non-decreasing along each graph, and a padded graph is never
        # below its attack alone
        traj = load_traj(work / "isgad" / "traj_dBplus.npz")
        if ctrl:
            traj.update(load_traj(work / "isgad" / "traj_ctrl_dBplus.npz"))
        dec = sum(int(np.any(np.diff(traj[g][1], axis=0) < 0)) for g in test)
        att0 = {p["attack"]: p["gid"] for p in padded if p["k"] == 0}
        below = sum(int(raw[p["gid"]].c_score < raw[att0[p["attack"]]].c_score) for p in padded)
        ev_below = sum(int(raw[g].c_score < raw[NDSS_BASE].c_score
                           or raw[g].c_score < raw[int(man["evasion"][str(g)])].c_score) for g in evasion)
        res["isgad"]["dBplus_monotonicity"] = {
            "test_graphs_with_a_decrease_of_some_d_B+": dec, "test_graphs": len(test),
            "padded_graphs_below_their_attack_alone": below, "padded_graphs": len(padded),
            "evasion_graphs_below_574_or_their_drive_by_graph": ev_below}
    (out / "mimicry_results.json").write_text(json.dumps(_finite(res), indent=1))
    log(f"evaluate: wrote {out / 'mimicry_results.json'}")


# =============================================================================================== report ====
VERDICT_START, VERDICT_END = "<!-- verdict:start -->", "<!-- verdict:end -->"


def _f(x, d=2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{d}f}"


def _kstr(k: float) -> str:
    return f"{k:g}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


STAGE_METHODS = ["leads-sw-cluster", "leads-sw-oof", "isgad-dB-lof5", "isgad-dB-knn1", "isgad-dBplus-lof5",
                 "isgad-dBplus-knn1", "isgad-dBplus-min-stage", "isgad-dBplus-raw-min-fixed",
                 "isgad-dBplus-raw-min-fixed-grid", "isgad-dBplus-raw-sum-fixed"]
COMPLETE_METHODS = ["leads-original", "isgad-dB-lof5", "isgad-dB-knn1", "isgad-dBplus-lof5", "isgad-dBplus-knn1",
                    "isgad-dBplus-raw-min-fixed", "isgad-dBplus-raw-sum-fixed"]


def report_tables(res: dict) -> str:
    A, B = res["A"], res["B"]
    names = [m for m in METHOD_ORDER if m in A]
    lab = res["labels"]
    parts = []
    # ---------------------------------------------------------------------------------------- Part A ---
    rows = []
    for m in names:
        a = A[m]
        ev, bn, c = a["evasion"], a["benign"], a["control_574"]
        st = "detected_attack_states" in ev
        rows.append([lab[m],
                     _f(ev.get("detected_attack_states")) if st else "-",
                     _f(ev.get("alarmed_any_state")) if st else "-",
                     _f(ev.get("detected_complete")),
                     _f(ev.get("detected_attack_states_or_complete")),
                     _f(ev.get("delay_median"), 0) if st else "-",
                     ("yes" if c["any"] else "no") if c["evaluated_states"] else "-",
                     "-" if c["complete_alarm"] is None else ("yes" if c["complete_alarm"] else "no"),
                     _f(bn.get("fpr_any_state")), _f(bn.get("fpr_complete")),
                     _f(ev.get("auc_complete"), 3), _f(ev.get("auc_sticky"), 3),
                     _f(ev.get("complete_score_above_574"))])
    parts.append("### Part A: corrected NDSS protocol (100 evasion graphs, 25 benign test graphs)\n\n" + _table(
        ["method", "evasion flagged on a state with attack edges", "evasion flagged at any state",
         "evasion flagged at completion", "evasion flagged on an attack state or at completion",
         "median delay (attack edges)", "574 alone flagged (any state)",
         "574 alone flagged at completion", "benign FPR, any state", "benign FPR at completion",
         "AUC at completion", "AUC sticky", "evasion score > 574 score at completion"], rows))
    if "control_574_benign" in A[names[0]]:
        rows = []
        for m in names:
            c, ev, vs = A[m]["control_574_benign"], A[m]["evasion"], A[m]["evasion_vs_control"]
            st = "detected_attack_states" in c
            rows.append([lab[m], _f(c.get("detected_attack_states")) if st else "-", _f(c.get("detected_complete")),
                         _f(c.get("detected_attack_states_or_complete")),
                         _f(ev.get("detected_attack_states")) if st else "-", _f(ev.get("detected_complete")),
                         _f(vs.get("auc_complete"), 3), _f(vs.get("auc_sticky"), 3)])
        parts.append("Negative control: 25 graphs made of 574 followed by a benign tail (the first edges of benign test "
                     "graph 575 + i, as many as the drive-by tail of evasion graph 1000 + i, fresh vertex ids). A "
                     "method that flags these as often as the evasion graphs does not see the attack.\n\n" + _table(
                         ["method", "574 + benign tail: flagged on a tail state", "flagged at completion",
                          "flagged on a tail state or at completion", "evasion: flagged on an attack state",
                          "evasion: flagged at completion", "AUC evasion vs control at completion",
                          "AUC evasion vs control, sticky"], rows))
    rows = []
    for m in names:
        d = A[m]["driveby"]
        st = "detected_attack_states" in d
        rows.append([lab[m], _f(d.get("detected_attack_states")) if st else "-", _f(d.get("detected_complete")),
                     _f(d.get("delay_median"), 0) if st else "-", _f(d.get("auc_complete"), 3),
                     _f(d.get("auc_sticky"), 3)])
    parts.append("Control: the 100 original drive-by graphs (same models, same 25 benign test graphs).\n\n" + _table(
        ["method", "flagged (any state)", "flagged at completion", "median delay (edges)", "AUC at completion",
         "AUC sticky"], rows))
    # ---------------------------------------------------------------------------------------- Part B ---
    ks = [float(k) for k in res["protocol"]["ks"]]
    for layout, title in (("before", "padding BEFORE the attack (NDSS layout)"), ("after", "padding AFTER the attack")):
        rows = []
        for m in STAGE_METHODS:
            if m not in B:
                continue
            rows.append([lab[m]] + [_f(B[m][f"{layout}|{k}|all"].get("detected_attack_states")) for k in ks]
                        + [_f(A[m]["benign"].get("fpr_any_state"))])
        parts.append(f"### Part B: stage-wise detection (sticky), {title}\n\nFraction of the 100 padded graphs flagged "
                     "on a state that contains attack edges, against k (padding = k x |attack| benign edges); last "
                     "column: benign test graphs flagged at any state.\n\n" +
                     _table(["method"] + [f"k={_kstr(k)}" for k in ks] + ["benign FPR"], rows))
    rows = []
    for m in [x for x in STAGE_METHODS if x in B and "detected_attack_states_or_complete" in B[x]["before|0.0|all"]]:
        rows.append([lab[m]] + [_f(B[m][f"before|{k}|all"].get("detected_attack_states_or_complete")) for k in ks]
                    + [_f(A[m]["benign"].get("fpr_any_state_or_complete"))])
    parts.append("### Part B: stage-wise detection plus the complete-graph model at the end of the graph, BEFORE "
                 "layout\n\nA graph is flagged if a state with attack edges is flagged by the stage-wise detector or "
                 "if its complete graph is flagged by the complete-graph model of the same method; last column: "
                 "benign test graphs flagged by either.\n\n" +
                 _table(["method"] + [f"k={_kstr(k)}" for k in ks] + ["benign FPR"], rows))
    rows = []
    for m in COMPLETE_METHODS:
        if m not in B:
            continue
        rows.append([lab[m]] + [_f(B[m][f"before|{k}|all"].get("detected_complete")) for k in ks]
                    + [_f(A[m]["benign"].get("fpr_complete"))])
    parts.append("### Part B: complete graphs (same graph in both layouts)\n\nFraction of the 100 padded graphs "
                 "flagged when their complete graph is classified by the complete-graph model (LEADS: original "
                 "clusters; ISGAD: static LOF / kNN against the complete training graphs; raw d_B+: fixed threshold); "
                 "last column: benign test graphs flagged at completion.\n\n" +
                 _table(["method"] + [f"k={_kstr(k)}" for k in ks] + ["benign FPR"], rows))
    if f"control|{ks[0]}" in B[names[0]]:
        rows = []
        for m in [x for x in METHOD_ORDER if x in B and not x.endswith("-grid")]:
            r = [lab[m]]
            for k in ks:
                a_, c_ = B[m][f"before|{k}|all"], B[m][f"control|{k}"]
                key = "detected_attack_states" if "detected_attack_states" in a_ else "detected_complete"

                def ev(x):
                    miss = x.get("no_attack_state_evaluated", 0)
                    return f" [{x['n'] - miss}]" if miss else ""

                r.append(f"{_f(a_.get(key))}{ev(a_) if key != 'detected_complete' else ''} / "
                         f"{_f(c_.get(key))}{ev(c_) if key != 'detected_complete' else ''}")
            rows.append(r)
        parts.append("### Part B against negative controls of the same composition (BEFORE layout)\n\nControls: "
                     "round(k x T) padding edges of a held-out CNN graph followed by the first T edges of another benign "
                     "test graph, T = the size of one of 25 of the attack graphs (25 per k; k = 0: the benign prefix "
                     "alone). Per cell: fraction of the 100 padded attack graphs / of the 25 controls flagged on a "
                     "state that contains the attack (resp. the benign tail), sticky; in brackets, the number of graphs "
                     "with at least one such state when some have none (no grid stage between the end of the padding "
                     "and the end of the graph); for the LEADS original detector, flagged at completion.\n\n"
                     + _table(["method"] + [f"k={_kstr(k)}" for k in ks], rows))
        rows = []
        for m in [x for x in COMPLETE_METHODS if x in B]:
            r = [lab[m]]
            for k in ks:
                a_, c_ = B[m][f"before|{k}|all"], B[m][f"control|{k}"]
                r.append(f"{_f(a_.get('detected_complete'))} / {_f(c_.get('detected_complete'))}")
            rows.append(r)
        parts.append("Same, complete graphs classified by the complete-graph model (attack graphs / controls):\n\n"
                     + _table(["method"] + [f"k={_kstr(k)}" for k in ks], rows))
        rows = []
        for m in [x for x in METHOD_ORDER if x in B and not x.endswith("-grid")]:
            r = [lab[m]]
            for k in ks:
                v = B[m][f"before_vs_control|{k}"]
                r.append(f"{_f(v.get('auc_complete'), 3)} / {_f(v.get('auc_sticky'), 3)}")
            rows.append(r)
        parts.append("AUC of the 100 padded attack graphs against the 25 controls of the same k (complete-graph score / "
                     "sticky score over the states that contain the attack or the benign tail):\n\n"
                     + _table(["method"] + [f"k={_kstr(k)}" for k in ks], rows))
    rows = []
    for m in [x for x in METHOD_ORDER if x in B and not x.endswith("-grid")]:
        r = [lab[m]]
        for k in ks:
            c = B[m][f"before|{k}|all"].get("auc_complete")
            sb = B[m][f"before|{k}|all"].get("auc_sticky")
            sa = B[m][f"after|{k}|all"].get("auc_sticky")
            r.append(f"{_f(c, 3)} / {_f(sb, 3)} / {_f(sa, 3)}")
        rows.append(r)
    parts.append("### Part B: AUC against the 25 benign test graphs\n\nPer cell: AUC of the complete-graph score / "
                 "AUC of the sticky score (largest stage margin over the states that contain attack edges; benign "
                 "graphs: over all their states), BEFORE layout / same, AFTER layout. Scores at the tie rule of "
                 "isgad.evaluation.round_scores, ties count 1/2 (tied pairs in the JSON).\n\n" +
                 _table(["method"] + [f"k={_kstr(k)}" for k in ks], rows))
    rows = []
    for m in STAGE_METHODS:
        if m not in B:
            continue
        r = [lab[m]]
        for k in ks:
            v = B[m][f"before|{k}|all"]
            r.append(f"{_f(v.get('alarmed_padding_states'))} ({v.get('no_attack_state_evaluated', '-')})")
        rows.append(r)
    parts.append("### Part B, BEFORE layout: alarms raised on the padding alone\n\nPer cell: fraction of the padded "
                 "graphs flagged on a state made of benign padding only (such an alarm is a false positive on the "
                 "padding source, not a detection), and in parentheses the number of padded graphs with no evaluated "
                 "state that contains attack edges (no grid stage between the start of the attack and the end of "
                 "the graph).\n\n" + _table(["method"] + [f"k={_kstr(k)}" for k in ks], rows))
    rows = []
    for m in ["leads-sw-cluster", "leads-sw-oof", "isgad-dB-lof5", "isgad-dBplus-lof5", "isgad-dBplus-raw-min-fixed"]:
        for fam in ("drive-by", "java"):
            r = [f"{lab[m]}, {fam}"]
            r += [_f(B[m][f"before|{k}|{fam}"].get("detected_attack_states")) for k in ks]
            r += [_f(B[m][f"before|{k}|{fam}"].get("detected_complete")) for k in (ks[0], ks[-1])]
            rows.append(r)
    parts.append("### Part B by attack family (BEFORE layout)\n\nStage-wise detection (sticky) against k for the 50 "
                 "drive-by and the 50 Java graphs; last two columns: detection at completion for k = 0 and k = 8.\n\n" +
                 _table(["method, family"] + [f"k={_kstr(k)}" for k in ks]
                        + [f"complete k={_kstr(ks[0])}", f"complete k={_kstr(ks[-1])}"], rows))
    return "\n\n".join(parts)


def report_figure(res: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ks = [float(k) for k in res["protocol"]["ks"]]
    x = np.arange(len(ks))
    B, A, lab = res["B"], res["A"], res["labels"]
    controls = f"control|{ks[0]}" in B.get("leads-original", {})
    # one colour and marker per method in every panel (reference categorical palette, fixed order)
    style = {"leads-original": ("#2a78d6", "o"), "leads-sw-cluster": ("#eb6834", "s"),
             "isgad-dB-lof5": ("#1baf7a", "D"), "isgad-dBplus-lof5": ("#e87ba4", "v"),
             "isgad-dBplus-raw-min-fixed": ("#6250d6", "P")}
    stage = ["leads-sw-cluster", "isgad-dB-lof5", "isgad-dBplus-lof5", "isgad-dBplus-raw-min-fixed"]
    complete = ["leads-original", "isgad-dB-lof5", "isgad-dBplus-lof5", "isgad-dBplus-raw-min-fixed"]
    panels = [("before", stage, "Padding BEFORE the attack (NDSS layout)\nstage-wise, states with attack edges"),
              ("after", stage, "Padding AFTER the attack\nstage-wise, states with attack edges"),
              ("complete", complete, "Complete graphs (same in both layouts)\ncomplete-graph models")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharey=True)
    for ax, (layout, ms, title) in zip(axes, panels):
        handles = []
        for m in ms:
            if m not in B:
                continue
            key = "detected_complete" if layout == "complete" else "detected_attack_states"
            y = [B[m][f"{'before' if layout == 'complete' else layout}|{k}|all"].get(key) for k in ks]
            fpr = A[m]["benign"].get("fpr_complete" if layout == "complete" else "fpr_any_state")
            c, mk = style[m]
            ax.plot(x, y, color=c, marker=mk, markersize=8, linewidth=2)
            if controls and layout != "after":
                yc = [B[m][f"control|{k}"].get(key) for k in ks]
                ax.plot(x, yc, color=c, marker=mk, markersize=8, linewidth=2, linestyle="--", markerfacecolor="white")
            handles.append(Line2D([], [], color=c, marker=mk, markersize=8, linewidth=2,
                                  label=f"{lab[m]} (benign FPR {fpr:.2f})"))
        if controls and layout != "after":
            handles += [Line2D([], [], color="#52514e", linewidth=2, label="solid: 100 padded attack graphs"),
                        Line2D([], [], color="#52514e", linewidth=2, linestyle="--", marker="o", markersize=7,
                               markerfacecolor="white",
                               label="dashed: 25 benign controls (benign tail instead of the attack)")]
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x, [_kstr(k) for k in ks])
        ax.set_xlabel("padding k (benign edges = k x |attack|)")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    axes[0].set_ylabel("fraction of graphs flagged")
    fig.suptitle("Dilution of 50 drive-by + 50 Java attacks by benign CNN edges (training CNN 500-573, seed 23)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def cmd_report(a) -> None:
    out = Path(a.out)
    res = json.loads((out / "mimicry_results.json").read_text())
    md = out / "MIMICRY.md"
    verdict = f"{VERDICT_START}\n_(verdict not written yet)_\n{VERDICT_END}"
    if md.exists():
        old = md.read_text()
        if VERDICT_START in old and VERDICT_END in old:
            verdict = old[old.index(VERDICT_START):old.index(VERDICT_END) + len(VERDICT_END)]
    pred = (out / "PREDICTIONS.md").read_text() if (out / "PREDICTIONS.md").exists() else ""
    pred = pred.replace("\n## ", "\n### ").replace("# Mimicry / dilution: predictions written before any measurement",
                                                    "## Predictions (written before the runs)")
    p = res["protocol"]
    th = res["isgad"]["thresholds"]
    lc = res["leads_checks"]
    ic = res["isgad_checks"]
    raw = th.get("isgad-dBplus-raw-min-fixed", {})
    checks = [
        f"* LEADS: the {len(lc)} runs share their prototypes, training vectors and complete-graph model; per-stage "
        "decisions recomputed with LEADS's code vs `leads-core detect`: first-alarm mismatches "
        + ", ".join(f"{k} {v['first_alarm_mismatches']}" for k, v in lc.items() if "first_alarm_mismatches" in v)
        + "; complete test vectors max |diff| "
        + ", ".join(f"{v['complete_vectors_max_abs_diff']:.1e}" for v in lc.values() if "complete_vectors_max_abs_diff" in v)
        + "; original detector, complete-graph decisions vs end of stream mismatches "
        + ", ".join(f"{k} {v['complete_decision_mismatches']}" for k, v in lc.items() if "complete_decision_mismatches" in v)
        + "; edge counts of every test graph equal to the manifest: "
        + ", ".join(f"{v['edge_counts_match']}/{v['test_graphs']}" for v in lc.values()) + ".",
        "* ISGAD: engine states cloned at the end of shared prefixes, checked against runs from scratch, BEFORE "
        "padding states equal to the states of the source graph, same complete graph in both layouts: "
        + "; ".join(f"{k}: {v['checks']}" for k, v in ic.items()) + ".",
        "* Controls: ISGAD trajectories from clones checked against runs from scratch: "
        + "; ".join(f"{k}: {v['checks']}" for k, v in res.get("isgad_control_checks", {}).items())
        + "; LEADS control runs: " + ", ".join(f"{k} {v}" for k, v in lc.items() if k.startswith("C_")) + ".",
        "* d_B+ monotonicity (Prop. 5) in the data: " + json.dumps(res["isgad"].get("dBplus_monotonicity")) + ".",
        f"* ISGAD prototypes (CNN 500-573): {res['isgad']['prototypes']}; reference graphs: "
        f"{len(res['isgad']['reference_graphs'])} (prototypes left out). Raw min d_B+ threshold: {raw.get('fixed')} "
        "edit operations (largest value of the complete non-prototype training graphs).",
    ]
    text = f"""# Mimicry and dilution: ISGAD vs LEADS on the LEADS protocol

Generated by `scripts/run_mimicry_leads.py` (`evaluate`, `report`); every number below is read from
`mimicry_results.json` (exact values there; rates of 100 / 50 / 25 graphs are exact with 2 decimals, AUCs shown with
3). The verdict section is written by hand and kept when the tables are regenerated.

## Protocol

* **Training**: benign CNN graphs 500-573 (74 graphs). Graph 574 (the benign part of every NDSS evasion graph) is
  left out of training, prototypes, reference sets and thresholds, and out of the test set; it is scored alone as a
  control. Seed {p['seed']}.
* **Part A**: test = CNN 575-599 (25 benign) + the 100 NDSS evasion graphs (each = the 716,176 edges of 574 followed
  by one drive-by graph, checked edge by edge); control run with the 100 original drive-by graphs.
* **Part B**: 50 drive-by + 50 Java attack graphs (seeded choice: {p['attacks']}), padded with round(k |A|) benign
  edges, k in {p['ks']}: the first edges of a held-out CNN graph (575-599, long enough for k = 8, round-robin), fresh
  vertex ids except the system vertices 0-3 shared by every StreamSpot graph (the NDSS StreamSpot evasion graphs
  are composed the same way: plain concatenation, the two parts share only vertices 0-3, no added edge). Layouts:
  BEFORE (NDSS) and AFTER; the complete graph is the same in both.
* **Negative controls** (same composition, benign tail instead of the attack, fresh vertex ids): Part A, 574
  followed by the first edges of benign test graph 575 + i (as many as the drive-by tail of evasion graph 1000 + i);
  Part B, for every k, round(k T) padding edges of a held-out CNN graph followed by the first T edges of another
  benign test graph, T = the size of one of 25 of the attack graphs (25 per k). They separate what a method sees of
  the attack from what it sees of the composition (a second browser session appended, a graph larger than every
  training graph).
* **LEADS** (M = 25) through `leads run` with configurations extending `configs/streamspot.yaml` /
  `configs/streamspot_stagewise.yaml` of LEADS and a fixed split file (P = 50, snapshots every 10,000 edges):
  original detector, stage-wise with per-cluster thresholds, stage-wise with out-of-fold thresholds.
* **ISGAD** (m = {p['m_prototypes']} prototype graphs, SPS-C on CNN 500-573): d_B features (`both`) and d_B+
  features (`plus`) with stage-wise LOF k = 5 / kNN k = 1 (out-of-fold thresholds, alpha = {p['alpha']}, 5 folds,
  prototypes out of every reference set, tie rule) and the same detectors on complete graphs; min_j d_B+ with stage
  thresholds (`value`); raw min_j d_B+ in edit operations with one fixed threshold and a sticky alarm (also the sum
  over prototypes, and both evaluated at the grid stages only).
* **Decisions**. Stage-wise detectors classify a graph when its number of edges reaches a grid stage
  q = round(2^(i/4)) (LEADS and ISGAD alike); an alarm is sticky. "On a state with attack edges": a stage q larger
  than the number of padding edges before the attack (716,176 for the evasion graphs). Raw d_B+ is monotone, so
  its sticky alarm is checked at every recorded state including the complete graph ("grid stages only" restricts it
  to the states the stage-wise detectors see). "At completion": the complete graph classified by the complete-graph
  model (LEADS original clusters; ISGAD static LOF / kNN against the complete training graphs). The LEADS original
  detector flags every graph at its first edge in the stream (partial graphs are far from the clusters of complete
  graphs), so only its complete-graph decisions are reported. Delay: edges of the attack seen at the first alarm.
  Sticky score: largest margin over the states with attack edges (LEADS: distance / threshold; ISGAD: score -
  stage threshold; raw d_B+: the value).

{pred}

## Results

{report_tables(res)}

## Checks

{chr(10).join(checks)}

## Verdict and caveats

{verdict}
"""
    md.write_text(text)
    report_figure(res, out / "mimicry_dilution.png")
    log(f"report: wrote {md} and {out / 'mimicry_dilution.png'}")


# ================================================================================================= main ====
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "isgad", "leads", "controls", "evaluate", "report", "all"])
    ap.add_argument("--work", default=str(ROOT / "results" / "leads_protocol" / "mimicry" / "work"),
                    help="intermediate files (TSV edge files of several GB, LEADS runs, trajectories)")
    ap.add_argument("--out", default=str(ROOT / "results" / "leads_protocol" / "mimicry"))
    ap.add_argument("--workers", type=int, default=3, help="processes of the ISGAD engine")
    a = ap.parse_args()
    steps = ["prepare", "isgad", "leads", "controls", "evaluate", "report"] if a.step == "all" else [a.step]
    for step in steps:
        globals()[f"cmd_{step}"](a)


if __name__ == "__main__":
    main()
