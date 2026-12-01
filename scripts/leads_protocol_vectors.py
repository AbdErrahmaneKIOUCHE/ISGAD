"""ISGAD's per-stage vectors on the protocol of LEADS (StreamSpot, 4 sub-datasets x 3 training rates).

LEADS (Kiouche et al., Pattern Recognition 2021) is evaluated on StreamSpot with the training graphs of its paper
(``data/splits/streamspot/train_<tau>.txt`` of the LEADS repository, restricted to the benign activities of the
sub-dataset), seed 23, groups of 50 graphs and snapshots every 10,000 edges. This script computes, for every setting
(sub-dataset ALL / GFC / YDC / YDG x tau = 25 / 50 / 75 %), the states of every graph of the setting (its training
graphs and its test graphs: the benign hold-out of the sub-dataset and the 200 attack graphs) after its first q
edges, for every stage q < |E_G| of ``leads.stages.stages(max_len, 4)`` (q_i = round(2^(i/4))) and q = |E_G|, and
writes them in the shared vector format read by the evaluation of the two methods on LEADS's protocol:

    <out>/<rep>/<SUBSET>_tau<25|50|75>.npz
      gids (G,) ascending, lengths (G,) (edges of the graph = lines of the TSV), ptr (G + 1,) (rows of graph gids[i]
      are ptr[i]:ptr[i + 1]), q (R,), X (R, d), train_gids, prototype_gids, feature_names (d,), meta (JSON)

Representations (m = 10 prototype graphs, the ISGAD defaults):

* ``isgad-dB``: the d_B representation of ISGAD's main results (``ged-m10``, view ``both`` = ``GEDFeatures(kind=
  "both")``): d_B(G, P_j) / (|V_G| + |E_G| + |V_Pj| + |E_Pj|) for j = 1..m, then the size residuals
  (d_B(G, P_j) - ||V_G| - |V_Pj|| - ||E_G| - |E_Pj||) / (|V_G| + |E_G|);
* ``isgad-dBplus``: the one-sided (containment) distance d_B+ (``GEDFeatures(kind="plus")``): log1p(min_j d_B+),
  then log1p(d_B+(G, P_j)) for j = 1..m (edit operations);
* ``isgad-raw``: |V_G|, |E_G|, d_B(G, P_j) for j = 1..m, d_B+(G, P_j) for j = 1..m (edit operations; the sizes of the
  prototypes are in the meta data), for derived variants.

The features are produced by ``GEDFeatures.from_raw`` itself on the exact engine values (half units). The prototypes
are selected by ``isgad.embed.select_prototypes`` (class-wise spanning selection on the complete benign training
graphs, m divided among the activities of the sub-dataset; deterministic) on the activity groups of
``isgad.experiment.prepare``. The settings share most of their training graphs, so the d_B values between complete
training graphs that the selection needs are computed once (POT, in parallel) and served to ``select_prototypes``
from a cache; the selection code itself runs unchanged (``--verify-selection`` reruns it without the cache).
Every graph is then streamed through ``StreamGED`` (d_B) and ``StreamGED(onesided=True)`` (d_B+) against the
prototypes of the setting (engine seed 0, as ``GEDFeatures``); one task per (setting, model, graph), longest graphs
first, the settings with tau = 75 % first. Every task writes its trajectory to the work directory (a crash loses
only the running tasks; a rerun skips the finished ones) and checks the optimality certificate of the engine at the
end of the graph.

Checks (``--phases check``, written to <out>/isgad_checks.json): per-graph numbers of edges equal to the lines of the
TSV (counted independently) and to the lengths of LEADS's runs when given (``--leads-runs``); training / test graphs
equal to those of LEADS's runs; on a random sample of states, the engine values equal a from-scratch recomputation
(``isgad.branches.d_branch``, POT) for every prototype; every prototype has d_B = 0 to itself at its full length and
d_B+ = 0 at every stage; d_B+ <= d_B and d_B+ non-decreasing along q; the values of a (graph, prototype) pair shared
by several settings are identical; |E| of every state equals q.

    PYTHONPATH=src python scripts/leads_protocol_vectors.py --workers 9 \
        --leads-root ../leads-master --out results/leads_protocol/vectors --work results/leads_protocol/work
"""

from __future__ import annotations

import os

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import isgad  # noqa: E402
import isgad.embed as embed  # noqa: E402
from isgad.branches import class_histogram, d_branch  # noqa: E402
from isgad.data import load_edges, streamspot  # noqa: E402
from isgad.embed import bank_of, graph_classes  # noqa: E402
from isgad.engine import StreamGED  # noqa: E402
from isgad.features import GEDFeatures  # noqa: E402

SUBSETS = ["ALL", "GFC", "YDC", "YDG"]
TAUS = [75, 50, 25]  # processing order: tau = 75 % first
SEED = 23
M = 10
PER_DOUBLING = 4
ENGINE_SEED = 0  # GEDFeatures streams with the default engine seed (hash keys only; the values are exact)
MODELS = {"dB": False, "dBplus": True}  # model -> onesided
REPS = ("isgad-dB", "isgad-dBplus", "isgad-raw")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def key_of(subset: str, tau: int) -> str:
    return f"{subset}_tau{tau}"


# ------------------------------------------------------------------------------------------- settings ---
def leads_settings(leads_root: Path, subsets: Sequence[str], taus: Sequence[int]) -> Dict[str, dict]:
    """Training and test graphs of every setting, from LEADS's own code (config, Dataset, make_split)."""
    from leads.config import Dataset as LDataset, load_config
    from leads.splits import make_split as leads_split

    cfg = load_config(str(leads_root / "configs" / "streamspot.yaml"))
    base = Path(cfg["_config_dir"]) if cfg.get("_config_dir") else None
    lds = LDataset(cfg, base)
    if int(cfg["experiment"]["seed"]) != SEED:
        raise RuntimeError(f"LEADS's configuration has seed {cfg['experiment']['seed']}, expected {SEED}")
    # the paper split file, resolved against the LEADS repository (leads.config.resolve_path would try the working
    # directory first)
    split_file = str(leads_root.resolve() / cfg["experiment"]["split_file"])
    ids = streamspot()
    # the activities of LEADS and ISGAD are the same (name, graphs, attack flag)
    lc = {c.name: (tuple(c.gids), bool(c.attack)) for c in lds.classes}
    ic = {c.name: (tuple(c.gids), bool(c.attack)) for c in ids.classes}
    if lc != ic:
        raise RuntimeError("the activities of LEADS and ISGAD differ")
    out = {}
    for tau in taus:
        for subset in subsets:
            sp = leads_split(lds, subset, tau / 100.0, SEED, split_file, base)
            train = sorted(int(g) for g, _ in sp.train)
            test = sorted(int(g) for g in sp.test)
            # activity groups exactly as isgad.experiment.prepare builds them (train ascending)
            groups = {c.name: [g for g in train if g in set(c.gids)] for c in ids.benign_classes(subset)}
            out[key_of(subset, tau)] = dict(subset=subset, tau=tau, train=train, test=test,
                                            attack=sorted(int(g) for g in sp.attack),
                                            gids=sorted(set(train) | set(test)), groups=groups,
                                            split_file=str(cfg["experiment"]["split_file"]))
    return out


def stage_record(L: int, grid: np.ndarray) -> np.ndarray:
    """Every stage q < L of the grid, then L."""
    return np.concatenate([grid[grid < L], [L]]).astype(np.int64)


# ----------------------------------------------------------------------------------- prototype selection ---
_P: dict = {}


def _hist_work(g):
    t = time.process_time()
    h = graph_classes(_P["es"], g)
    return g, h, time.process_time() - t


def _pair_work(pair):
    a, b = pair
    t = time.process_time()
    d = d_branch(_P["H"][a], _P["H"][b])
    return a, b, int(d), time.process_time() - t


def class_histograms(es, gids: Sequence[int], workers: int) -> Tuple[dict, dict]:
    _P["es"] = es
    H, cpu = {}, {}
    with mp.get_context("fork").Pool(workers) as pool:
        for g, h, s in pool.imap_unordered(_hist_work, sorted(gids, key=lambda g: -es.num_edges(g)), chunksize=1):
            H[g], cpu[g] = h, s
    return H, cpu


def pair_distances(es, H: dict, pairs: Sequence[Tuple[int, int]], cache: Path, workers: int) -> dict:
    """d_B (half units) between complete graphs, cached in a TSV (a, b, d_half, cpu seconds) that grows as the
    pairs are solved (a rerun solves only the missing pairs). {(a, b): (d_half, cpu_s)} with a < b."""
    D: dict = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            if line and not line.startswith("#"):
                a, b, d, s = line.split("\t")
                D[(int(a), int(b))] = (int(d), float(s))
    todo = sorted({p for p in pairs if p not in D}, key=lambda p: -(es.num_edges(p[0]) + es.num_edges(p[1])))
    log(f"[select] {len(set(pairs))} pairs of complete training graphs, {len(todo)} to solve (POT)")
    if todo:
        _P["H"] = H
        t0 = time.perf_counter()
        new = not cache.exists()
        with open(cache, "a") as fh, mp.get_context("fork").Pool(workers) as pool:
            if new:
                fh.write("# a\tb\td_B (half units)\tcpu seconds\n")
            for i, (a, b, d, s) in enumerate(pool.imap_unordered(_pair_work, todo, chunksize=2)):
                D[(a, b)] = (d, s)
                fh.write(f"{a}\t{b}\t{d}\t{s:.6f}\n")
                if (i + 1) % 500 == 0:
                    fh.flush()
                    log(f"[select] {i + 1}/{len(todo)} pairs, {time.perf_counter() - t0:.0f} s")
    return D


def select_cached(es, groups: Dict[str, List[int]], m: int, H: dict, D: dict) -> Tuple[List[int], dict]:
    """isgad.embed.select_prototypes, with its d_B evaluations served from D and its class histograms from H."""
    gid_of = {}
    used: Dict[Tuple[int, int], float] = {}

    def gc(es_, g, n=None):
        if n is not None:
            raise RuntimeError("select_prototypes asked for a prefix")
        h = H[int(g)]
        gid_of[id(h)] = int(g)
        return h

    def pw(hists, pairs, workers=None):
        gs = [gid_of[id(h)] for h in hists]
        out = []
        for i, j in pairs:
            a, b = gs[i], gs[j]
            k = (a, b) if a < b else (b, a)  # d_B is symmetric
            d, s = D[k]
            used[k] = s
            out.append(d)
        return np.array(out, dtype=np.int64)

    orig = embed.graph_classes, embed.pairwise_dB
    embed.graph_classes, embed.pairwise_dB = gc, pw
    try:
        protos = embed.select_prototypes(es, {k: list(v) for k, v in groups.items()}, m, workers=1)
    finally:
        embed.graph_classes, embed.pairwise_dB = orig
    return [int(p) for p in protos], {"pairs": len(used), "pair_cpu_s": float(sum(used.values()))}


def selection_phase(es, settings: dict, work: Path, workers: int, verify: Sequence[str]) -> dict:
    path = work / "prototypes.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    verify = [k for k in verify if "verified_without_cache" not in done.get(k, {})]
    if all(k in done for k in settings) and not verify:
        return done
    gids = sorted({g for s in settings.values() for g in s["train"]})
    t = time.perf_counter()
    H, hcpu = class_histograms(es, gids, workers)
    log(f"[select] class histograms of {len(gids)} training graphs in {time.perf_counter() - t:.0f} s")
    pairs = set()
    for s in settings.values():
        for g in s["groups"].values():
            pairs.update((a, b) for i, a in enumerate(g) for b in g[i + 1:])
    D = pair_distances(es, H, sorted(pairs), work / "pairs_dB.tsv", workers)
    for k, s in settings.items():
        t = time.perf_counter()
        protos, info = select_cached(es, s["groups"], M, H, D)
        info["hist_cpu_s"] = float(sum(hcpu[g] for grp in s["groups"].values() for g in grp))
        info["select_s"] = time.perf_counter() - t
        prev = done.get(k, {})
        if prev and prev["prototypes"] != protos:
            raise RuntimeError(f"{k}: prototypes differ from the previous selection")
        done[k] = {"prototypes": protos, "groups": {n: len(g) for n, g in s["groups"].items()}, **info}
        if "verified_without_cache" in prev:
            done[k]["verified_without_cache"] = prev["verified_without_cache"]
        log(f"[select] {k}: prototypes {protos}")
    for k in verify:  # the unchanged selection, without the cache
        s = settings[k]
        t = time.perf_counter()
        direct = embed.select_prototypes(es, {n: list(g) for n, g in s["groups"].items()}, M, workers=workers)
        ok = [int(p) for p in direct] == done[k]["prototypes"]
        done[k]["verified_without_cache"] = {"equal": ok, "prototypes": [int(p) for p in direct],
                                             "seconds": time.perf_counter() - t}
        log(f"[select] {k}: select_prototypes without the cache -> {direct} ({'equal' if ok else 'DIFFERENT'})")
        if not ok:
            raise RuntimeError(f"{k}: the cached selection differs from select_prototypes")
    path.write_text(json.dumps(done, indent=1))
    return done


# ------------------------------------------------------------------------------------------- streaming ---
_W: dict = {}


def _stream_init():
    es = _W["es"]
    bank = next(iter(_W["banks"].values()))
    for one in (False, True):  # compiles the engine once per process
        eng = StreamGED(bank, seed=ENGINE_SEED, onesided=one)
        eng.add_edges(*es.edges(int(es.gids[0]), 1000))


def _stream_work(task):
    key, model, gid, record, path = task
    es, bank = _W["es"], _W["banks"][key]
    eng = StreamGED(bank, seed=ENGINE_SEED, onesided=MODELS[model])
    edges = es.edges(gid, int(record[-1]))
    c0, t0 = time.process_time(), time.perf_counter()
    vals, sizes = eng.add_edges(*edges, record_at=record)
    cpu, wall = time.process_time() - c0, time.perf_counter() - t0
    viol = eng.check()  # optimality certificate of the final state (all 0)
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, q=record, values=vals, sizes=sizes, cpu=np.float64(cpu), wall=np.float64(wall),
             check=viol.astype(np.int64), stats=np.array(json.dumps(eng.stats())))
    os.replace(tmp, path)
    return key, model, gid, int(record[-1]), cpu, wall, int(np.abs(viol).max())


def task_path(work: Path, key: str, model: str, gid: int) -> Path:
    return work / "streams" / key / model / f"g{gid}.npz"


def stream_phase(es, settings: dict, protos: dict, work: Path, workers: int, on_setting_done=None) -> None:
    banks = {k: bank_of(es, protos[k]["prototypes"]) for k in settings}
    tasks, remaining = [], {}
    # blocks: ALL tau 75, the other tau-75 settings, then tau 50, tau 25; longest graphs first inside a block
    order = sorted(settings, key=lambda k: (-settings[k]["tau"], settings[k]["subset"] != "ALL"))
    blocks: List[List[str]] = []
    for k in order:
        b = ("ALL75" if k == "ALL_tau75" else str(settings[k]["tau"]))
        if not blocks or blocks[-1][0] != b:
            blocks.append([b])
        blocks[-1].append(k)
    for blk in blocks:
        bt = []
        for k in blk[1:]:
            s = settings[k]
            grid = s["grid"]
            remaining[k] = 0
            for model in MODELS:
                (work / "streams" / k / model).mkdir(parents=True, exist_ok=True)
                for g in s["gids"]:
                    p = task_path(work, k, model, g)
                    if p.exists():
                        continue
                    bt.append((k, model, int(g), stage_record(es.num_edges(g), grid), p))
                    remaining[k] += 1
        bt.sort(key=lambda t: -int(t[3][-1]))
        tasks += bt
    for k in order:
        if remaining.get(k, 0) == 0 and on_setting_done:
            on_setting_done(k)
    if not tasks:
        return
    total = sum(int(t[3][-1]) for t in tasks)
    log(f"[stream] {len(tasks)} tasks ({total:,} edges x model) with {workers} workers")
    _W.update(es=es, banks=banks)
    t0 = time.perf_counter()
    done_e, cpu_sum, bad = 0, 0.0, 0
    with mp.get_context("fork").Pool(workers, initializer=_stream_init) as pool:
        for i, (k, model, g, n, cpu, wall, viol) in enumerate(pool.imap_unordered(_stream_work, tasks, chunksize=1)):
            done_e += n
            cpu_sum += cpu
            if viol:
                bad += 1
                log(f"[stream] WARNING {k} {model} graph {g}: certificate violation {viol}")
            remaining[k] -= 1
            if (i + 1) % 200 == 0 or i + 1 == len(tasks):
                el = time.perf_counter() - t0
                log(f"[stream] {i + 1}/{len(tasks)} tasks, {done_e / 1e6:.1f}M/{total / 1e6:.1f}M edges, "
                    f"{el:.0f} s, engine {done_e / max(cpu_sum, 1e-9):.0f} edges/s/core, "
                    f"ETA {el * (total - done_e) / max(done_e, 1):.0f} s")
            if remaining[k] == 0 and on_setting_done:
                on_setting_done(k)
    log(f"[stream] done in {time.perf_counter() - t0:.0f} s, {cpu_sum:.0f} CPU s, {bad} certificate violations")


# ------------------------------------------------------------------------------------------- assembly ---
def load_traj(work: Path, key: str, model: str, gid: int) -> dict:
    with np.load(task_path(work, key, model, gid)) as z:
        return {k: z[k] for k in z.files}


def git_state() -> dict:
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": head, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def assemble(es, key: str, s: dict, protos: dict, work: Path, out: Path) -> dict:
    """Writes the three vector files of a setting from the trajectories of the work directory."""
    P = protos[key]["prototypes"]
    bank = bank_of(es, P)
    gids = np.array(s["gids"], dtype=np.int64)
    lengths = np.array([es.num_edges(g) for g in gids], dtype=np.int64)
    qs, raw, cpu, wall, nE = [], {m: [] for m in MODELS}, {m: 0.0 for m in MODELS}, {m: 0.0 for m in MODELS}, 0
    sizes_all = []
    for g, L in zip(gids, lengths):
        rec = stage_record(int(L), s["grid"])
        tr = {m: load_traj(work, key, m, int(g)) for m in MODELS}
        for m in MODELS:
            if not np.array_equal(tr[m]["q"], rec):
                raise RuntimeError(f"{key} {m} graph {g}: record points differ")
            if np.abs(tr[m]["check"]).max() != 0:
                raise RuntimeError(f"{key} {m} graph {g}: optimality certificate violated")
            raw[m].append(tr[m]["values"])
            cpu[m] += float(tr[m]["cpu"])
            wall[m] += float(tr[m]["wall"])
        if not np.array_equal(tr["dB"]["sizes"], tr["dBplus"]["sizes"]):
            raise RuntimeError(f"{key} graph {g}: the sizes of the two engines differ")
        if not np.array_equal(tr["dB"]["sizes"][:, 1], rec):
            raise RuntimeError(f"{key} graph {g}: |E| of a state differs from q")
        qs.append(rec)
        sizes_all.append(tr["dB"]["sizes"])
        nE += int(L)
    ptr = np.concatenate([[0], np.cumsum([r.size for r in qs])]).astype(np.int64)
    q = np.concatenate(qs)
    sizes = np.vstack(sizes_all)
    V = {m: np.vstack(raw[m]) for m in MODELS}  # half units
    fb = GEDFeatures(m=M, kind="both", prototypes=P)
    fb.bank = bank
    fp = GEDFeatures(m=M, kind="plus", prototypes=P)
    fp.bank = bank
    X = {"isgad-dB": fb.from_raw(V["dB"], sizes),
         "isgad-dBplus": fp.from_raw(V["dBplus"], sizes),
         "isgad-raw": np.hstack([sizes.astype(np.float64), V["dB"] / 2.0, V["dBplus"] / 2.0])}
    names = {"isgad-dB": [f"dB_norm_P{p}" for p in P] + [f"dB_resid_P{p}" for p in P],
             "isgad-dBplus": ["log1p_min_dBplus"] + [f"log1p_dBplus_P{p}" for p in P],
             "isgad-raw": ["nV", "nE"] + [f"dB_P{p}" for p in P] + [f"dBplus_P{p}" for p in P]}
    columns = {
        "isgad-dB": "GEDFeatures(m=10, kind='both').from_raw (view 'both' of ged-m10, ISGAD's main results): "
                    "dB_norm_Pp = d_B(G, P) / (|V_G| + |E_G| + |V_P| + |E_P|); dB_resid_Pp = (d_B(G, P) - "
                    "||V_G| - |V_P|| - ||E_G| - |E_P||) / max(1, |V_G| + |E_G|)",
        "isgad-dBplus": "GEDFeatures(m=10, kind='plus').from_raw: log1p(min_j d_B+(G, P_j)), then "
                        "log1p(d_B+(G, P_j)) for every prototype (edit operations)",
        "isgad-raw": "nV = |V_G|, nE = |E_G| (= q), dB_Pp = d_B(G, P), dBplus_Pp = d_B+(G, P) in edit operations "
                     "(exact: multiples of 1/2); prototype sizes in meta.prototype_sizes"}
    psizes = {str(p): {"nV": int(bank.nV[j]), "nE": int(bank.nE[j]),
                       "branch_classes": int(bank.offsets[j + 1] - bank.offsets[j])}
              for j, p in enumerate(P)}
    sel = protos[key]
    common = {
        "subset": s["subset"], "tau": s["tau"], "seed": SEED,
        "protocol": {"split": f"LEADS paper split file {s['split_file']} restricted to the benign activities of "
                              f"the sub-dataset (leads.splits.make_split; the seed does not enter the split)",
                     "graphs": "training graphs + test graphs (benign hold-out of the sub-dataset + all 200 attack "
                               "graphs)", "stages": f"leads.stages.stages(max_len={int(s['max_len'])}, 4), every "
                                                    "stage q < |E_G|, then q = |E_G|",
                     "edge_order": "file order of the TSV inside each graph"},
        "parameters": {"m": M, "prototype_selection": "isgad.embed.select_prototypes (class-wise spanning "
                       "selection on the complete benign training graphs, deterministic) on the activity groups of "
                       "isgad.experiment.prepare", "prototypes": P, "prototype_sizes": psizes,
                       "engine": f"isgad.engine.StreamGED (exact dynamic Hungarian), engine seed {ENGINE_SEED}",
                       "activity_groups": sel["groups"]},
        "cpu_seconds": {
            "engine_dB": cpu["dB"], "engine_dBplus": cpu["dBplus"],
            "engine_wall_dB": wall["dB"], "engine_wall_dBplus": wall["dBplus"],
            "edges_streamed_per_model": nE,
            "prototype_selection_pairs": sel["pair_cpu_s"], "prototype_selection_num_pairs": sel["pairs"],
            "prototype_selection_class_histograms": sel["hist_cpu_s"],
            "note": "engine_* = sum over graphs of the process CPU time of StreamGED.add_edges (one process per "
                    "task, NUMBA_NUM_THREADS=1); prototype_selection_pairs = CPU time of the POT solves of the "
                    "d_B values between complete training graphs that the selection of this setting used (solved "
                    "once and shared between settings)"},
        "isgad": {"version": isgad.__version__, "git": git_state()},
        "script": "scripts/leads_protocol_vectors.py",
    }
    info = {}
    for rep in REPS:
        d = out / rep
        d.mkdir(parents=True, exist_ok=True)
        meta = dict(common, rep=rep, columns=columns[rep])
        if rep == "isgad-dB":
            meta["cpu_seconds_rep"] = cpu["dB"]
        elif rep == "isgad-dBplus":
            meta["cpu_seconds_rep"] = cpu["dBplus"]
        else:
            meta["cpu_seconds_rep"] = cpu["dB"] + cpu["dBplus"]
        path = d / f"{s['subset']}_tau{s['tau']}.npz"
        tmp = Path(str(path) + ".tmp.npz")
        np.savez_compressed(tmp, gids=gids, lengths=lengths, ptr=ptr, q=q, X=X[rep],
                            train_gids=np.array(s["train"], dtype=np.int64),
                            prototype_gids=np.array(P, dtype=np.int64),
                            feature_names=np.array(names[rep], dtype=str), meta=np.array(json.dumps(meta)))
        os.replace(tmp, path)
        info[rep] = {"path": str(path), "rows": int(q.size), "dims": int(X[rep].shape[1])}
    log(f"[assemble] {key}: {gids.size} graphs, {q.size} states, engine CPU d_B {cpu['dB']:.0f} s, "
        f"d_B+ {cpu['dBplus']:.0f} s ({nE:,} edges per model)")
    return {"cpu_dB": cpu["dB"], "cpu_dBplus": cpu["dBplus"], "edges": nE, "files": info}


# --------------------------------------------------------------------------------------------- checks ---
def _scratch_work(task):
    key, model, gid, q, P = task
    es, H = _W["es"], _W["H"]
    G = class_histogram(*es.edges(gid, q), es.L)
    vals = [int(d_branch(G, H[p], onesided=MODELS[model])) for p in P]
    return key, model, gid, q, vals, G.num_vertices, G.num_edges


def read_counts(path: Path) -> Dict[int, int]:
    out = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            g, c = line.split("\t")
            out[int(g)] = int(c)
    return out


def count_lines(tsv: Path, work: Path) -> Dict[int, int]:
    """Lines of the TSV per graph id (column 6), counted with awk independently of the parser of isgad.data."""
    path = work / "tsv_line_counts.tsv"
    if not path.exists():
        log("[check] counting the lines of the TSV per graph (awk)")
        cmd = f"LC_ALL=C awk -F'\\t' '{{c[$6]++}} END {{for (g in c) print g \"\\t\" c[g]}}' '{tsv}' | sort -n"
        txt = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True).stdout
        path.write_text(txt)
    return read_counts(path)


def leads_run_lengths(leads_runs: Path, key: str, s: dict) -> dict:
    """Lengths and splits of LEADS's own runs of the setting, when they exist: test graphs from detect_stats.json
    (graph_num_edges), training graphs from the last row (complete graph) of train_prefix_vectors.tsv."""
    out = {"train": {}, "test": {}, "split": {}}
    name = f"streamspot_{s['subset']}_tau{s['tau']}_M25_seed{SEED}"
    for sub in ("original", "stagewise", "stagewise_oof"):
        d = leads_runs / sub / (name + ("_stagewise" if sub != "original" else ""))
        if not d.exists():
            continue
        if (d / "detect_stats.json").exists():
            st = json.loads((d / "detect_stats.json").read_text())
            out["test"].update({int(g): int(n) for g, n in zip(st["gids"], st["graph_num_edges"])})
        if (d / "train_prefix_vectors.tsv").exists() and not out["train"]:
            last = {}
            with open(d / "train_prefix_vectors.tsv") as fh:
                for line in fh:
                    if line.startswith("#"):
                        continue
                    a = line.split("\t", 2)
                    last[int(a[0])] = max(last.get(int(a[0]), 0), int(a[1]))
            out["train"] = last
        if (d / "train_gids.tsv").exists():
            tr = sorted(int(x.split("\t")[0]) for x in (d / "train_gids.tsv").read_text().splitlines()
                        if x and not x.startswith("#"))
            te = sorted(int(x.split()[0]) for x in (d / "test_gids.tsv").read_text().splitlines()
                        if x and not x.startswith("#"))
            out["split"][sub] = {"train_equal": tr == s["train"], "test_equal": te == s["test"]}
    return out


def check_phase(es, settings: dict, protos: dict, work: Path, out: Path, workers: int, tsv: Path,
                leads_runs: Path, sample: int, seed: int) -> dict:
    res: dict = {"settings": {}}
    # 1. numbers of edges
    counts = count_lines(tsv, work)
    mism = [g for g in es.gids if counts.get(int(g)) != es.num_edges(int(g))]
    res["edge_counts"] = {"graphs": int(es.gids.size), "tsv_lines": int(sum(counts.values())),
                          "parsed_edges": int(es.src.size), "mismatches_vs_tsv_lines": len(mism)}
    log(f"[check] edges per graph vs lines of the TSV: {len(mism)} mismatches over {es.gids.size} graphs")
    rng = np.random.default_rng(seed)
    tasks = []
    traj: Dict[Tuple[str, str, int], dict] = {}
    pair_vals: Dict[Tuple[str, int, int], Tuple[str, np.ndarray, np.ndarray]] = {}
    cross = {"pairs_compared": 0, "mismatches": 0}
    for key, s in settings.items():
        P = protos[key]["prototypes"]
        r: dict = {}
        lr = leads_run_lengths(leads_runs, key, s) if leads_runs else {"train": {}, "test": {}, "split": {}}
        r["leads_runs"] = {"split": lr["split"],
                           "test_lengths_compared": len(lr["test"]),
                           "test_length_mismatches": sum(1 for g, n in lr["test"].items() if es.num_edges(g) != n),
                           "train_lengths_compared": len(lr["train"]),
                           "train_length_mismatches": sum(1 for g, n in lr["train"].items()
                                                          if es.num_edges(g) != n),
                           "graphs_without_leads_length": sorted(set(s["gids"]) - set(lr["test"]) - set(lr["train"]))
                           if (lr["test"] or lr["train"]) else None}
        # 2. vector files: shape and content
        files = {}
        for rep in REPS:
            with np.load(out / rep / f"{s['subset']}_tau{s['tau']}.npz") as z:
                files[rep] = {k: z[k] for k in z.files}
        f0 = files["isgad-raw"]
        ok_layout = all(np.array_equal(files[rep][k], f0[k]) for rep in REPS
                        for k in ("gids", "lengths", "ptr", "q", "train_gids", "prototype_gids"))
        r["layout_identical_across_reps"] = bool(ok_layout)
        r["gids"] = int(f0["gids"].size)
        r["rows"] = int(f0["q"].size)
        r["lengths_equal_tsv_lines"] = bool(all(counts[int(g)] == int(n) for g, n in zip(f0["gids"], f0["lengths"])))
        # 3. prototype self-distances, d_B+ <= d_B, d_B+ monotone, |E| = q
        raw = f0["X"]
        dB, dBp = raw[:, 2:2 + M], raw[:, 2 + M:]
        r["nE_equals_q"] = bool(np.array_equal(raw[:, 1], f0["q"].astype(np.float64)))
        r["dBplus_le_dB_violations"] = int(np.sum(dBp > dB))
        ptr = f0["ptr"]
        mono = 0
        for i in range(f0["gids"].size):
            seg = dBp[ptr[i]:ptr[i + 1]]
            mono += int(np.sum(np.diff(seg, axis=0) < 0))
        r["dBplus_decreases"] = mono
        pos = {int(g): i for i, g in enumerate(f0["gids"])}
        selfd = {}
        for j, p in enumerate(P):
            i = pos[p]
            a, b = ptr[i], ptr[i + 1]
            selfd[str(p)] = {"dB_complete": float(dB[b - 1, j]), "dBplus_max_over_stages": float(dBp[a:b, j].max())}
        r["prototype_self_distances"] = selfd
        r["prototype_self_ok"] = all(v["dB_complete"] == 0 and v["dBplus_max_over_stages"] == 0
                                     for v in selfd.values())
        # 4. same (graph, prototype) in several settings -> identical values
        for i, g in enumerate(f0["gids"]):
            a, b = ptr[i], ptr[i + 1]
            for j, p in enumerate(P):
                kk = (int(g), int(p))
                cur = (key, dB[a:b, j], dBp[a:b, j])
                if kk in pair_vals:
                    prev = pair_vals[kk]
                    cross["pairs_compared"] += 1
                    if not (np.array_equal(prev[1], cur[1]) and np.array_equal(prev[2], cur[2])):
                        cross["mismatches"] += 1
                else:
                    pair_vals[kk] = cur
        # 5. sample of states for the from-scratch recomputation
        for model in MODELS:
            rows = rng.choice(f0["q"].size, size=min(sample, f0["q"].size), replace=False)
            last = ptr[1:] - 1
            rows = np.concatenate([rows, rng.choice(last, size=2, replace=False)])  # + 2 complete graphs
            for row in rows:
                i = int(np.searchsorted(ptr, row, side="right") - 1)
                tasks.append((key, model, int(f0["gids"][i]), int(f0["q"][row]), P))
                traj[(key, model, int(f0["gids"][i]), int(f0["q"][row]))] = {
                    "engine": (dB if model == "dB" else dBp)[row].copy(), "nV": raw[row, 0], "nE": raw[row, 1]}
        res["settings"][key] = r
        log(f"[check] {key}: layout ok {ok_layout}, prototypes self ok {r['prototype_self_ok']}, d_B+ > d_B "
            f"{r['dBplus_le_dB_violations']}, d_B+ decreases {mono}, LEADS runs {r['leads_runs']}")
    res["cross_setting"] = cross
    log(f"[check] shared (graph, prototype) pairs: {cross}")
    # 6. from-scratch recomputation of the sample (POT)
    allp = sorted({p for k in settings for p in protos[k]["prototypes"]})
    H = {p: graph_classes(es, p) for p in allp}
    _W.update(es=es, H=H)
    tasks.sort(key=lambda t: -t[3])
    t0 = time.perf_counter()
    n_bad, n_vals, worst, n_size = 0, 0, 0.0, 0
    by_model = {m: {"states": 0, "values": 0, "mismatches": 0} for m in MODELS}
    with mp.get_context("fork").Pool(workers) as pool:
        for key, model, gid, q, vals, nv, ne in pool.imap_unordered(_scratch_work, tasks, chunksize=1):
            ref = np.array(vals, dtype=np.float64) / 2.0
            eng = traj[(key, model, gid, q)]
            diff = np.abs(ref - eng["engine"])
            bad = int(np.sum(diff != 0))
            n_bad += bad
            n_vals += ref.size
            worst = max(worst, float(diff.max()))
            n_size += int(nv != eng["nV"] or ne != eng["nE"])
            by_model[model]["states"] += 1
            by_model[model]["values"] += ref.size
            by_model[model]["mismatches"] += bad
    res["from_scratch"] = {"states": len(tasks), "values": n_vals, "mismatches": n_bad, "max_abs_diff": worst,
                           "size_mismatches": n_size, "by_model": by_model, "max_q": int(max(t[3] for t in tasks)),
                           "seconds": time.perf_counter() - t0,
                           "method": "isgad.branches.d_branch (POT network simplex) on class_histogram of the "
                                     "first q edges, against the complete prototype"}
    log(f"[check] from scratch: {res['from_scratch']}")
    (out / "isgad_checks.json").write_text(json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leads-root", default=str(ROOT.parent / "leads-master"))
    ap.add_argument("--edges", default="data/streamspot-dataset-001.tsv")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--subsets", nargs="+", default=SUBSETS, choices=SUBSETS)
    ap.add_argument("--taus", nargs="+", type=int, default=TAUS, choices=TAUS)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--out", default="results/leads_protocol/vectors")
    ap.add_argument("--work", default="results/leads_protocol/work")
    ap.add_argument("--phases", nargs="+", default=["select", "stream", "assemble", "check"],
                    choices=["select", "stream", "assemble", "check"])
    ap.add_argument("--verify-selection", nargs="*", default=["GFC_tau25"],
                    help="settings whose selection is rerun with select_prototypes without the cache")
    ap.add_argument("--leads-runs", default=None,
                    help="directory with LEADS's runs (original/, stagewise/, stagewise_oof/) for the checks")
    ap.add_argument("--sample", type=int, default=20, help="random states per setting and model (from scratch)")
    ap.add_argument("--check-seed", type=int, default=0)
    a = ap.parse_args()
    os.chdir(ROOT)
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    es = load_edges(Path(a.edges), cache_dir=Path(a.cache), verbose=True)
    settings = leads_settings(Path(a.leads_root), a.subsets, a.taus)
    from leads.stages import stages as leads_stages

    for s in settings.values():
        s["max_len"] = max(es.num_edges(g) for g in s["gids"])
        s["grid"] = leads_stages(s["max_len"], PER_DOUBLING)
        miss = [g for g in s["gids"] if es.num_edges(g) == 0]
        if miss:
            raise RuntimeError(f"graphs without edges: {miss}")
    for k, s in settings.items():
        log(f"[split] {k}: {len(s['train'])} training graphs, {len(s['test']) - len(s['attack'])} benign + "
            f"{len(s['attack'])} attack test graphs, max length {s['max_len']}")
    protos = selection_phase(es, settings, work, a.workers,
                             [k for k in a.verify_selection if k in settings]) if "select" in a.phases else \
        json.loads((work / "prototypes.json").read_text())
    summary_path = out / "isgad_cpu.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    def finish(k):
        if "assemble" in a.phases:
            summary[k] = assemble(es, k, settings[k], protos, work, out)
            summary_path.write_text(json.dumps(summary, indent=1))

    if "stream" in a.phases:
        stream_phase(es, settings, protos, work, a.workers, on_setting_done=finish)
    elif "assemble" in a.phases:
        for k in settings:
            finish(k)
    if "check" in a.phases:
        check_phase(es, settings, protos, work, out, a.workers, Path(a.edges),
                    Path(a.leads_runs) if a.leads_runs else None, a.sample, a.check_seed)


if __name__ == "__main__":
    main()
