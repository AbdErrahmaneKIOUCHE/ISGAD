"""LEADS vectors of the head-to-head on LEADS's StreamSpot protocol (representation 'leads').

For each of the 12 settings of LEADS's protocol (sub-dataset ALL / GFC / YDC / YDG x training rate tau = 25 / 50 /
75 %, training graphs of the paper, seed 23), this script exports the LEADS embedding (M = 25 prototype label
structures) of every graph of the setting -- its training graphs and its test graphs, the 200 attack graphs
included -- after its first q edges (file order), for every stage q = round(2^(i/4)) of `leads.stages.stages` with
q < |E_G|, and for the complete graph (q = |E_G|).

The embedding is the exact one of the seed-23 LEADS run of the setting: the prototypes are that run's
`prototypes.tsv` (selected by SPS-C with seed 23 on its training graphs; the original, stage-wise and out-of-fold
runs of a setting share them, which is checked), and the vectors are computed by LEADS's own C++ engine
(`leads-core prefixes --complete`, the command the stage-wise mode uses for its reference states). The LEADS
repository is only read and run, never modified.

Checks (written to --checks, printed as a table), per setting:

* stages: one row per stage q < |E_G| then one row q = |E_G|, for every graph;
* lengths |E_G|: equal to the number of lines of the TSV of the graph (independent count), to `graph_num_edges` of
  the run's detect_stats.json (test graphs) and to the last stage of train_prefix_vectors.tsv (training graphs);
* training graphs: every (gid, q) row equals the run's train_prefix_vectors.tsv (stage-wise runs, cluster and oof);
* complete test graphs: equal to the run's test_vectors.tsv (vectors of `leads-core detect`, streamed edge by edge
  with the other graphs of their group);
* test-graph prefixes: equal to prefix_vectors.tsv (original, stage-wise and oof runs) where they overlap (every
  stage up to the shortest test graph);
* complete training graphs: compared with train_vectors.tsv (batch embedding of `leads-core train`), for information;
* decisions: the end-of-stream state of every test graph in each run (final_scores.csv: nearest cluster, decision,
  distance written with 6 significant digits) is recomputed from the exported vectors -- the complete graph with
  model.tsv (original detector), the state after quantize(|E_G|) edges with the model of that stage
  (stage_models.tsv, tolerance 1e-9) for the stage-wise detectors.
Differences are reported as maximum absolute differences (0.0 means bit-identical doubles: leads-core writes 17
significant digits).

Output (data contract of results/leads_protocol/vectors): <out>/<SUBSET>_tau<25|50|75>.npz with keys gids, lengths,
ptr, q, X, train_gids, prototype_gids (empty: LEADS's prototypes are label structures, not graphs), feature_names,
meta (JSON).

    PYTHONPATH=src python scripts/leads_protocol_leads_vectors.py \
        --runs <runs>/seed23 --out results/leads_protocol/vectors/leads --work <scratch dir> --jobs 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SUBSETS = ["ALL", "GFC", "YDC", "YDG"]
TAUS = [25, 50, 75]
SEED = 23
M = 25
PER_DOUBLING = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_dirs(runs: Path, subset: str, tau: int) -> Dict[str, Path]:
    name = f"streamspot_{subset}_tau{tau}_M{M}_seed{SEED}"
    return {
        "original": runs / "original" / name,
        "stagewise": runs / "stagewise" / f"{name}_stagewise",
        "stagewise_oof": runs / "stagewise_oof" / f"{name}_stagewise",
    }


def read_gid_column(path: Path) -> List[int]:
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if line:
                out.append(int(line.split()[0]))
    return out


def read_vectors(path: Path) -> Dict[int, np.ndarray]:
    """'<gid> <v_1> ... <v_M>' lines (train_vectors.tsv, test_vectors.tsv)."""
    data = np.loadtxt(path, ndmin=2, comments="#")
    return {int(row[0]): row[1:] for row in data}


def tsv_line_counts(edges: Path, cache: Path) -> Dict[int, int]:
    """Number of lines of every graph of the TSV (independent of leads-core), cached."""
    if cache.exists():
        with open(cache) as fh:
            return {int(k): int(v) for k, v in json.load(fh).items()}
    out = subprocess.run(
        ["awk", "{c[$6]++} END {for (g in c) print g, c[g]}", str(edges)], capture_output=True, text=True, check=True
    ).stdout
    counts = {int(a): int(b) for a, b in (line.split() for line in out.splitlines() if line.strip())}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w") as fh:
        json.dump({str(k): v for k, v in sorted(counts.items())}, fh)
    return counts


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def export_setting(job: dict) -> dict:
    import resource

    sys.path.insert(0, job["leads_root"])
    from leads import __version__ as leads_version
    from leads import clustering as lclustering
    from leads import stages as lstages

    subset, tau = job["subset"], job["tau"]
    runs, out_dir, work = Path(job["runs"]), Path(job["out"]), Path(job["work"])
    core, edges = Path(job["core"]), Path(job["edges"])
    tag = f"{subset}_tau{tau}"
    dirs = run_dirs(runs, subset, tau)
    for d in dirs.values():
        if not (d / "summary.json").exists():
            raise FileNotFoundError(f"{d}: missing or unfinished run")
    report: dict = {"setting": tag, "runs": {k: str(v) for k, v in dirs.items()}}

    # 1. the three runs of the setting share their split and prototypes
    proto = dirs["original"] / "prototypes.tsv"
    proto_bytes = proto.read_bytes()
    for k in ("stagewise", "stagewise_oof"):
        for f in ("prototypes.tsv", "train_gids.tsv", "test_gids.tsv"):
            if (dirs[k] / f).read_bytes() != (dirs["original"] / f).read_bytes():
                raise RuntimeError(f"{tag}: {f} of the {k} run differs from the original run")
    report["same_prototypes_and_split_in_3_runs"] = True
    train = read_gid_column(dirs["original"] / "train_gids.tsv")
    test = read_gid_column(dirs["original"] / "test_gids.tsv")
    if set(train) & set(test):
        raise RuntimeError(f"{tag}: training and test graphs overlap")
    gids = np.array(sorted(set(train) | set(test)), dtype=np.int64)
    attacks = [g for g in test if 300 <= g < 400 or 600 <= g < 700]
    report["graphs"] = {"train": len(train), "test": len(test), "attack": len(attacks), "total": int(gids.size)}

    # 2. leads-core prefixes --complete on every graph, stage grid of the stage-wise mode
    w = work / tag
    w.mkdir(parents=True, exist_ok=True)
    gid_file = w / "gids.txt"
    gid_file.write_text("".join(f"{g}\n" for g in gids.tolist()))
    grid = lstages.stages(lstages.ENGINE_MAX_EDGES, PER_DOUBLING)
    stage_file = lstages.write_stage_file(w / "stages.txt", grid)
    run_grid = np.loadtxt(dirs["stagewise"] / "train_stages.txt", dtype=np.int64, comments="#")
    report["stage_grid_equals_run_train_stages"] = bool(np.array_equal(run_grid, grid))
    vec_file = w / "prefix_vectors_all.tsv"
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(core), "prefixes", "--edges", str(edges), "--gids", str(gid_file), "--prototypes", str(proto),
         "--stages", str(stage_file), "--vectors-out", str(vec_file), "--complete"],
        capture_output=True, text=True,
    )  # fmt: skip
    wall = time.perf_counter() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    if proc.returncode != 0:
        raise RuntimeError(f"{tag}: leads-core prefixes failed: {proc.stderr[-2000:]}")
    cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    report["leads_core_prefixes"] = {"wall_seconds": wall, "cpu_seconds": cpu, "stderr": proc.stderr.strip()}

    t1 = time.perf_counter()
    prefix = lstages.read_prefix_vectors(vec_file)
    missing = [int(g) for g in gids if int(g) not in prefix]
    if missing:
        raise RuntimeError(f"{tag}: no vector for graphs {missing[:10]}")

    # 3. contract arrays
    lengths = np.array([int(prefix[int(g)][0][-1]) for g in gids], dtype=np.int64)
    q_parts, x_parts, ptr = [], [], [0]
    bad_stages = []
    for g, L in zip(gids.tolist(), lengths.tolist()):
        ns, V = prefix[g]
        expected = np.r_[grid[grid < L], L]
        if not np.array_equal(ns, expected):
            bad_stages.append(g)
        q_parts.append(ns.astype(np.int64))
        x_parts.append(V)
        ptr.append(ptr[-1] + ns.size)
    if bad_stages:
        raise RuntimeError(f"{tag}: unexpected stage rows for graphs {bad_stages[:10]}")
    q = np.concatenate(q_parts)
    X = np.vstack(x_parts).astype(np.float64)
    ptr = np.array(ptr, dtype=np.int64)
    if X.shape[1] != M:
        raise RuntimeError(f"{tag}: embedding dimension {X.shape[1]} != {M}")
    report["rows"] = int(q.size)
    row = {g: i for i, g in enumerate(gids.tolist())}

    def state(g: int, n: int) -> np.ndarray:
        i = row[g]
        a, b = ptr[i], ptr[i + 1]
        j = int(np.searchsorted(q[a:b], n))
        if j >= b - a or q[a + j] != n:
            raise KeyError((g, n))
        return X[a + j]

    # 4. lengths
    counts = job["line_counts"]
    len_of = dict(zip(gids.tolist(), lengths.tolist()))
    report["lengths_vs_tsv_lines_mismatches"] = int(sum(len_of[g] != counts.get(g, -1) for g in len_of))
    with open(dirs["original"] / "detect_stats.json") as fh:
        stats = json.load(fh)
    det = dict(zip(stats["gids"], stats["graph_num_edges"]))
    report["lengths_vs_detect_stats_mismatches"] = int(sum(len_of[g] != int(det[g]) for g in test))

    # 5. training graphs vs train_prefix_vectors.tsv (stage-wise runs)
    for k in ("stagewise", "stagewise_oof"):
        ref = lstages.read_prefix_vectors(dirs[k] / "train_prefix_vectors.tsv")
        same_rows = set(ref) == set(train) and all(np.array_equal(ref[g][0], prefix[g][0]) for g in train)
        diff = max(max_abs(ref[g][1], prefix[g][1]) for g in train) if same_rows else float("nan")
        report[f"train_prefix_vectors_{k}"] = {
            "graphs": len(ref),
            "rows": int(sum(ref[g][0].size for g in ref)),
            "same_gids_and_stages": bool(same_rows),
            "max_abs_diff": diff,
            "train_lengths_mismatches": int(sum(int(ref[g][0][-1]) != len_of[g] for g in train if g in ref)),
        }

    # 6. complete test graphs vs test_vectors.tsv (leads-core detect, streamed)
    for k in ("stagewise", "stagewise_oof"):
        ref = read_vectors(dirs[k] / "test_vectors.tsv")
        same = set(ref) == set(test)
        diff = max(max_abs(ref[g], state(g, len_of[g])) for g in test if g in ref)
        report[f"test_vectors_{k}"] = {"graphs": len(ref), "same_gids": bool(same), "max_abs_diff": diff}

    # 7. test-graph prefixes vs prefix_vectors.tsv of the three runs
    for k, d in dirs.items():
        ref = lstages.read_prefix_vectors(d / "prefix_vectors.tsv")
        n_rows, diff, absent = 0, 0.0, 0
        for g, (ns, V) in ref.items():
            for n, v in zip(ns.tolist(), V):
                try:
                    diff = max(diff, max_abs(v, state(g, n)))
                    n_rows += 1
                except KeyError:
                    absent += 1
        report[f"prefix_vectors_{k}"] = {
            "graphs": len(ref), "rows_compared": n_rows, "rows_absent": absent, "max_abs_diff": diff,
            "max_stage": int(max(int(ns[-1]) for ns, _ in ref.values())) if ref else None,
        }  # fmt: skip

    # 8. complete training graphs vs train_vectors.tsv (batch embedding, informational)
    ref = read_vectors(dirs["original"] / "train_vectors.tsv")
    report["train_vectors_batch"] = {
        "graphs": len(ref),
        "max_abs_diff": max(max_abs(ref[g], state(g, len_of[g])) for g in train),
    }

    # 8b. end-of-stream decisions of the three runs recomputed from the exported vectors
    for k, d in dirs.items():
        with open(d / "final_scores.csv") as fh:
            header = fh.readline().strip().split(",")
            recs = [dict(zip(header, line.strip().split(","))) for line in fh if line.strip()]
        if k == "original":
            model, tol = lclustering.ClusterModel.load(d), 0.0
        else:
            st_list, st_index, st_models = lstages.read_stage_models(d / "stage_models.tsv")
            tol = lstages.TOLERANCE
        n_dec = n_cl = 0
        rel = 0.0
        for r in recs:
            g = int(r["gid"])
            if k == "original":
                x, m = state(g, len_of[g]), model
            else:
                qq = int(lstages.quantize(len_of[g], grid))
                x, m = state(g, qq), lstages.model_for_stage(qq, st_list, st_index, st_models)
            dist, cl, an = m.classify(x[None, :], tolerance=tol)
            n_dec += int(bool(an[0]) != bool(int(r["anomaly"])))
            n_cl += int(int(cl[0]) != int(r["cluster"]))
            if float(dist[0]) > 0:
                rel = max(rel, abs(float(dist[0]) - float(r["score"])) / float(dist[0]))
        report[f"final_decisions_{k}"] = {"graphs": len(recs), "decision_mismatches": n_dec,
                                          "cluster_mismatches": n_cl, "max_rel_distance_diff": rel}  # fmt: skip

    # 9. npz of the contract
    meta = {
        "rep": "leads",
        "subset": subset,
        "tau": tau,
        "tau_fraction": tau / 100.0,
        "seed": SEED,
        "parameters": {
            "M": M,
            "embedding": "LEADS label-structure embedding (Kiouche et al., Pattern Recognition 2021), "
            "E_G = (e_1, ..., e_M), e_j = sum_v |LS_v| / (2|E_G|) sim(LS_v, p_j)",
            "prototypes": "the M = 25 prototype label structures (SPS-C, seed 23) of the seed-23 LEADS run of the "
            "setting (prototypes.tsv; identical in its original, stage-wise and oof runs)",
            "prototypes_sha256": hashlib.sha256(proto_bytes).hexdigest(),
            "median_sample": 0,
            "per_doubling": PER_DOUBLING,
            "stages": "leads.stages.stages(2**32, 4) below |E_G|, then |E_G|",
            "group_size": 50,
            "split_file": f"data/splits/streamspot/train_{tau}.txt (LEADS repository), restricted to the subset",
        },
        "source": {
            "leads_root": job["leads_root"],
            "leads_version": leads_version,
            "leads_git_commit": job["leads_commit"],
            "leads_core": str(core),
            "leads_core_version": job["core_version"],
            "command": "leads-core prefixes --complete",
            "runs": {k: str(v) for k, v in dirs.items()},
            "edges": str(edges),
            "edges_sha256": job["edges_sha256"],
        },
        "cpu_seconds": cpu,
        "wall_seconds": wall,
        "postprocess_seconds": time.perf_counter() - t1,
        "attack_gids": "300-399 (drive-by-download), 600-699 (java)",
        "checks": {k: v for k, v in report.items() if k not in ("runs", "leads_core_prefixes")},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}.npz"
    np.savez_compressed(
        path,
        gids=gids,
        lengths=lengths,
        ptr=ptr,
        q=q,
        X=X,
        train_gids=np.array(sorted(train), dtype=np.int64),
        prototype_gids=np.zeros(0, dtype=np.int64),
        feature_names=np.array([f"e_{j + 1}" for j in range(M)]),
        meta=np.array(json.dumps(meta)),
    )
    report["npz"] = str(path)
    report["npz_bytes"] = path.stat().st_size
    if not job["keep_work"]:
        vec_file.unlink()
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--leads-root", default="/home/kiouche/leads-master")
    ap.add_argument("--runs", required=True, help="seed-23 runs of scripts/reproduce_stagewise.sh (original/, ...)")
    ap.add_argument("--out", default="results/leads_protocol/vectors/leads")
    ap.add_argument("--work", required=True, help="scratch directory (gid lists, prefix vectors)")
    ap.add_argument("--checks", default="results/leads_protocol/leads_reference/vector_checks.json")
    ap.add_argument("--subsets", nargs="+", default=SUBSETS)
    ap.add_argument("--taus", nargs="+", type=int, default=TAUS)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--keep-work", action="store_true", help="keep the prefix-vector TSV files")
    args = ap.parse_args()

    root = Path(args.leads_root).resolve()
    core = root / "build" / "leads-core"
    edges = root / "data" / "streamspot-dataset-001.tsv"
    work = Path(args.work).resolve()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True,
                           text=True).stdout.strip()  # fmt: skip
    version = subprocess.run([str(core), "--version"], capture_output=True, text=True).stdout.strip()
    print(f"[leads-vectors] LEADS {root} (commit {commit.stdout.strip()}{', modified' if dirty else ''}), {version}")
    t = time.perf_counter()
    counts = tsv_line_counts(edges, work / "tsv_line_counts.json")
    edges_sha = sha256(edges)
    print(f"[leads-vectors] {len(counts)} graphs in the TSV, {sum(counts.values())} lines, sha256 {edges_sha} "
          f"({time.perf_counter() - t:.0f} s)")

    jobs = [
        dict(subset=s, tau=tau, runs=str(Path(args.runs).resolve()), out=str(Path(args.out).resolve()),
             work=str(work), core=str(core), edges=str(edges), leads_root=str(root),
             leads_commit=commit.stdout.strip() + ("-modified" if dirty else ""), core_version=version,
             line_counts=counts, edges_sha256=edges_sha, keep_work=args.keep_work)  # fmt: skip
        for s in args.subsets
        for tau in args.taus
    ]
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}
    os.environ.update(env)
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        reports = list(pool.map(export_setting, jobs))

    checks = Path(args.checks)
    checks.parent.mkdir(parents=True, exist_ok=True)
    previous = {}
    if checks.exists():
        with open(checks) as fh:
            previous = {r["setting"]: r for r in json.load(fh)}
    previous.update({r["setting"]: r for r in reports})
    with open(checks, "w") as fh:
        json.dump([previous[k] for k in sorted(previous)], fh, indent=2)

    hdr = ("setting", "graphs", "rows", "len!=tsv", "train-prefix", "test-complete", "prefix(orig/sw/oof)",
           "train-batch", "decision/cluster mismatches", "cpu s")  # fmt: skip
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in reports:
        tp = max(r["train_prefix_vectors_stagewise"]["max_abs_diff"], r["train_prefix_vectors_stagewise_oof"]["max_abs_diff"])
        tc = max(r["test_vectors_stagewise"]["max_abs_diff"], r["test_vectors_stagewise_oof"]["max_abs_diff"])
        pv = "/".join(f"{r[f'prefix_vectors_{k}']['rows_compared']}:{r[f'prefix_vectors_{k}']['max_abs_diff']:.1e}"
                      for k in ("original", "stagewise", "stagewise_oof"))  # fmt: skip
        dec = "/".join(f"{r[f'final_decisions_{k}']['decision_mismatches']},{r[f'final_decisions_{k}']['cluster_mismatches']}"
                       for k in ("original", "stagewise", "stagewise_oof"))  # fmt: skip
        print(f"| {r['setting']} | {r['graphs']['total']} | {r['rows']} | {r['lengths_vs_tsv_lines_mismatches']} | "
              f"{tp:.1e} | {tc:.1e} | {pv} | {r['train_vectors_batch']['max_abs_diff']:.1e} | {dec} | "
              f"{r['leads_core_prefixes']['cpu_seconds']:.1f} |")  # fmt: skip
    print(f"[leads-vectors] checks written to {checks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
