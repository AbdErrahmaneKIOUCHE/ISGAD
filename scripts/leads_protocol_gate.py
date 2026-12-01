"""Exactness gate of the LEADS-protocol harness (isgad.leadsproto) on LEADS's own vectors.

For every setting (default: ALL tau = 75 % and GFC tau = 25 %) and both stage-wise threshold rules of LEADS
(cluster, oof):

1. runs LEADS itself (``leads run configs/streamspot_stagewise.yaml --subset S --tau T --seed 23 --group-size 50
   [--set stagewise.threshold=oof]``, from the LEADS repository), unless the run directory already exists;
2. embeds every graph of the setting (training and test graphs) with the prototypes of that run after every stage
   q < |E_G| and complete (``leads-core prefixes --complete``), into a vector file of the shared contract;
3. evaluates this vector file with the harness (backend leads-cluster / leads-oof), in two modes:
   * ``exact``: the original model is fitted on the run's ``train_vectors.tsv`` (the batch embedding of the complete
     training graphs that ``leads run`` clusters), every other state from the vector file;
   * ``contract``: everything from the vector file (complete training graphs from the streaming embedding, as any
     vector file of the contract holds them);
4. compares the harness run with the LEADS run: every leaf of summary.json (max abs difference per metric), the
   decisions of every test graph at every snapshot, snapshots.bin / snapshot_stages.bin byte for byte,
   detect_stats.json (except the engine's timings), model.tsv, stage_models.tsv / .json, test_vectors.tsv,
   prefix_vectors.tsv, train_prefix_vectors.tsv, metrics.csv and final_scores.csv.

The exact mode must be identical (0 difference); the contract mode reports the differences caused by the last bits
of the two embeddings of the complete training graphs (also reported).

Usage (from the ISGAD repository, PYTHONPATH=src):

    python scripts/leads_protocol_gate.py --work DIR [--settings ALL:0.75 GFC:0.25] [--workers 2] [--out gate.json]
    python scripts/leads_protocol_gate.py --work DIR --settings ALL:0.75 --modes --parsing --out parsing.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isgad import leadsproto  # noqa: E402

def _edges(run_dir: Path) -> Path:
    import yaml
    from leads.config import Dataset

    return Path(Dataset(yaml.safe_load((run_dir / "config.yaml").read_text())).edges)


def leads_root() -> Path:
    from leads.config import project_root

    return project_root()


def run_leads(runs_dir: Path, subset: str, tau: float, rule: str, workers: int, log: Path) -> Path:
    from leads.config import load_config
    from leads.pipeline import default_run_name

    cfg_path = leads_root() / "configs" / "streamspot_stagewise.yaml"
    over = [f"experiment.subset={subset}", f"experiment.tau={tau}", "experiment.seed=23", "stream.group_size=50"]
    run_dir = runs_dir / rule / default_run_name(load_config(str(cfg_path), over))
    if (run_dir / "summary.json").exists():
        return run_dir
    leads_bin = Path(sys.executable).parent / "leads"
    cmd = [str(leads_bin), "run", "configs/streamspot_stagewise.yaml", "--subset", subset, "--tau", str(tau),
           "--seed", "23", "--group-size", "50", "--quiet", "--set", f"stagewise.workers={workers}",
           "--runs-dir", str(runs_dir / rule)]
    if rule == "oof":
        cmd += ["--set", "stagewise.threshold=oof"]
    with open(log, "a") as fh:
        subprocess.run(cmd, cwd=leads_root(), check=True, stdout=fh, stderr=subprocess.STDOUT)
    return run_dir


def check_parsing(edges: Path, leads_lengths: Dict[int, int], cache_dir: Path) -> Dict[str, Any]:
    """ISGAD's parsing of the StreamSpot file (isgad.data.load_edges) against LEADS's: per-graph edge counts and
    edge order.

    LEADS (core/edge_stream.cpp) splits every line on blanks, skips empty and '#' lines, needs >= 6 fields and keeps
    the edges of a graph in file order. So (1) the file is checked to have 5 tabs per line, no blank or '#' line,
    no '\\r', space or quote, every line parsed into 6 fields; (2) the per-graph edge counts of the file are compared
    with those of leads-core (``leads_lengths``: |E_G| of ``leads-core prefixes --complete``) and with ISGAD's;
    (3) ISGAD's per-graph arrays (src, dst, vertex and edge type names) are compared with an independent parse of
    the file (pandas C reader) in file order within each graph."""
    import pandas as pd

    from isgad.data import load_edges

    t0 = time.perf_counter()
    bad = {"lines": 0, "tabs": 0, "parsed_rows_differ": 0, "empty_type_field": 0, "comment_or_blank": 0,
           "cr_or_space": 0, "quote": 0}
    with open(edges, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 26), b""):
            bad["lines"] += chunk.count(b"\n")
            bad["tabs"] += chunk.count(b"\t")
            bad["cr_or_space"] += chunk.count(b"\r") + chunk.count(b" ")
            bad["quote"] += chunk.count(b'"')
            bad["comment_or_blank"] += chunk.count(b"\n#") + chunk.count(b"\n\n")
    with open(edges, "rb") as fh:
        first = fh.read(1)
    bad["comment_or_blank"] += int(first in (b"#", b"\n"))
    cols = ["src", "src_type", "dst", "dst_type", "e_type", "gid"]
    df = pd.read_csv(edges, sep="\t", header=None, names=cols, engine="c", na_filter=False,
                     dtype={"src": np.int64, "dst": np.int64, "gid": np.int64, "src_type": "category",
                            "dst_type": "category", "e_type": "category"})
    bad["five_tabs_per_line"] = bad["tabs"] == 5 * bad["lines"]
    bad["parsed_rows_differ"] = int(len(df) != bad["lines"])
    for c in ("src_type", "dst_type", "e_type"):
        bad["empty_type_field"] += int((df[c].cat.categories == "").any())
    gid = df["gid"].to_numpy()
    counts = np.bincount(gid)
    es = load_edges(edges, cache_dir=cache_dir)
    g_all = sorted(set(int(g) for g in np.flatnonzero(counts)) | set(leads_lengths) | set(es.gids.tolist()))
    count_rows = [(g, int(counts[g]) if g < counts.size else 0, es.num_edges(g), leads_lengths.get(g)) for g in g_all]
    order = np.argsort(gid, kind="stable")
    same = {"src": bool(np.array_equal(es.src, df["src"].to_numpy()[order])),
            "dst": bool(np.array_equal(es.dst, df["dst"].to_numpy()[order]))}
    for c in ("src_type", "dst_type", "e_type"):
        cat = df[c].cat
        names = np.asarray(cat.categories, dtype=object)
        lab = {s: i for i, s in enumerate(es.labels)}
        to_isgad = np.array([lab.get(str(s), -1) for s in names], dtype=np.int64)
        same[c] = bool(np.array_equal(getattr(es, c), to_isgad[cat.codes.to_numpy()[order]]))
    same["gids"] = bool(np.array_equal(es.gids, np.unique(gid)))
    same["offsets"] = bool(np.array_equal(np.diff(es.offsets), counts[es.gids]))
    leads_ok = [g for g, f, i, l in count_rows if l is not None]
    return {
        "file": str(edges), "file_format": bad,
        "graphs_in_file": int(np.count_nonzero(counts)), "graphs_isgad": int(es.gids.size),
        "graphs_leads": len(leads_lengths),
        "edges_file": int(len(df)), "edges_isgad": int(es.src.size),
        "count_mismatch_file_vs_isgad": [r for r in count_rows if r[1] != r[2]],
        "count_mismatch_isgad_vs_leads": [r for r in count_rows if r[3] is not None and r[2] != r[3]],
        "graphs_compared_with_leads": len(leads_ok),
        "isgad_arrays_equal_file_order": same,
        "seconds": time.perf_counter() - t0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="scratch directory (LEADS runs, vector files, harness runs)")
    ap.add_argument("--leads-runs", help="directory holding cluster/ and oof/ LEADS runs (default: WORK/runs)")
    ap.add_argument("--settings", nargs="+", default=["ALL:0.75", "GFC:0.25"])
    ap.add_argument("--rules", nargs="+", default=["cluster", "oof"])
    ap.add_argument("--modes", nargs="*", default=["exact", "contract"],
                    help="harness modes to compare (none: only the vectors and, with --parsing, the parsing check)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", help="gate report (JSON)")
    ap.add_argument("--parsing", action="store_true",
                    help="also check ISGAD's parsing of StreamSpot against LEADS's (with the ALL setting)")
    ap.add_argument("--cache", default="data/cache", help="ISGAD's edge cache (isgad.data.load_edges)")
    a = ap.parse_args()
    work = Path(a.work)
    runs = Path(a.leads_runs) if a.leads_runs else work / "runs"
    (work / "logs").mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"settings": {}}
    ok = True
    for spec in a.settings:
        subset, tau = spec.split(":")
        tau = float(tau)
        name = f"{subset}_tau{int(round(100 * tau))}"
        entry: Dict[str, Any] = {}
        ref_runs = {rule: run_leads(runs, subset, tau, rule, a.workers, work / "logs" / "leads.log")
                    for rule in a.rules}
        protos = {rule: (r / "prototypes.tsv").read_bytes() for rule, r in ref_runs.items()}
        if len(set(protos.values())) != 1:
            raise RuntimeError(f"{name}: the LEADS runs do not share their prototypes")
        first = ref_runs[a.rules[0]]
        vec = work / "vectors" / "leads" / f"{name}.npz"
        if not vec.exists():
            leadsproto.leads_run_vectors(first, vec)
        entry["vectors"] = str(vec)
        vf = leadsproto.load_vectors(vec)
        entry["embedding_batch_vs_streaming"] = leadsproto.embedding_difference(first / "train_vectors.tsv", vf)
        if subset == "ALL" and a.parsing:
            lengths = {int(g): int(n) for g, n in zip(vf.gids, vf.lengths)}
            report["parsing"] = check_parsing(_edges(first), lengths, Path(a.cache))
            shown = {k: v for k, v in report["parsing"].items() if "mismatch" in k or "equal" in k or "format" in k}
            print(f"[gate] parsing: {json.dumps(shown)}", flush=True)
        for rule in a.rules:
            for mode in a.modes:
                got = work / "harness" / f"{name}_{rule}_{mode}"
                t = time.perf_counter()
                leadsproto.evaluate(vec, f"leads-{rule}", got, subset=subset, tau=tau, seed=23, group_size=50,
                                    workers=a.workers, representation="leads",
                                    original_vectors=ref_runs[rule] / "train_vectors.tsv" if mode == "exact" else None)
                cmp = leadsproto.compare_runs(ref_runs[rule], got)
                cmp["harness_seconds"] = time.perf_counter() - t
                cmp["leads_run"] = str(ref_runs[rule])
                cmp["harness_run"] = str(got)
                entry[f"{rule}/{mode}"] = cmp
                s, d = cmp["summary"], cmp["decisions"]
                print(f"[gate] {name} {rule:7s} {mode:8s}: summary {s['differing_fields']}/{s['fields']} fields "
                      f"differ (max abs {max(s['max_abs_diff_per_metric'].values(), default=0):.3g}), decisions "
                      f"differ {d.get('differing_decisions')}/{d.get('snapshots', 0) * d.get('graphs', 0)}, "
                      f"snapshots.bin identical {cmp['files']['snapshots.bin']}", flush=True)
                if mode == "exact":
                    ok &= s["differing_fields"] == 0 and d.get("differing_decisions") == 0 and \
                        all(v is not False for k, v in cmp["files"].items() if k != "detect_stats.json")
        report["settings"][name] = entry
    report["passed"] = bool(ok) if "exact" in a.modes else None
    print(f"[gate] exact mode identical to LEADS: {report['passed']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=2, default=float))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
