"""LEADS reference results of the head-to-head on LEADS's StreamSpot protocol.

Collects the runs of LEADS's own `scripts/reproduce_stagewise.sh` (12 settings: sub-dataset ALL / GFC / YDC / YDG x
tau = 25 / 50 / 75 %, training graphs of the paper, groups of P = 50 graphs; detectors: original = clusters of
complete graphs, stage-wise with per-cluster thresholds, stage-wise with out-of-fold thresholds), seed 23, and the
stage-wise (per-cluster thresholds) runs of the other seeds, into --out:

    summaries/<detector>/<SUBSET>_tau<T>_seed<S>.json   summary.json of every run
    runs_seed23/<detector>/<SUBSET>_tau<T>/              final_scores.csv, model.json, stage_models.json,
                                                         prototypes.tsv of the seed-23 runs
    tables/table4.{md,json}                              `leads summarize` of the original runs (Table 4 metrics)
    tables/<detector>.{md,json}                          `leads summarize --stream` (detection of partial graphs)
    tables/across_settings.{md,json}                     mean +- std over the 12 settings (README layout)
    tables/seeds_stagewise.{md,json}                     `leads summarize --stream` of the stage-wise runs of
                                                         every seed, and their --aggregate (spread over seeds)
    tables/seeds_stagewise_across_settings.{md,json}     mean over the 12 settings for each seed, spread over seeds
    tables/seeds_stagewise_static.json                   Table-4 metrics (complete graphs) of every seed
    throughput.{md,json}                                 edges/s and peak memory of `leads-core detect`, timings
    readme_check.{md,json}                               every cell of the README tables vs these runs

The runs are made by scripts/leads_protocol_leads_runs.sh (LEADS's reproduce_stagewise.sh + the seed loop).

    python scripts/leads_protocol_leads_reference.py --runs <runs dir> --out results/leads_protocol/leads_reference
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

SUBSETS = ["ALL", "GFC", "YDC", "YDG"]
TAUS = [25, 50, 75]
DETECTORS = ["original", "stagewise", "stagewise_oof"]
TARGETS = ["5000", "10000", "15000", "20000"]


def run_name(subset: str, tau: int, seed: int, detector: str) -> str:
    return f"streamspot_{subset}_tau{tau}_M25_seed{seed}" + ("" if detector == "original" else "_stagewise")


def get(s: Dict[str, Any], *path: str) -> Any:
    for k in path:
        if not isinstance(s, dict) or k not in s:
            return None
        s = s[k]
    return s


def leads_summarize(leads: str, runs: List[Path], out: Path, *flags: str) -> str:
    cmd = [leads, "summarize", *map(str, runs), "--json", str(out.with_suffix(".json")), *flags]
    text = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    out.with_suffix(".md").write_text(text)
    return text


def fmt(x: Optional[float], digits: int = 3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def fmt_int(x: Optional[float]) -> str:
    return "-" if x is None else f"{int(round(x)):,}"


# ---------------------------------------------------------------------------------------------------------------
# README tables


def md_rows(text: str, header_start: str) -> List[List[str]]:
    """Rows (cells stripped) of the first Markdown table whose header line starts with `header_start`."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(header_start):
            rows = []
            for row in lines[i + 2 :]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip().strip("|").split("|")])
            return rows
    raise ValueError(f"table {header_start!r} not found in the README")


def ours_value(cell: str) -> str:
    """'0.983 (0.997)' -> '0.983' (value of this code; the paper's value is in parentheses)."""
    return cell.split("(")[0].strip()


AGG_COLUMNS = [
    ("mean AUC along the stream", lambda s: get(s, "mean_over_stream", "auc"), "f"),
    ("AUC before 1st complete attack", lambda s: get(s, "stream", "mean_before_first_attack_complete", "auc"), "f"),
    ("FPR before 1st complete attack", lambda s: get(s, "stream", "mean_before_first_attack_complete", "fpr"), "f"),
    ("growing benign graphs flagged", lambda s: get(s, "stream", "growing_benign_fpr"), "f"),
    ("benign graphs ever flagged", lambda s: get(s, "stream", "benign_ever_alarmed"), "f"),
    ("attack graphs flagged", lambda s: get(s, "stream", "attacks_detected"), "f"),
    ("median delay (edges)", lambda s: get(s, "stream", "detection_delay_edges_median"), "i"),
] + [(f"AUC@{t}", lambda s, t=t: get(s, "prefix_auc", t), "f") for t in TARGETS]

README_DETECTOR = {
    "LEADS (clusters of complete graphs)": "original",
    "**stage-wise** (per-cluster thresholds)": "stagewise",
    "stage-wise, out-of-fold thresholds": "stagewise_oof",
}


def across_settings(summaries: Dict[str, Dict[str, Dict[str, Any]]], ddof: int) -> Dict[str, Dict[str, Any]]:
    """Mean and std over the 12 settings of every column of the README's aggregate table."""
    out: Dict[str, Dict[str, Any]] = {}
    for det, by_setting in summaries.items():
        row: Dict[str, Any] = {"settings": len(by_setting)}
        for name, value, kind in AGG_COLUMNS:
            v = np.array([value(s) for s in by_setting.values()], dtype=float)
            row[name] = {"mean": float(v.mean()), "std": float(v.std(ddof=ddof)), "min": float(v.min()),
                         "max": float(v.max()), "kind": kind}  # fmt: skip
        out[det] = row
    return out


def agg_cell(cell: Dict[str, Any]) -> str:
    if cell["kind"] == "i":
        return fmt_int(cell["mean"])
    return f"{cell['mean']:.3f} ± {cell['std']:.3f}"


def readme_check(readme: Path, seed23: Dict[str, Dict[str, Dict[str, Any]]], stats: Dict[str, Dict[str, Any]]):
    text = readme.read_text()
    cells: List[Dict[str, Any]] = []

    def add(table: str, row: str, col: str, readme_value: str, value: str, raw: Any = None) -> None:
        cells.append({"table": table, "row": row, "column": col, "readme": readme_value, "ours": value,
                      "match": readme_value == value, "exact": raw})  # fmt: skip

    # Table 4 (end of the stream, original detector)
    for r in md_rows(text, "| sub-dataset | $\\tau$ | test graphs"):
        subset, tau = r[0], int(r[1].rstrip("%"))
        key = f"{subset}_tau{tau}"
        s = seed23["original"][key]
        f = s["final"]
        n_att = int(f["n_attack"])
        add("table4", key, "test graphs", r[2], f"{int(f['n_seen']) - n_att} + {n_att}")
        add("table4", key, "test edges", r[3], f"{f['edges'] / 1e6:.2f} M", int(f["edges"]))
        for col, m in zip(r[4:10], ("bacc", "f1", "ap", "auc", "fpr", "fnr")):
            add("table4", key, m.upper(), ours_value(col), fmt(f[m]), f[m])
    # Table 2, M = 25 row (ALL, tau = 75 %): metrics only (throughput depends on the machine and its load)
    for r in md_rows(text, "| $M$ | BACC"):
        if r[0] == "25":
            f = seed23["original"]["ALL_tau75"]["final"]
            for col, m in zip(r[1:5], ("bacc", "f1", "ap", "auc")):
                add("table2", "M25", m.upper(), ours_value(col), fmt(f[m]), f[m])
            eps = stats["original"]["ALL_tau75"]["edges_per_second"]
            cells.append({"table": "table2", "row": "M25", "column": "edges/s (machine-dependent)", "readme": r[5],
                          "ours": f"{eps / 1e6:.2f} M", "match": None, "exact": eps})  # fmt: skip
    # stage-wise: aggregate table (mean +- std over the 12 settings)
    agg = {d: across_settings(seed23, ddof) for d, ddof in (("ddof0", 0), ("ddof1", 1))}
    for r in md_rows(text, "| detector | settings | mean AUC"):
        det = README_DETECTOR[r[0]]
        add("stagewise_aggregate", det, "settings", r[1], str(agg["ddof0"][det]["settings"]))
        for (name, _, _), col in zip(AGG_COLUMNS, r[2:]):
            c0, c1 = agg["ddof0"][det][name], agg["ddof1"][det][name]
            v0, v1 = agg_cell(c0), agg_cell(c1)
            # the README's "mean ± standard deviation over the 12 settings" is the population std (ddof = 0)
            cells.append({"table": "stagewise_aggregate", "row": det, "column": name, "readme": col,
                          "ours": v0, "match": col == v0, "ours_ddof1": v1, "match_ddof1": col == v1,
                          "exact": {"mean": c0["mean"], "std_ddof0": c0["std"], "std_ddof1": c1["std"]}})  # fmt: skip
    # stage-wise: per setting, original / stage-wise
    per_cols = AGG_COLUMNS[2:7] + [AGG_COLUMNS[8]]
    for r in md_rows(text, "| sub-dataset | τ | FPR before"):
        subset, tau = r[0], int(r[1].rstrip("%"))
        key = f"{subset}_tau{tau}"
        for (name, value, kind), col in zip(per_cols, r[2:]):
            vals = [value(seed23[d][key]) for d in ("original", "stagewise")]
            ours = " / ".join(fmt_int(v) if kind == "i" else fmt(v) for v in vals)
            add("stagewise_per_setting", key, name + " (original / stage-wise)", col, ours, vals)
    return cells, agg


def prose_claims(runs: Path, seed23: Dict[str, Dict[str, Dict[str, Any]]], stats) -> List[Dict[str, str]]:
    """Numbers quoted in the prose of the README's stage-wise section, recomputed (compared by reading)."""
    keys = [f"{s}_tau{t}" for s in SUBSETS for t in TAUS]

    def rng(det: str, f, pct: bool = False, digits: int = 3) -> str:
        v = np.array([f(seed23[det][k]) for k in keys], dtype=float)
        if pct:
            return f"{100 * v.min():.1f}-{100 * v.max():.1f} %"
        return f"{v.min():.{digits}f}-{v.max():.{digits}f}"

    first_alarm = []
    for k in keys:
        s, t = k.split("_tau")
        with open(runs / "seed23" / "stagewise" / run_name(s, int(t), 23, "stagewise") / "final_scores.csv") as fh:
            header = fh.readline().strip().split(",")
            for line in fh:
                r = dict(zip(header, line.strip().split(",")))
                if r["attack"] == "1" and int(r["first_alarm_edges"]) >= 0:
                    first_alarm.append(int(r["first_alarm_edges"]))
    fnr = {d: {k: seed23[d][k]["final"]["fnr"] for k in keys} for d in ("stagewise", "stagewise_oof")}
    cls = [stats["stagewise"][k]["num_classifications"] / stats["stagewise"][k]["num_test_graphs"] for k in keys]
    frac = [get(seed23["stagewise"][k], "stream", "detection_delay_fraction_median") for k in keys]
    eps = {d: [stats[d][k]["edges_per_second"] for k in keys] for d in DETECTORS}
    fit = [stats["stagewise"][k]["timings_seconds"].get("stagewise") for k in keys]
    pre = lambda s: get(s, "stream", "mean_before_first_attack_complete", "fpr")  # noqa: E731
    return [
        {"claim": "original: FPR before the first complete attack", "readme": "99.9-100 %",
         "ours": rng("original", pre, pct=True)},
        {"claim": "original: growing benign graphs flagged", "readme": "36-72 %",
         "ours": rng("original", lambda s: s["stream"]["growing_benign_fpr"], pct=True)},
        {"claim": "original: AUC@9.7k", "readme": "0.21-0.30", "ours": rng("original", lambda s: s["prefix_auc"]["10000"])},
        {"claim": "first complete attack graph (stream position)", "readme": "1.2-1.3 M edges",
         "ours": rng("stagewise", lambda s: s["stream"]["first_attack_complete_at"] / 1e6, digits=3) + " M"},
        {"claim": "stage-wise: mean FPR before the first complete attack", "readme": "0-1.8 %",
         "ours": rng("stagewise", pre, pct=True)},
        {"claim": "stage-wise: growing benign graphs flagged", "readme": "0.7-2.7 %",
         "ours": rng("stagewise", lambda s: s["stream"]["growing_benign_fpr"], pct=True)},
        {"claim": "stage-wise: edges of an attack graph at its first alarm (all attacks, 12 settings)",
         "readme": "1,218 to 23,170", "ours": f"{min(first_alarm):,} to {max(first_alarm):,} ({len(first_alarm)} attacks)"},
        {"claim": "stage-wise: per-setting median delay", "readme": "2,657 to 11,790",
         "ours": rng("stagewise", lambda s: s["stream"]["detection_delay_edges_median"], digits=0)},
        {"claim": "stage-wise: median over the settings of the median delay fraction", "readme": "23 %",
         "ours": f"{100 * float(np.median(frac)):.1f} %"},
        {"claim": "stage-wise: benign graphs flagged at least once", "readme": "14-32 %",
         "ours": rng("stagewise", lambda s: s["stream"]["benign_ever_alarmed"], pct=True)},
        {"claim": "stage-wise: evaluations per graph (mean)", "readme": "57-61",
         "ours": f"{min(cls):.1f}-{max(cls):.1f}"},
        {"claim": "stage-wise: AUC@9.7k", "readme": "0.67-0.81", "ours": rng("stagewise", lambda s: s["prefix_auc"]["10000"])},
        {"claim": "stage-wise: attacks ending below the threshold (final FNR), YDC 25/50 and YDG 75",
         "readme": "41-48 %", "ours": ", ".join(f"{k} {100 * fnr['stagewise'][k]:.1f} %" for k in
                                                 ("YDC_tau25", "YDC_tau50", "YDG_tau75"))},
        {"claim": "stage-wise: final FNR, YDC 75 / the 8 other settings", "readme": "11.5 % / 0-0.5 %",
         "ours": f"{100 * fnr['stagewise']['YDC_tau75']:.1f} % / " + "{:.1f}-{:.1f} %".format(
             *(100 * np.array([[min(v), max(v)] for v in [[fnr['stagewise'][k] for k in keys
               if k not in ("YDC_tau25", "YDC_tau50", "YDG_tau75", "YDC_tau75")]]][0])))},
        {"claim": "oof: settings with final FNR >= 40 % (ALL 25, ALL 75, YDC 25/50/75), range", "readme": "44-50 %",
         "ours": ", ".join(f"{k} {100 * v:.1f} %" for k, v in fnr["stagewise_oof"].items() if v >= 0.4)},
        {"claim": "oof: mean AUC along the stream, YDC 25 / 50", "readme": "0.76-0.77",
         "ours": " / ".join(f"{seed23['stagewise_oof'][k]['mean_over_stream']['auc']:.3f}" for k in ("YDC_tau25", "YDC_tau50"))},
        {"claim": "stage-model fitting time per setting (machine-dependent)", "readme": "11-37 s (16 cores, 4 settings at a time)",
         "ours": f"{min(fit):.0f}-{max(fit):.0f} s (1 worker per setting, 3 settings at a time, shared machine)"},
        {"claim": "streaming throughput, stage-wise vs original (machine-dependent)",
         "readme": "2.2-2.8 M edges/s against 1.7-2.4 M edges/s",
         "ours": f"{min(eps['stagewise']) / 1e6:.2f}-{max(eps['stagewise']) / 1e6:.2f} M edges/s against "
                 f"{min(eps['original']) / 1e6:.2f}-{max(eps['original']) / 1e6:.2f} M edges/s"},
    ]  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True, help="directory holding seed23/{original,stagewise,stagewise_oof} "
                    "and seeds/stagewise (runs of the other seeds)")  # fmt: skip
    ap.add_argument("--out", default="results/leads_protocol/leads_reference")
    ap.add_argument("--leads-root", default="/home/kiouche/leads-master")
    ap.add_argument("--leads", default="leads", help="`leads` command (LEADS's CLI)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[24, 25, 26, 27])
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    for d in ("summaries", "runs_seed23", "tables"):
        (out / d).mkdir(parents=True, exist_ok=True)

    # 1. summaries of every run + per-graph files of the seed-23 runs
    seed23: Dict[str, Dict[str, Dict[str, Any]]] = {d: {} for d in DETECTORS}
    stats: Dict[str, Dict[str, Dict[str, Any]]] = {d: {} for d in DETECTORS}
    missing = []
    for det in DETECTORS:
        (out / "summaries" / det).mkdir(exist_ok=True)
        for subset in SUBSETS:
            for tau in TAUS:
                key = f"{subset}_tau{tau}"
                d = runs / "seed23" / det / run_name(subset, tau, 23, det)
                if not (d / "summary.json").exists():
                    missing.append(str(d))
                    continue
                shutil.copy2(d / "summary.json", out / "summaries" / det / f"{key}_seed23.json")
                with open(d / "summary.json") as fh:
                    seed23[det][key] = json.load(fh)
                dst = out / "runs_seed23" / det / key
                dst.mkdir(parents=True, exist_ok=True)
                for f in ("final_scores.csv", "model.json", "stage_models.json", "prototypes.tsv", "train_gids.tsv",
                          "test_gids.tsv", "config.yaml"):  # fmt: skip
                    if (d / f).exists():
                        shutil.copy2(d / f, dst / f)
                with open(d / "detect_stats.json") as fh:
                    ds = json.load(fh)
                train_stats = json.loads((d / "train_stats.json").read_text()) if (d / "train_stats.json").exists() else {}
                tim = seed23[det][key].get("timings_seconds", {})
                stats[det][key] = {
                    "num_test_graphs": ds["num_test_graphs"],
                    "num_edges": ds["num_edges"],
                    "edges_per_second": ds["edges_per_second"],
                    "stream_seconds": ds["stream_seconds"],
                    "load_seconds": ds["load_seconds"],
                    "max_rss_mb": ds["max_rss_mb"],
                    "num_classifications": ds.get("num_classifications"),
                    "stage_mode": ds.get("stage_mode", False),
                    "num_stage_models": ds.get("num_stage_models"),
                    "train_seconds": train_stats.get("seconds"),
                    "train_max_rss_mb": train_stats.get("max_rss_mb"),
                    "timings_seconds": tim,
                }
    seeds: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for seed in args.seeds:
        for subset in SUBSETS:
            for tau in TAUS:
                key = f"{subset}_tau{tau}"
                d = runs / "seeds" / "stagewise" / run_name(subset, tau, seed, "stagewise")
                if not (d / "summary.json").exists():
                    missing.append(str(d))
                    continue
                shutil.copy2(d / "summary.json", out / "summaries" / "stagewise" / f"{key}_seed{seed}.json")
                with open(d / "summary.json") as fh:
                    seeds.setdefault(seed, {})[key] = json.load(fh)
                with open(d / "detect_stats.json") as fh:
                    ds = json.load(fh)
                seeds[seed][key]["_detect"] = {k: ds[k] for k in ("edges_per_second", "max_rss_mb", "stream_seconds")}

    # 2. tables of LEADS's CLI
    seed23_dirs = {det: [runs / "seed23" / det / run_name(s, t, 23, det) for s in SUBSETS for t in TAUS]
                   for det in DETECTORS}  # fmt: skip
    leads_summarize(args.leads, seed23_dirs["original"], out / "tables" / "table4")
    for det in DETECTORS:
        leads_summarize(args.leads, seed23_dirs[det], out / "tables" / det, "--stream")
    seed_dirs = seed23_dirs["stagewise"] + [
        runs / "seeds" / "stagewise" / run_name(s, t, seed, "stagewise") for seed in args.seeds for s in SUBSETS
        for t in TAUS
    ]  # fmt: skip
    seed_dirs = [d for d in seed_dirs if (d / "summary.json").exists()]
    leads_summarize(args.leads, seed_dirs, out / "tables" / "seeds_stagewise", "--stream")
    leads_summarize(args.leads, seed_dirs, out / "tables" / "seeds_stagewise_aggregate", "--stream", "--aggregate")
    # spread over seeds of the static (Table 4) metrics of the stage-wise runs (complete graphs, original model)
    seed_static = {}
    for key in (f"{s}_tau{t}" for s in SUBSETS for t in TAUS):
        members = [seed23["stagewise"].get(key)] + [seeds.get(sd, {}).get(key) for sd in args.seeds]
        members = [m for m in members if m is not None]
        seed_static[key] = {
            "seeds": [m["experiment"]["seed"] for m in members],
            **{m: {"values": [x["static"][m] for x in members]} for m in ("bacc", "f1", "ap", "auc", "fpr", "fnr")},
        }
        for m in ("bacc", "f1", "ap", "auc", "fpr", "fnr"):
            v = np.array(seed_static[key][m]["values"], dtype=float)
            seed_static[key][m].update(mean=float(v.mean()), std=float(v.std(ddof=1)) if v.size > 1 else 0.0)
    with open(out / "tables" / "seeds_stagewise_static.json", "w") as fh:
        json.dump(seed_static, fh, indent=2)
    # README-style aggregate (mean over the 12 settings) of the stage-wise detector for each seed, and its spread
    per_seed = {23: seed23["stagewise"], **{sd: v for sd, v in seeds.items()}}
    per_seed = {sd: v for sd, v in per_seed.items() if len(v) == 12}
    rows_ps = {sd: {n: float(np.mean([f(x) for x in v.values()])) for n, f, _ in AGG_COLUMNS} for sd, v in per_seed.items()}
    sl = ["| seed | " + " | ".join(n for n, _, _ in AGG_COLUMNS) + " |", "|" + "---|" * (len(AGG_COLUMNS) + 1)]
    for sd, r in rows_ps.items():
        sl.append(f"| {sd} | " + " | ".join(fmt_int(r[n]) if k == "i" else fmt(r[n]) for n, _, k in AGG_COLUMNS) + " |")
    spread = {}
    for n, _, k in AGG_COLUMNS:
        v = np.array([r[n] for r in rows_ps.values()])
        spread[n] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
                     "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}  # fmt: skip
    sl.append(f"| mean ± std ({len(rows_ps)} seeds) | " + " | ".join(
        (f"{spread[n]['mean']:,.0f} ± {spread[n]['std']:,.0f}" if k == "i" else f"{spread[n]['mean']:.3f} ± {spread[n]['std']:.3f}")
        for n, _, k in AGG_COLUMNS) + " |")  # fmt: skip
    (out / "tables" / "seeds_stagewise_across_settings.md").write_text(
        "Stage-wise detection (per-cluster thresholds): mean over the 12 settings for each seed (README layout; "
        "median delay: mean of the per-setting medians), then mean ± sample std (ddof = 1) over the seeds.\n\n"
        + "\n".join(sl) + "\n"
    )
    with open(out / "tables" / "seeds_stagewise_across_settings.json", "w") as fh:
        json.dump({"per_seed": rows_ps, "spread_over_seeds": spread}, fh, indent=2)

    # 3. mean +- std over the 12 settings (README layout), sample std (ddof = 1) and ddof = 0
    complete = {d: v for d, v in seed23.items() if len(v) == 12}
    agg0 = across_settings(complete, 0)
    lines = ["| detector | settings | " + " | ".join(n for n, _, _ in AGG_COLUMNS) + " |",
             "|" + "---|" * (len(AGG_COLUMNS) + 2)]  # fmt: skip
    for det, row in agg0.items():
        lines.append(f"| {det} | {row['settings']} | " + " | ".join(agg_cell(row[n]) for n, _, _ in AGG_COLUMNS) + " |")
    (out / "tables" / "across_settings.md").write_text(
        "Mean ± population standard deviation (ddof = 0, the convention of the LEADS README) over the 12 settings, "
        "seed 23; median delay: mean over the settings of the per-setting median (sample std, ddof = 1, in "
        "across_settings.json).\n\n" + "\n".join(lines) + "\n"
    )
    with open(out / "tables" / "across_settings.json", "w") as fh:
        json.dump({"ddof0": agg0, "ddof1": across_settings(complete, 1)}, fh, indent=2)

    # 4. throughput and memory (leads-core detect: streaming only, single thread; RSS includes the loaded edges)
    tl = ["| detector | setting | test edges | edges/s | stream s | load s | peak RSS (MB) | classifications | "
          "train s | stage models s | detect s (wall, incl. load) |", "|" + "---|" * 11]  # fmt: skip
    for det in DETECTORS:
        for key, r in stats[det].items():
            tim = r["timings_seconds"]
            cells = [det, key, f"{r['num_edges']:,}", f"{r['edges_per_second']:,.0f}", f"{r['stream_seconds']:.2f}",
                     f"{r['load_seconds']:.2f}", f"{r['max_rss_mb']:.0f}", str(r["num_classifications"] or "-"),
                     f"{tim['train']:.1f}" if "train" in tim else "-",
                     f"{tim['stagewise']:.1f}" if "stagewise" in tim else "-",
                     f"{tim['detect']:.1f}" if "detect" in tim else "-"]  # fmt: skip
            tl.append("| " + " | ".join(cells) + " |")
    summary_tp = {}
    for det in DETECTORS:
        eps = np.array([r["edges_per_second"] for r in stats[det].values()])
        rss = np.array([r["max_rss_mb"] for r in stats[det].values()])
        if eps.size:
            summary_tp[det] = {"edges_per_second": {"min": float(eps.min()), "median": float(np.median(eps)),
                                                    "max": float(eps.max())},
                               "max_rss_mb": {"min": float(rss.min()), "max": float(rss.max())}}  # fmt: skip
    (out / "throughput.md").write_text(
        "Throughput and peak memory of `leads-core detect` (streaming only, single thread, edges/s over the whole "
        "test stream; peak RSS includes the test edges loaded in memory, 16 bytes per edge), seed 23, 3 runs at a "
        "time on a 16-core machine shared with other jobs; stage models fitted with 1 worker process "
        "(`--set stagewise.workers=1`, results do not depend on it).\n\n" + "\n".join(tl) + "\n"
    )
    with open(out / "throughput.json", "w") as fh:
        json.dump({"per_run": stats, "summary": summary_tp,
                   "seeds_stagewise": {sd: {k: v["_detect"] for k, v in sv.items()} for sd, sv in seeds.items()}},
                  fh, indent=2)  # fmt: skip

    # 5. README check
    if all(len(v) == 12 for v in seed23.values()):
        cells, _ = readme_check(Path(args.leads_root) / "README.md", seed23, stats)
        with open(out / "readme_check.json", "w") as fh:
            json.dump(cells, fh, indent=2)
        bad = [c for c in cells if c["match"] is False]
        rl = [f"README of {args.leads_root} vs the seed-23 runs: {sum(c['match'] is True for c in cells)} cells "
              f"match, {len(bad)} differ, {sum(c['match'] is None for c in cells)} not compared (machine-dependent).",
              "", "| table | row | column | README | these runs |", "|---|---|---|---|---|"]  # fmt: skip
        rl += [f"| {c['table']} | {c['row']} | {c['column']} | {c['readme']} | {c['ours']} |"
               for c in cells if c["match"] is not True]  # fmt: skip
        claims = prose_claims(runs, seed23, stats)
        with open(out / "readme_claims.json", "w") as fh:
            json.dump(claims, fh, indent=2)
        rl += ["", "Numbers quoted in the prose of the README's stage-wise section, recomputed from these runs:", "",
               "| claim | README | these runs |", "|---|---|---|"]  # fmt: skip
        rl += [f"| {c['claim']} | {c['readme']} | {c['ours']} |" for c in claims]
        (out / "readme_check.md").write_text("\n".join(rl) + "\n")
        print("\n".join(rl))
    if missing:
        print(f"missing runs ({len(missing)}):", *missing, sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
