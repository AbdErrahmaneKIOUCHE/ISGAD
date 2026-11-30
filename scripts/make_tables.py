"""Markdown tables (mean +- std over seeds) from the JSON files written by run_streamspot.py.

Columns: static metrics on complete graphs; AUC@q = AUC when every test graph is truncated to q edges (stages of
the grid closest to 5k, 10k, 15k, 20k); stream metrics of the replay: mean AUC over snapshots, AUC and FPR before
the first attack graph is complete, fraction of attack graphs detected, delay = per-split median number of edges of
an attack graph seen before its first alarm (mean over splits), fraction of benign graphs alarmed at least once.

    python scripts/make_tables.py results/streamspot --out results/streamspot/RESULTS.md
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

COLUMNS = [
    ("static AUC", lambda r: r["static"]["auc"]),
    ("static FPR", lambda r: r["static"]["fpr"]),
    ("static FNR", lambda r: r["static"]["fnr"]),
    # prefix-matched AUC at the stages of the grid closest to 5k, 10k, 15k and 20k edges
    ("AUC@4.9k", lambda r: r["prefix_auc"].get("5000")),
    ("AUC@9.7k", lambda r: r["prefix_auc"].get("10000")),
    ("AUC@13.8k", lambda r: r["prefix_auc"].get("15000")),
    ("AUC@19.5k", lambda r: r["prefix_auc"].get("20000")),
    ("stream AUC", lambda r: r["stream"]["mean"]["auc"]),
    ("pre-completion AUC", lambda r: r["stream"]["mean_before_first_attack_complete"].get("auc")),
    ("pre-completion FPR", lambda r: r["stream"]["mean_before_first_attack_complete"].get("fpr")),
    ("attacks detected", lambda r: r["stream"]["attack_detected"]),
    ("delay (edges)", lambda r: r["stream"]["detection_delay_edges_median"]),
    ("benign ever alarmed", lambda r: r["stream"]["benign_ever_alarmed"]),
]


def load(directory):
    """{(dataset, subset): {method label: [result per seed]}}"""
    out = defaultdict(lambda: defaultdict(list))
    for f in sorted(glob.glob(str(Path(directory) / "*.json"))):
        m = re.match(r"(.+)_(\w+)_seed(\d+)_(.+)\.json$", Path(f).name)
        if not m:
            continue
        ds, subset, seed, name = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        d = json.load(open(f))
        for det, r in d["detectors"].items():
            label = name if det == name else f"{name}/{det}"
            out[(ds, subset)][label].append((seed, r))
    return out


def fmt(values, digits=3):
    v = np.array([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], dtype=float)
    if v.size == 0:
        return "-"
    if digits == 0:
        return f"{v.mean():,.0f}"
    return f"{v.mean():.{digits}f} ± {v.std():.{digits}f}" if v.size > 1 else f"{v.mean():.{digits}f}"


GROUPS = {"all": [c for c, _ in COLUMNS],
          "static": ["static AUC", "static FPR", "static FNR", "AUC@4.9k", "AUC@9.7k", "AUC@13.8k", "AUC@19.5k"],
          "stream": ["stream AUC", "pre-completion AUC", "pre-completion FPR", "attacks detected",
                     "delay (edges)", "benign ever alarmed"]}


def table(rows, methods=None, columns=COLUMNS, names=None):
    head = "| method | seeds | " + " | ".join(c for c, _ in columns) + " |"
    lines = [head, "|" + "---|" * (len(columns) + 2)]
    for label in (methods or sorted(rows)):
        if label not in rows:
            continue
        shown = (names or {}).get(label, label)
        rs = [r for _, r in rows[label]]
        cells = []
        for c, f in columns:
            vals = []
            for r in rs:
                try:
                    vals.append(f(r))
                except (KeyError, TypeError):
                    vals.append(None)
            cells.append(fmt(vals, 0 if "delay" in c else 3))
        lines.append(f"| {shown} | {len(rs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("--methods", nargs="*", help="labels to show, optionally label=display name")
    ap.add_argument("--columns", default="all", choices=sorted(GROUPS))
    ap.add_argument("--subsets", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    data = load(a.directory)
    methods, names = None, {}
    if a.methods:
        methods = []
        for m in a.methods:
            lab, _, show = m.partition("=")
            methods.append(lab)
            if show:
                names[lab] = show
    cols = [c for c in COLUMNS if c[0] in GROUPS[a.columns]]
    parts = []
    for (ds, subset), rows in sorted(data.items()):
        if a.subsets and subset not in a.subsets:
            continue
        parts.append(f"**{ds} {subset}**\n\n" + table(rows, methods, cols, names) + "\n")
    text = "\n".join(parts)
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
