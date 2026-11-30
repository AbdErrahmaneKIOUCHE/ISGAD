"""Figures of the README: cost of the exact methods along a stream, and prefix-matched AUC curves.

    python scripts/plot_results.py --bench results/bench/bench_incremental.json --streamspot results/streamspot \
           --subset ALL --out docs/
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ["#2a6fdb", "#e5662c", "#2b9348", "#9d4edd", "#d62828", "#6c757d", "#f4a261", "#264653"]


def plot_bench(path: Path, out: Path):
    d = json.load(open(path))
    x = np.array(d["windows"])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    labels = {"vertex/scratch": "vertex level, from scratch (scipy LSAP)",
              "vertex/dynamic": "vertex level, dynamic Hungarian",
              "class/scratch": "branch classes, from scratch (POT)", "class/ISGAD": "branch classes, ISGAD"}
    for c, (name, r) in zip(COLORS, d["methods"].items()):
        y = np.array(r["seconds_per_edge"]) * 1e6
        if name == "class/scratch":
            y = y[1:]  # the first solve includes POT's start-up
            xs = x[1:len(y) + 1]
        else:
            xs = x[: len(y)]
        ax.plot(xs, y, "o-", ms=3, color=c, label=labels.get(name, name))
    ax.set_yscale("log")
    ax.set_xlabel("edges of the streaming graph")
    ax.set_ylabel("µs per edge (per solve for 'from scratch')")
    ax.set_title(f"exact d_B(G_t, P): graph {d['graph']} vs prototype {d['prototype']} "
                 f"({d['prototype_vertices']} vertices)", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "bench_incremental.png", dpi=150)


def plot_prefix(directory: Path, subset: str, out: Path, methods):
    curves = defaultdict(list)
    for f in glob.glob(str(directory / f"*_{subset}_seed*.json")):
        name = re.match(r".+_seed\d+_(.+)\.json$", Path(f).name).group(1)
        d = json.load(open(f))
        for det, r in d["detectors"].items():
            label = name if det == name else f"{name}/{det}"
            if label in methods:
                q = np.array(sorted(int(k) for k in r["prefix"]))
                curves[label].append((q, np.array([r["prefix"][str(k)]["auc"] for k in q])))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for c, label in zip(COLORS, methods):
        if label not in curves:
            continue
        q = curves[label][0][0]
        Y = np.vstack([y for qq, y in curves[label] if len(qq) == len(q)])
        keep = q >= 500
        main = label.startswith("ged")
        ax.plot(q[keep], Y.mean(axis=0)[keep], "-", color=c, lw=2.2 if main else 1.2,
                label=f"{methods[label]} ({Y.shape[0]} splits)")
        if main:
            ax.fill_between(q[keep], Y.min(axis=0)[keep], Y.max(axis=0)[keep], color=c, alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlim(500, 26000)
    ax.set_xlabel("edges per graph (all test graphs truncated to the same length)")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.3, 1.02)
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.set_title(f"StreamSpot {subset}: prefix-matched AUC (mean, min-max over splits)", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / f"prefix_auc_{subset}.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench")
    ap.add_argument("--streamspot")
    ap.add_argument("--subset", default="ALL")
    ap.add_argument("--out", default="docs")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.bench:
        plot_bench(Path(a.bench), out)
    if a.streamspot:
        methods = {"ged-m10/both/lof_k5": "ISGAD (d_B + stage-wise LOF)",
                   "hist-m10/lof_k5": "no assignment + stage-wise LOF", "trivial/lof_k5": "trivial features + stage-wise LOF",
                   "size/lof_k5": "size only + stage-wise LOF", "hadapt-prefixes": "HADAPT (training prefixes)",
                   "leads": "LEADS"}
        plot_prefix(Path(a.streamspot), a.subset, out, methods)


if __name__ == "__main__":
    main()
