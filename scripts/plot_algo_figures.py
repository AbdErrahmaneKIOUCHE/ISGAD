"""PDF figures of the algorithm paper from results/algo: scaling (bench_scaling.py), the Prop. 4 cost model and the
tightness gap on larger StreamSpot fragments (tightness_paper.py).

    PYTHONPATH=src python scripts/plot_algo_figures.py

Figures (paper/figures/):

* scaling_A.pdf: per-edge time, stages per edge and stage work per stage against the number A of live classes of
  the growing graph; top row prototypes of B = 500 classes (with two StreamSpot graphs against the m = 5 bank of
  COST.md), bottom row B = 3,000 (m = 5 in both);
* scaling_BmL.pdf: per-edge time against B, m and L, and the cost and flow arrays against A;
* prop4_model.pdf: measured time of every window against the two-term cost model of Prop. 4 fitted per stream;
* tightness_gap.pdf: relative gap (UB - d_B) / UB on StreamSpot fragments of 25 to 400 vertices.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# categorical slots of the reference palette, fixed order (blue, orange, aqua, yellow, magenta)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = [("streamspot_g93", "StreamSpot 93", BLUE), ("streamspot_g536", "StreamSpot 536", AQUA),
          ("hub", "synthetic hub", ORANGE), ("diverse", "synthetic diverse", MAGENTA)]


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.1, "lines.markersize": 3.2,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "axes.titlelocation": "left"})
    return plt


def windows(r: dict, model: str = "dB"):
    ws = [w for w in r[model]["windows"] if w["edges"] >= 100]
    Bm = r["setup"]["B_mean"]
    a = np.array([w["A"] for w in ws], float)
    t = np.array([w["seconds"] / w["edges"] * 1e6 for w in ws])
    st = np.array([w["stages"] / w["edges"] for w in ws])
    has = np.array([w["stages"] > 0 for w in ws])
    work = np.array([(w["pops"] * (w["A"] + Bm + 2) + w["reached_rows"] * (Bm + 1)) / max(w["stages"], 1)
                     for w in ws])
    mem = np.array([w["arrays_bytes"] / 2 ** 20 for w in ws])
    return a, t, st, has, work, mem


def slope_guide(ax, x0, x1, y0, k, label):
    xx = np.array([x0, x1], float)
    ax.plot(xx, y0 * (xx / x0) ** k, color=INK2, lw=0.7, ls=":")
    ax.text(x1, y0 * (x1 / x0) ** k, f"{label} ", color=INK2, fontsize=6.5, va="bottom", ha="right", clip_on=True)


def fig_A(plt, raw, out: Path):
    rows = [(e, b) for e, b in (("A", 500), ("A3000", 3000)) if e in raw]
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.0, 2.15 * len(rows) + 0.3), squeeze=False)
    handles = {}
    for i, (exp, B) in enumerate(rows):
        amax, wmin = 0, np.inf
        for key, lab, col in SERIES:
            if key not in raw[exp]:
                continue
            a, t, st, has, work, _ = windows(raw[exp][key])
            kw = dict(marker="o", ms=1.8, lw=0.9, color=col)
            h, = axes[i, 0].plot(a, t, label=lab, **kw)
            handles[lab] = h
            axes[i, 1].plot(a, st, **kw)
            axes[i, 2].plot(a[has], work[has], **kw)
            amax = max(amax, a.max())
            wmin = min(wmin, work[has][a[has] >= 100].min())
        slope_guide(axes[i, 2], 100, amax, wmin / 2, 1, "slope 1")
        axes[i, 0].set_ylabel("time per edge (µs)")
        axes[i, 1].set_ylabel("stages per edge")
        axes[i, 2].set_ylabel("S(A+B)+RB per stage")
        for j in range(3):
            axes[i, j].set_title(f"B = {B:,}, m = 5", fontsize=7, color=INK2)
    for ax in axes.ravel():
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("live classes A")
    fig.legend(handles=list(handles.values()), labels=list(handles), loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=1.0, h_pad=0.6, rect=(0, 0, 1, 0.95))
    fig.savefig(out / "scaling_A.pdf")
    plt.close(fig)


def fig_prop4(plt, raw, an, out: Path):
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    lo, hi = np.inf, 0
    for exp, mk in (("A", "o"), ("A3000", "^")):
        if exp not in raw:
            continue
        for key, lab, col in SERIES:
            if key not in raw[exp]:
                continue
            r = raw[exp][key]
            for model in ("dB", "dBplus"):
                ws = [w for w in r[model]["windows"] if w["edges"] >= 100]
                f = an[exp][f"{key}|{model}"]["prop4_model"]
                cols, Bm = r["setup"]["columns"], r["setup"]["B_mean"]
                pred = np.array([(w["insertions"] + w["moves"]) * cols * f["ns_per_event_column"] * 1e-9
                                 + (w["pops"] * (w["A"] + Bm + 2) + w["reached_rows"] * (Bm + 1))
                                 * f["ns_per_stage_unit"] * 1e-9 for w in ws])
                t = np.array([w["seconds"] for w in ws])
                ok = pred > 0
                ax.scatter(pred[ok], t[ok], s=5, marker=mk, color=col, alpha=0.75, linewidths=0,
                           label=lab if (model == "dB" and exp == "A") else None)
                lo, hi = min(lo, pred[ok].min(), t.min()), max(hi, pred.max(), t.max())
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("two-term cost model, fitted (s per window)")
    ax.set_ylabel("measured (s per window)")
    ax.legend(loc="upper left", handletextpad=0.2)
    ax.text(0.98, 0.04, "o B = 500   ^ B = 3,000", transform=ax.transAxes, ha="right", fontsize=6.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "prop4_model.pdf")
    plt.close(fig)


def fig_BmL(plt, raw, out: Path):
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.0))
    ax = axes[0]
    for preset, col in (("hub", ORANGE), ("diverse", MAGENTA)):
        if preset not in raw.get("B", {}):
            continue
        runs = raw["B"][preset]["runs"]
        x = [r["B_mean"] for r in runs]
        for model, ls, mk in (("dB", "-", "o"), ("dBplus", "--", "^")):
            ax.plot(x, [r[model]["us_per_edge"] for r in runs], ls=ls, marker=mk, color=col)
        i = len(runs) // 2 + 2
        ax.text(x[i], runs[i]["dB"]["us_per_edge"] * 1.5, preset, color=INK, fontsize=6.5, ha="center", va="bottom")
    ax.set_xlabel("classes B per prototype")
    ax.set_ylabel("time per edge (µs)")
    ax = axes[1]
    if "m" in raw:
        runs = raw["m"]["runs"]
        x = np.array([r["m_value"] for r in runs], float)
        for model, ls, mk in (("dB", "-", "o"), ("dBplus", "--", "^")):
            ax.plot(x, [r[model]["us_per_edge"] for r in runs], ls=ls, marker=mk, color=ORANGE,
                    label="$d_B$" if model == "dB" else "$d_B^+$")
        ax.plot(x, runs[0]["dB"]["us_per_edge"] * x, color=INK2, lw=0.7, ls=":", label="slope 1")
        ax.legend(loc="upper left", handlelength=1.6)
    ax.set_xlabel("prototypes m (B = 500)")
    ax = axes[2]
    if "L" in raw:
        pad, nat = raw["L"]["padding"], raw["L"]["natural"]
        ax.plot([r["L_value"] for r in pad], [r["dB"]["us_per_edge"] for r in pad], marker="o", color=BLUE,
                label="padded")
        ax.plot([r["labels"] for r in nat], [r["dB"]["us_per_edge"] for r in nat], marker="s", color=AQUA,
                label="generated")
        ax.legend(loc="lower right", handlelength=1.6)
    ax.set_xlabel("label alphabet size L ($d_B$)")
    ax = axes[3]
    for exp, ls in (("A", "-"), ("A3000", "--")):
        if exp not in raw:
            continue
        for key, lab, col in SERIES:
            if key not in raw[exp]:
                continue
            a, _, _, _, _, mem = windows(raw[exp][key])
            ax.plot(a, mem, drawstyle="steps-post", ls=ls, color=col, lw=1.0)
        ax.plot([], [], ls=ls, color=INK2, lw=1.0, label=f"B = {500 if exp == 'A' else 3000:,}")
    ax.legend(loc="upper left", handlelength=1.6, fontsize=6)
    ax.set_xlabel("live classes A")
    ax.set_ylabel("C, F, F$^T$ arrays (MiB)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
    for ax in axes[1:3]:
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out / "scaling_BmL.pdf")
    plt.close(fig)


def fig_gap(plt, tp, out: Path):
    p2 = tp.get("part2")
    if not p2:
        return
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    for fam, lab, col, mk in (("window", "stream windows", BLUE, "o"), ("induced", "induced subgraphs", ORANGE, "s")):
        rows = sorted((int(k.split("|")[1]), v) for k, v in p2["rows"].items() if k.split("|")[0] == fam)
        ax.plot([s for s, _ in rows], [v["gap_best_over_ub"] for _, v in rows], marker=mk, color=col, label=lab)
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 200, 400])
    ax.set_xticklabels(["25", "50", "100", "200", "400"])
    ax.set_xlabel("fragment size N (vertices)")
    ax.set_ylabel("mean (UB $-$ $d_B$) / UB")
    ax.set_ylim(0, None)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "tightness_gap.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "results/algo/scaling_raw.json")
    ap.add_argument("--analysis", type=Path, default=ROOT / "results/algo/scaling.json")
    ap.add_argument("--tightness", type=Path, default=ROOT / "results/algo/tightness_paper.json")
    ap.add_argument("--out", type=Path, default=ROOT / "paper/figures")
    a = ap.parse_args()
    plt = setup()
    a.out.mkdir(parents=True, exist_ok=True)
    raw = json.loads(a.raw.read_text())
    an = json.loads(a.analysis.read_text())["analysis"]
    fig_A(plt, raw, a.out)
    fig_prop4(plt, raw, an, a.out)
    fig_BmL(plt, raw, a.out)
    if a.tightness.exists():
        fig_gap(plt, json.loads(a.tightness.read_text()), a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
