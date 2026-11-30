"""Prints the result tables of the README from the JSON files in results/.

    python scripts/readme_tables.py bench       # cost of the four exact methods (results/bench)
    python scripts/readme_tables.py streamspot  # StreamSpot, every sub-dataset, static and streaming views
    python scripts/readme_tables.py ablation    # ISGAD views x detectors, no-assignment baseline (ALL)
    python scripts/readme_tables.py simple      # parallel edges collapsed (ALL)
    python scripts/readme_tables.py mimicry     # NDSS 2023 evasion graphs
    python scripts/readme_tables.py drift       # incremental LOF with verified updates
    python scripts/readme_tables.py unsup       # unsupervised streams
    python scripts/readme_tables.py engine      # writes results/engine_stats.json from the ALL seed 0 run
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tables as mt  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results"

MAIN = {"ged-m10/both/lof_k5": "**ISGAD**", "hist-m10/lof_k5": "no assignment (same prototypes)",
        "leadsfeat/lof_k5": "LEADS embedding", "trivial/lof_k5": "trivial features",
        "size/lof_k5": "sizes + #branch classes", "hadapt": "HADAPT (original)",
        "hadapt-prefixes": "HADAPT + training prefixes", "leads": "LEADS (original)", "edgecount": "edge count"}
SUBSETS = ["ALL", "GFC", "YDC", "YDG", "CNN"]


def _fmt_time(x):
    if x is None:
        return "-"
    x *= 1e6
    return f"{x / 1e6:.2f} s" if x >= 1e6 else (f"{x / 1e3:.1f} ms" if x >= 1e3 else f"{x:.1f} µs")


def bench(path=R / "bench" / "bench_incremental.json"):
    d = json.load(open(path))
    w = d["windows"]
    M = d["methods"]
    nv = len(M["vertex/scratch"]["seconds_per_edge"])
    cols = sorted({w[0], w[nv - 1], w[-1]})
    desc = {"vertex/scratch": ("vertex level, Hungarian from scratch (scipy LSAP)", "one solve"),
            "vertex/dynamic": ("vertex level, incremental + dynamic Hungarian", "one edge"),
            "class/scratch": ("branch classes, from scratch (POT network simplex)", "one solve"),
            "class/ISGAD": ("branch classes, ISGAD (this repository)", "one edge")}
    lines = ["| method | time for | " + " | ".join(f"G with {c:,} edges" for c in cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for name in ("vertex/scratch", "vertex/dynamic", "class/scratch", "class/ISGAD"):
        s = M[name]["seconds_per_edge"]
        cells = [_fmt_time(s[w.index(c)]) if w.index(c) < len(s) and not (name == "class/scratch" and c == w[0])
                 else "-" for c in cols]
        lines.append(f"| {desc[name][0]} | {desc[name][1]} | " + " | ".join(cells) + " |")
    N = M["vertex/scratch"]["N"]
    A = M["class/scratch"]["classes"]
    return "\n".join(lines) + (
        f"\n\nPrototype: graph {d['prototype']} ({d['prototype_vertices']:,} vertices, {d['prototype_classes']} branch "
        f"classes); G: graph {d['graph']}. Vertex-level matrices have N = |V_G| + |V_P| = {N[0]:,} to {N[-1]:,} rows "
        f"(run while N <= {max(N):,}); the class problem has {A[0]} to {A[-1]} rows of G. The first POT solve, which "
        f"includes its start-up, is not shown.")


def streamspot(subsets=("ALL", "GFC", "YDC", "YDG"), directory=R / "streamspot", names=MAIN):
    data = mt.load(directory)
    out = []
    for (ds, sub), rows in sorted(data.items(), key=lambda x: (SUBSETS.index(x[0][1]), x[0][0])):
        if sub not in subsets:
            continue
        for grp in ("static", "stream"):
            cols = [c for c in mt.COLUMNS if c[0] in mt.GROUPS[grp]]
            shown = [m for m in names if not (grp == "static" and m == "edgecount")]
            out.append(f"*{ds} {sub} — {grp}*\n\n" + mt.table(rows, shown, cols, names) + "\n")
    return "\n".join(out)


def ablation(sub="ALL"):
    rows = mt.load(R / "streamspot")[("streamspot", sub)]
    labels = {}
    for view in ("norm", "resid", "both"):
        for det in ("lof_k5", "lof_k10", "knn_k1", "iforest"):
            labels[f"ged-m10/{view}/{det}"] = f"{view} / {det}"
    for det in ("lof_k5", "lof_k10", "knn_k1"):
        labels[f"hist-m10/{det}"] = f"no assignment / {det}"
    keep = ["static AUC", "AUC@4.9k", "AUC@9.7k", "AUC@13.8k", "AUC@19.5k", "pre-completion AUC",
            "pre-completion FPR", "attacks detected", "benign ever alarmed"]
    return mt.table(rows, list(labels), [c for c in mt.COLUMNS if c[0] in keep], labels)


def simple():
    rows = mt.load(R / "simple")[("streamspot-simple", "ALL")]
    names = {"ged-m10/both/lof_k5": "**ISGAD**", "hist-m10/lof_k5": "no assignment", "trivial/lof_k5": "trivial features",
             "size/lof_k5": "sizes + #branch classes"}
    keep = ["static AUC", "static FNR", "AUC@4.9k", "stream AUC", "pre-completion AUC", "pre-completion FPR",
            "attacks detected", "benign ever alarmed"]
    return mt.table(rows, list(names), [c for c in mt.COLUMNS if c[0] in keep], names)


def mimicry():
    data = mt.load(R / "mimicry")
    ev = data[("mimicry-evasion", "CNN")]
    db = data[("mimicry-drive-by-download", "CNN")]
    lines = ["| method | AUC (evasion vs benign) | evasion graphs flagged | AUC (drive-by vs benign) | "
             "drive-by graphs flagged | benign test graphs flagged |", "|---|---|---|---|---|---|"]
    for lab, name in MAIN.items():
        if lab not in ev or lab not in db or lab == "edgecount":
            continue
        e = ev[lab][0][1]["static"]
        d = db[lab][0][1]["static"]
        lines.append(f"| {name} | {e['auc']:.3f} | {1 - e['fnr']:.2f} | {d['auc']:.3f} | {1 - d['fnr']:.2f} | "
                     f"{e['fpr']:.2f} |")
    return "\n".join(lines)


def _ms(v, digits=3):
    v = np.array([x for x in v if x is not None], dtype=float)
    if not v.size:
        return "-"
    return f"{v.mean():.{digits}f} ± {v.std():.{digits}f}"


def drift():
    S = {}
    for f in sorted(glob.glob(str(R / "ilof" / "drift_seed*.json"))):
        for st, r in json.load(open(f))["strategies"].items():
            S.setdefault(st, []).append(r["summary"])
    keys = [("fpr_known", "FPR known activities"), ("fpr_new", "FPR new activities"),
            ("fpr_new_last_third", "FPR new, last third"), ("fnr", "FNR"), ("auc", "AUC"),
            ("attacks_detected", "attacks detected"), ("new_benign_ever_alarmed", "new-activity graphs ever alarmed")]
    lines = ["| references | splits | " + " | ".join(k[1] for k in keys) + " | update time (s) |",
             "|" + "---|" * (len(keys) + 3)]
    names = {"frozen": "frozen (training only)", "ilof": "ILOF (verified graphs inserted)",
             "periodic": "batch rebuild every 200 snapshots"}
    for st in ("frozen", "ilof", "periodic"):
        if st not in S:
            continue
        cells = [_ms([x[k] for x in S[st]]) for k, _ in keys]
        t = _ms([x["update_seconds"] for x in S[st]], 1) if st != "frozen" else "-"
        lines.append(f"| {names[st]} | {len(S[st])} | " + " | ".join(cells) + f" | {t} |")
    if "ilof" in S:
        lines.append("")
        lines.append(f"Rebuilding the databases from scratch (batch) after every verification event instead of the "
                     f"ILOF insertions: {_ms([x['rebuild_each_seconds'] for x in S['ilof']], 1)} s for "
                     f"{_ms([x['verification_events'] for x in S['ilof']], 0)} events.")
    return "\n".join(lines)


def unsup():
    T = {}
    for f in sorted(glob.glob(str(R / "ilof" / "unsup_rate*_seed*.json"))):
        d = json.load(open(f))
        for rep, r in d["representations"].items():
            T.setdefault((d["rate"], rep), []).append(r)
    names = {"ged": "ISGAD", "size": "sizes + #branch classes", "trivial": "trivial features"}
    lines = ["| attacks | representation | k | splits | AUC at completion (online) | AP at completion | "
             "AUC at the end (retrospective) | ILOF time (s) |", "|---|---|---|---|---|---|---|---|"]
    for (rate, rep), rs in sorted(T.items(), key=lambda x: (x[0][0], x[0][1].split("_k")[0],
                                                            int(x[0][1].split("_k")[1]))):
        name, k = rep.split("_k")
        lines.append(f"| {rate:.0%} | {names.get(name, name)} | {k} | {len(rs)} | "
                     f"{_ms([r.get('online_auc') for r in rs])} | {_ms([r.get('online_ap') for r in rs])} | "
                     f"{_ms([r['final_auc'] for r in rs])} | {_ms([r['ilof_seconds'] for r in rs], 1)} |")
    return "\n".join(lines)


def engine(path=R / "streamspot" / "streamspot_ALL_seed0_ged-m10.json"):
    d = json.load(open(path))
    e = d["engine"]
    st = e["stats"]
    m = len(d["features"]["prototypes"])
    updates = (st["moves"] + st["insertions"]) * m
    out = {"description": f"Engine counters for one full pass over the StreamSpot graphs ({e['edges']:,} edges) "
                          f"against the m = {m} prototypes of split ALL seed 0 ({path.name})",
           "edges": e["edges"], "prototypes": d["features"]["prototypes"],
           "engine_seconds_sum_over_workers": e["seconds"], "edges_per_second_per_core": e["edges"] / e["seconds"],
           "counters": st,
           "derived": {"in_place_row_changes_per_move": st["in_place_relabels"] / st["moves"],
                       "stages_per_update": st["stages"] / updates,
                       "settled_columns_per_stage": st["pops"] / st["stages"],
                       "reached_rows_per_stage": st["reached_rows"] / st["stages"],
                       "saturated_per_update": st["saturated"] / updates,
                       "admissible_per_update": st["admissible"] / updates}}
    with open(R / "engine_stats.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return json.dumps(out["derived"], indent=1)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "streamspot"
    print({"bench": bench, "streamspot": streamspot, "ablation": ablation, "simple": simple, "mimicry": mimicry,
           "drift": drift, "unsup": unsup, "engine": engine}[what]())
