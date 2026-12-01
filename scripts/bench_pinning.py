"""Does the logical CPU matter? The default engine (d_B, m = 10) on one StreamSpot test graph, in one process, pinned
in turn to every logical CPU (os.sched_setaffinity), repeated; time per edge and 1-minute load for every run.

On WSL2 the logical CPUs of the Linux guest are virtual CPUs that the host schedules on its own cores (on the
i7-13700, performance and efficiency cores), so pinning inside the guest does not pin to a physical core; this
script only measures how much the time depends on the logical CPU chosen and on the repetition.

    PYTHONPATH=src python scripts/bench_pinning.py --gid 338 --rounds 2 --out results/algo/pinning.json
"""

from __future__ import annotations

import os

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_baselines as bb  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gid", type=int, default=338)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "results/algo/pinning.json"))
    a = ap.parse_args()
    from isgad.engine import StreamGED

    bank = bb.load_bank(bb.COST_WORK / "bank_m10.npz")
    edges, _ = bb.load_graph(a.gid)
    n = edges[0].size
    StreamGED(bank).add_edges(*(x[:500] for x in edges))
    cpus = sorted(os.sched_getaffinity(0))
    runs = []
    for r in range(a.rounds):
        for c in (cpus if r % 2 == 0 else cpus[::-1]):
            os.sched_setaffinity(0, {c})
            time.sleep(0.05)
            la = bb.loadavg()[0]
            eng = StreamGED(bank)
            t0 = time.perf_counter()
            v, _ = eng.add_edges(*edges)
            wall = time.perf_counter() - t0
            runs.append({"round": r, "cpu": c, "us_per_edge": wall / n * 1e6, "loadavg_1min": la})
            print(f"round {r} cpu {c}: {wall / n * 1e6:.2f} us/edge (load {la:.2f})", flush=True)
    os.sched_setaffinity(0, set(cpus))
    us = np.array([x["us_per_edge"] for x in runs])
    per_cpu = {c: float(np.median([x["us_per_edge"] for x in runs if x["cpu"] == c])) for c in cpus}
    out = {"gid": a.gid, "edges": int(n), "cpus": cpus, "runs": runs,
           "summary": {"min": float(us.min()), "median": float(np.median(us)), "max": float(us.max()),
                       "max_over_min": float(us.max() / us.min()), "per_cpu_median": per_cpu,
                       "per_cpu_median_range": [min(per_cpu.values()), max(per_cpu.values())]}}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
