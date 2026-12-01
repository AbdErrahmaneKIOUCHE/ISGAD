"""Any per-stage representation on LEADS's protocol, evaluated with LEADS's own code (isgad.leadsproto).

Evaluate vector files (``results/leads_protocol/vectors/<rep>/<SUBSET>_tau<NN>.npz``) with a detector backend into
LEADS run directories (one per vector file), then tabulate them with ``leads summarize``:

    # LEADS's stage-wise detector (per-cluster / out-of-fold thresholds) on ISGAD's d_B vectors
    python scripts/leads_protocol.py evaluate --backend leads-cluster \\
        --vectors results/leads_protocol/vectors/isgad-dB/*.npz --runs-dir results/leads_protocol/runs
    python scripts/leads_protocol.py evaluate --backend leads-oof --vectors ... --runs-dir ...
    # ISGAD's own stage-wise detectors (LOF k = 5, kNN k = 1), out-of-fold thresholds
    python scripts/leads_protocol.py evaluate --backend external --detector lof --k 5 --vectors ... --runs-dir ...
    python scripts/leads_protocol.py evaluate --backend external --detector knn --k 1 --vectors ... --runs-dir ...
    # tables (Markdown, `leads summarize`), optionally with the tie report of the harness
    python scripts/leads_protocol.py summarize results/leads_protocol/runs/*isgad-dB* --stream --ties

Run names: ``<rep>_<backend>_<SUBSET>_tau<NN>_seed<seed>`` (backend ``leads-cluster``, ``leads-oof`` or
``isgad-<detector>-k<k>-<rank>``; ``--tag`` appends a suffix, e.g. for a column view). Setting (subset, tau) is read
from the vector file's meta unless given. Run from the ISGAD repository with PYTHONPATH=src.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isgad import leadsproto  # noqa: E402


def run_name(rep: str, backend: str, subset: str, tau: float, seed: int, detector: str, k: int, rank: str,
             tag: str = "") -> str:
    if backend == "external":
        backend = f"isgad-{detector}" + (f"-k{k}" if detector in ("lof", "knn") else "") + f"-{rank}"
    return f"{rep}_{backend}_{subset}_tau{int(round(100 * float(tau)))}_seed{seed}" + (f"_{tag}" if tag else "")


def cmd_evaluate(a) -> int:
    runs_dir = Path(a.runs_dir)
    failures = 0
    for path in a.vectors:
        vf = leadsproto.load_vectors(path)
        subset = a.subset or vf.meta.get("subset")
        tau = a.tau if a.tau is not None else float(vf.meta.get("tau"))
        if tau > 1:
            tau /= 100.0
        rep = a.rep or vf.meta.get("rep") or Path(path).parent.name
        name = run_name(rep, a.backend, subset, tau, a.seed, a.detector, a.k, a.rank, a.tag)
        out = Path(a.out) if a.out else runs_dir / name
        if (out / "summary.json").exists() and not a.force:
            print(f"[skip] {out} exists (--force to redo)")
            continue
        t = time.perf_counter()
        try:
            s = leadsproto.evaluate(vf, a.backend, out, subset=subset, tau=tau, seed=a.seed, group_size=a.group_size,
                                    config=a.config, overrides=a.set or (), workers=a.workers, detector=a.detector,
                                    k=a.k, alpha=a.alpha, folds=a.folds, tie_rule=not a.no_tie_rule,
                                    standardize=a.standardize, rank=a.rank, columns=a.columns,
                                    representation=rep, echo=a.verbose, ties=not a.no_ties)
        except Exception as exc:  # report and go on with the other vector files
            failures += 1
            print(f"[error] {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        st = s.get("stream") or {}
        pre = st.get("mean_before_first_attack_complete") or {}
        print(f"[{name}] {time.perf_counter() - t:.0f}s  AUC stream {s['mean_over_stream']['auc']:.4f}  "
              f"pre-compl. AUC {pre.get('auc', float('nan')):.4f} FPR {pre.get('fpr', float('nan')):.4f}  "
              f"growing-benign FPR {st.get('growing_benign_fpr', float('nan')):.4f}  "
              f"attacks detected {st.get('attacks_detected', float('nan')):.3f}  "
              f"final AUC {s['final']['auc']:.4f} FPR {s['final']['fpr']:.4f}", flush=True)
    return 1 if failures else 0


def cmd_summarize(a) -> int:
    from leads.cli import main as leads_main

    runs = [r for r in a.runs if (Path(r) / "summary.json").exists()]
    args = ["summarize", *runs] + (["--stream"] if a.stream else []) + (["--aggregate"] if a.aggregate else []) \
        + (["--json", a.json] if a.json else [])
    code = leads_main(args)
    if a.ties:
        print("\n| run | ranking | max abs AUC change | mean AUC change | pre-compl. AUC change | snapshots with "
              "attack/benign ties |")
        print("|---|---|---|---|---|---|")
        for r in runs:
            p = Path(r) / "harness.json"
            if not p.exists():
                continue
            t = json.loads(p.read_text()).get("ties") or {}
            f = lambda x: "-" if x is None else f"{x:.2g}"  # noqa: E731
            print(f"| {Path(r).name} | {t.get('ranking_score')} | {f(t.get('max_abs_auc_change'))} | "
                  f"{f(t.get('mean_auc_change'))} | {f(t.get('mean_auc_before_first_attack_complete_change'))} | "
                  f"{t.get('snapshots_with_attack_benign_ties_after_rounding')}/{t.get('snapshots_with_auc')} |")
    return code


def main() -> int:
    for var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("evaluate", help="evaluate vector files into LEADS run directories")
    e.add_argument("--vectors", nargs="+", required=True, help="vector files of the shared contract")
    e.add_argument("--backend", required=True, choices=leadsproto.BACKENDS)
    e.add_argument("--runs-dir", default="results/leads_protocol/runs")
    e.add_argument("--out", help="run directory (one vector file only)")
    e.add_argument("--rep", help="representation name (default: meta 'rep' of the vector file)")
    e.add_argument("--tag", default="", help="suffix of the run name")
    e.add_argument("--subset", help="default: meta of the vector file")
    e.add_argument("--tau", type=float, help="default: meta of the vector file")
    e.add_argument("--seed", type=int, default=23)
    e.add_argument("--group-size", type=int, default=50)
    e.add_argument("--config", help="LEADS configuration (default: <leads>/configs/streamspot_stagewise.yaml)")
    e.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE", help="LEADS configuration override")
    e.add_argument("--workers", type=int, default=2, help="processes fitting the LEADS stage models")
    e.add_argument("--columns", nargs="+", help="feature names or indices to keep (a view of the vectors)")
    e.add_argument("--detector", default="lof", choices=["lof", "knn", "iforest", "value"],
                   help="external backend: ISGAD stage detector")
    e.add_argument("--k", type=int, default=5)
    e.add_argument("--alpha", type=float, default=0.01)
    e.add_argument("--folds", type=int, default=5)
    e.add_argument("--standardize", action="store_true")
    e.add_argument("--no-tie-rule", action="store_true", help="external backend: full-precision ISGAD scores")
    e.add_argument("--rank", default="ratio", choices=leadsproto.RANKS, help="external backend: ranking score")
    e.add_argument("--no-ties", action="store_true", help="skip the tie report")
    e.add_argument("--force", action="store_true")
    e.add_argument("--verbose", action="store_true")
    e.set_defaults(func=cmd_evaluate)
    s = sub.add_parser("summarize", help="tables of run directories (leads summarize)")
    s.add_argument("runs", nargs="+")
    s.add_argument("--stream", action="store_true")
    s.add_argument("--aggregate", action="store_true")
    s.add_argument("--json")
    s.add_argument("--ties", action="store_true", help="also print the tie report of every harness run")
    s.set_defaults(func=cmd_summarize)
    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
