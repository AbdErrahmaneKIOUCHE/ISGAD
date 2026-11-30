"""Detection experiments on StreamSpot (and on the mimicry-evasion benchmark).

For every sub-dataset and seed, runs ISGAD (branch-GED embedding maintained by the dynamic Hungarian engine) and the
baselines on the same split, the same graph states and the same stream layout, and writes one JSON file per
(method, sub-dataset, seed) into --out:

    ged       ISGAD: d_B to m prototypes (views norm / resid / both) x detectors (lof k=5, k=10, knn, iforest)
    hist      same prototypes, branch-class histogram distance without assignment
    size      log |V|, log |E|, log #branch classes
    trivial   sizes, distinct-triple ratio, edge- and vertex-type histograms
    leadsfeat LEADS embedding (real LEADS prototypes) with the same detectors
    leads     original LEADS detector (k-medoids clusters, per-cluster thresholds)
    hadapt    original HADAPT detector (Isolation Forest, Cantelli threshold), with and without training prefixes
    edgecount minus the number of edges seen (learns nothing; measures what graph size alone gives in the stream)

    python scripts/run_streamspot.py --subsets ALL GFC YDC YDG --seeds 0 1 2 3 4 --out results/streamspot
    python scripts/run_streamspot.py --dataset mimicry --out results/mimicry
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isgad.data import load_edges, simple_projection, streamspot  # noqa: E402
from isgad.experiment import Config, run, run_method  # noqa: E402
from isgad.features import GEDFeatures, HistFeatures, SizeFeatures, TrivialFeatures  # noqa: E402

# LOF (k = 5, 10) and kNN for every representation; Isolation Forest as an extra ablation on ISGAD's embedding
DETECTORS = [("lof", {"k": 5}), ("lof", {"k": 10}), ("knn", {"k": 1})]
GED_DETECTORS = DETECTORS + [("iforest", {})]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default="data/streamspot-dataset-001.tsv")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--dataset", default="streamspot", choices=["streamspot", "mimicry"])
    ap.add_argument("--subsets", nargs="+", default=["ALL"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--methods", nargs="+",
                    default=["size", "trivial", "ged", "hist", "leadsfeat", "leads", "hadapt"])
    ap.add_argument("--m", type=int, default=10, help="number of prototypes")
    ap.add_argument("--simple", action="store_true", help="collapse parallel edges with the same label")
    ap.add_argument("--attack", default="evasion", choices=["evasion", "drive-by-download"],
                    help="mimicry: attack graphs of the test set")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--out", default="results/streamspot")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    es = load_edges(Path(a.edges), cache_dir=Path(a.cache), verbose=True)
    ds = streamspot()
    subsets = a.subsets
    if a.dataset == "mimicry":
        from isgad.datasets import mimicry

        es, ds = mimicry.load(es)
        drop = "drive-by-download" if a.attack == "evasion" else "evasion"
        ds = ds.without([drop], name=f"mimicry-{a.attack}")
        subsets = ["CNN"]
    if a.simple:
        es = simple_projection(es)
        ds.name += "-simple"
    tag = ds.name
    for subset in subsets:
        for seed in a.seeds:
            cfg = Config(subset=subset, seed=seed, stream=not a.no_stream)
            stem = f"{tag}_{subset}_seed{seed}"

            def done(name):
                p = out / f"{stem}_{name}.json"
                return p.exists() and not a.force, p

            t = time.time()
            ged = None
            for method in a.methods:
                if method in ("size", "trivial"):
                    ok, p = done(method)
                    if not ok:
                        feat = SizeFeatures() if method == "size" else TrivialFeatures()
                        run(cfg, ds, es, feat, cache=out / "cache", out_path=p, detectors=DETECTORS)
                elif method in ("ged", "hist"):
                    if ged is None:
                        ged = GEDFeatures(m=a.m, kind="both", workers=a.workers)
                    ok, p = done(f"ged-m{a.m}") if method == "ged" else done(f"hist-m{a.m}")
                    if method == "ged" and not ok:
                        m = a.m
                        run(cfg, ds, es, ged, cache=out / "cache", out_path=p, detectors=GED_DETECTORS,
                            views={"norm": list(range(m)), "resid": list(range(m, 2 * m)), "both": None})
                    elif method == "hist" and not ok:
                        if ged.bank is None:
                            from isgad.experiment import prepare

                            train, _, groups, *_ = prepare(ds, es, cfg)
                            ged.fit(es, train, groups, seed)
                        run(cfg, ds, es, HistFeatures(ged), cache=out / "cache", out_path=p, detectors=DETECTORS)
                elif method == "leadsfeat":
                    from isgad.baselines.leads_adapter import LeadsFeatures

                    ok, p = done("leadsfeat")
                    if not ok:
                        run(cfg, ds, es, LeadsFeatures(edges_path=Path(a.edges), workdir=out / "work" / f"{stem}_leads"),
                            cache=out / "cache", out_path=p, detectors=DETECTORS)
                elif method == "leads":
                    from isgad.baselines.leads_adapter import LeadsMethod

                    ok, p = done("leads")
                    if not ok:
                        run_method(cfg, ds, es, LeadsMethod(edges_path=Path(a.edges),
                                                            workdir=out / "work" / f"{stem}_leads"), out_path=p)
                elif method == "edgecount":
                    from isgad.baselines.edgecount import EdgeCountMethod

                    ok, p = done("edgecount")
                    if not ok:
                        run_method(cfg, ds, es, EdgeCountMethod(), out_path=p)
                elif method == "hadapt":
                    from isgad.baselines.hadapt_adapter import HadaptMethod

                    for tp in (False, True):
                        ok, p = done("hadapt" + ("-prefixes" if tp else ""))
                        if not ok:
                            run_method(cfg, ds, es, HadaptMethod(train_on_prefixes=tp), out_path=p)
            print(f"== {stem} done in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
