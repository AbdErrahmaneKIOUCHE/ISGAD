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
    ged-plus  one-sided (containment) d_B+ to the same prototypes: view all x the GED detectors, view min (min_j d_B+
              alone) x the GED detectors + value
    relax-*   relaxations of d_B to the same prototypes (isgad.bounds: size, lmf, cpt, dlb, mlb), views as ged
    whitelist unseen (src type, edge type, dst type) triples: count of edges, distinct triples (value, knn, lof)
    triplehist histogram of the triples of the vocabulary + unseen bucket (value = unseen fraction, knn, lof)
    novelty   branch novelty against the maximal training branches: novel vertices, total (value, knn, lof)

The vocabulary methods (whitelist, triplehist, novelty) compute the states of the training graphs out of fold (the
vocabulary of the other folds). For the methods built on the prototypes (ged, hist, ged-plus, relax-*), the
prototype graphs are left out of the reference states and thresholds. Scores are taken at the tie rule of
isgad.evaluation.round_scores. --published-protocol keeps the prototype graphs among the references and the
full-precision scores, as in the published runs. --standardize z-scores the features of every stage before LOF / kNN
(output files get the suffix -std).

    python scripts/run_streamspot.py --subsets ALL GFC YDC YDG --seeds 0 1 2 3 4 --out results/streamspot
    python scripts/run_streamspot.py --dataset mimicry --out results/mimicry
"""

from __future__ import annotations

import argparse
import json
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
# vocabulary methods: the monotone count itself (stage threshold only), kNN and LOF
VOCAB_DETECTORS = [("value", {}), ("knn", {"k": 1}), ("lof", {"k": 5})]
RELAX = ["size", "lmf", "cpt", "dlb", "mlb"]
METHODS = ["size", "trivial", "ged", "hist", "leadsfeat", "leads", "hadapt", "edgecount", "ged-plus", "whitelist",
           "triplehist", "novelty"] + [f"relax-{b}" for b in RELAX]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default="data/streamspot-dataset-001.tsv")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--dataset", default="streamspot", choices=["streamspot", "mimicry"])
    ap.add_argument("--subsets", nargs="+", default=["ALL"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--methods", nargs="+", choices=METHODS,
                    default=["size", "trivial", "ged", "hist", "leadsfeat", "leads", "hadapt"])
    ap.add_argument("--m", type=int, default=10, help="number of prototypes")
    ap.add_argument("--simple", action="store_true", help="collapse parallel edges with the same label")
    ap.add_argument("--attack", default="evasion", choices=["evasion", "drive-by-download"],
                    help="mimicry: attack graphs of the test set")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--standardize", action="store_true", help="z-score the features of every stage (lof, knn)")
    ap.add_argument("--published-protocol", action="store_true",
                    help="prototype graphs among the reference states and full-precision scores (published runs)")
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
            cfg = Config(subset=subset, seed=seed, stream=not a.no_stream, standardize=a.standardize,
                         tie_rule=not a.published_protocol, exclude_prototypes=not a.published_protocol)
            stem = f"{tag}_{subset}_seed{seed}"
            suffix = "-std" if a.standardize else ""

            def done(name, rep=True):
                p = out / f"{stem}_{name}{suffix if rep else ''}.json"
                return p.exists() and not a.force, p

            t = time.time()
            ged = None

            def fitted_ged():
                nonlocal ged
                if ged is None:
                    ged = GEDFeatures(m=a.m, kind="both", workers=a.workers)
                if ged.bank is None:
                    from isgad.experiment import prepare

                    _, pg = done(f"ged-m{a.m}", rep=False)
                    if not ged.prototypes and pg.exists():  # same (deterministic) selection as the ged run
                        ged.prototypes = [int(g) for g in json.loads(pg.read_text())["features"]["prototypes"]]

                    train, _, groups, *_ = prepare(ds, es, cfg)
                    ged.fit(es, train, groups, seed)
                return ged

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
                        run(cfg, ds, es, HistFeatures(fitted_ged()), cache=out / "cache", out_path=p,
                            detectors=DETECTORS)
                elif method == "ged-plus":
                    ok, p = done(f"ged-plus-m{a.m}")
                    if not ok:
                        plus = GEDFeatures(m=a.m, kind="plus", workers=a.workers, prototypes=fitted_ged().prototypes)
                        # column 0 = min_j d_B+ (monotone): "value" thresholds it directly (view min only: on the
                        # view all it would be the same detector)
                        run(cfg, ds, es, plus, cache=out / "cache", out_path=p, detectors=GED_DETECTORS,
                            views={"all": None, "min": [0]}, view_detectors={"min": GED_DETECTORS + [("value", {})]})
                elif method.startswith("relax-"):
                    from isgad.bounds import RelaxFeatures

                    b = method[len("relax-"):]
                    ok, p = done(f"relax-{b}-m{a.m}")
                    if not ok:
                        m = a.m
                        feat = RelaxFeatures(fitted_ged(), b.upper(), kind="both")
                        if hasattr(feat, "workers"):
                            feat.workers = a.workers
                        run(cfg, ds, es, feat, cache=out / "cache", out_path=p, detectors=GED_DETECTORS,
                            views={"norm": list(range(m)), "resid": list(range(m, 2 * m)), "both": None})
                elif method in ("whitelist", "triplehist", "novelty"):
                    from isgad.vocab import NoveltyFeatures, TripleFeatures

                    ok, p = done(method)
                    if not ok:
                        feat = NoveltyFeatures() if method == "novelty" else \
                            TripleFeatures("whitelist" if method == "whitelist" else "hist")
                        run(cfg, ds, es, feat, cache=out / "cache", out_path=p, detectors=VOCAB_DETECTORS)
                elif method == "leadsfeat":
                    from isgad.baselines.leads_adapter import LeadsFeatures

                    ok, p = done("leadsfeat")
                    if not ok:
                        run(cfg, ds, es, LeadsFeatures(edges_path=Path(a.edges), workdir=out / "work" / f"{stem}_leads"),
                            cache=out / "cache", out_path=p, detectors=DETECTORS)
                elif method == "leads":
                    from isgad.baselines.leads_adapter import LeadsMethod

                    ok, p = done("leads", rep=False)
                    if not ok:
                        run_method(cfg, ds, es, LeadsMethod(edges_path=Path(a.edges),
                                                            workdir=out / "work" / f"{stem}_leads"), out_path=p)
                elif method == "edgecount":
                    from isgad.baselines.edgecount import EdgeCountMethod

                    ok, p = done("edgecount", rep=False)
                    if not ok:
                        run_method(cfg, ds, es, EdgeCountMethod(), out_path=p)
                elif method == "hadapt":
                    from isgad.baselines.hadapt_adapter import HadaptMethod

                    for tp in (False, True):
                        ok, p = done("hadapt" + ("-prefixes" if tp else ""), rep=False)
                        if not ok:
                            run_method(cfg, ds, es, HadaptMethod(train_on_prefixes=tp), out_path=p)
            print(f"== {stem} done in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
