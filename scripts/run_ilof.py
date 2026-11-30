"""Experiments where the incremental LOF is needed: benign drift with verified updates, and unsupervised streams.

drift        Train on the GFC activities (gmail, vgame, cnn; 25 % of their graphs). The test stream contains the
             other GFC graphs, all youtube and download graphs (activities never seen in training) and the 200
             attacks, arriving in groups of 50 graphs (LEADS protocol). Three ways of handling the reference
             databases of the stage-wise LOF detector (thresholds: out-of-fold quantiles of the training states,
             fixed for the whole stream):
               frozen   training states only;
               ilof     every benign test graph is verified when it ends and its states are inserted into the
                        databases with the incremental LOF (exact LOF after every insertion); the cost of
                        rebuilding the same databases from scratch after every verification is also measured;
               periodic the same verified graphs, databases rebuilt from scratch (batch) every R snapshots.
             Metrics are computed on the graphs that are still growing (a complete benign graph is verified and
             no longer scored): per-snapshot FPR on the known and on the new activities, FNR, AUC; attacks
             detected before they end; cost of the updates.

unsup        No training graphs. A stream of benign graphs with a fraction r of attack graphs (both campaigns, in
             equal numbers); every graph state is inserted into the database of its stage when the graph reaches
             it, and its score is its own LOF, kept exact by ILOF while other states arrive. The m prototypes of
             the GED embedding are drawn at random among the benign graphs (the only use of labels). Reports the
             AUC / AP of the score of every graph when it completes (online), of its score at the end of the
             stream (retrospective), along the stream, for several representations, and the cost of ILOF.

    python scripts/run_ilof.py drift --seeds 0 1 2 --out results/ilof
    python scripts/run_ilof.py unsup --rates 0.01 0.02 0.05 0.1 --seeds 0 1 2 --out results/ilof
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isgad.data import load_edges, streamspot  # noqa: E402
from isgad.detectors import StageModel, quantize, stages  # noqa: E402
from isgad.embed import select_prototypes  # noqa: E402
from isgad.evaluation import binary_metrics  # noqa: E402
from isgad.experiment import compute_features, stage_record  # noqa: E402
from isgad.features import GEDFeatures, SizeFeatures, TrivialFeatures  # noqa: E402
from isgad.ilof import static_lof  # noqa: E402
from isgad.online import OnlineStageLOF  # noqa: E402
from isgad.splits import RNG_STREAM, make_split, simulate  # noqa: E402


def _state(X, rec, g, n):
    i = int(np.searchsorted(rec[g], n))
    assert rec[g][i] == n
    return X[g][i]


def drift(es, ds, seed, a, out):
    split = make_split(ds, "GFC", 0.25, seed)
    train = split.train
    known = {g for c in ds.benign_classes("GFC") for g in c.gids}
    benign_all = [g for c in ds.benign_classes("ALL") for g in c.gids]
    test = sorted([g for g in benign_all if g not in set(train)] + [g for c in ds.attack_classes() for g in c.gids])
    y = np.array([ds.is_attack(g) for g in test])
    new = np.array([(not ds.is_attack(g)) and g not in known for g in test])
    groups = {c.name: [g for g in train if g in set(c.gids)] for c in ds.benign_classes("GFC")}
    feat = GEDFeatures(m=a.m, kind=a.kind, workers=a.workers)
    feat.fit(es, train, groups, seed)
    grid = stages(max(es.num_edges(g) for g in train + test))
    rec = stage_record(es, train + test, grid)
    X = compute_features(feat, es, rec, Path(a.out) / "cache", f"drift|{seed}")
    lengths = np.array([es.num_edges(g) for g in test])
    tlen = {g: es.num_edges(g) for g in train + test}

    def items(gids):
        return {int(q): [(g, _state(X, rec, g, min(int(q), tlen[g]))) for g in gids] for q in grid}

    # stage thresholds: out-of-fold quantiles of the training states, fixed for the whole stream
    thr = {}
    for q in grid:
        Xq = np.vstack([_state(X, rec, g, min(q, tlen[g])) for g in train])
        thr[int(q)] = StageModel("lof", a.k, a.alpha, 5, seed).fit(Xq, np.array(train)).threshold
    layout = simulate(lengths, a.group_size, 10000, np.random.default_rng([seed, RNG_STREAM]))
    results = {"seed": seed, "train": train, "test": test, "prototypes": feat.prototypes, "features": a.kind, "k": a.k,
               "rebuild_every": a.rebuild_every, "strategies": {}}
    for strategy in ("frozen", "ilof", "periodic"):
        db = OnlineStageLOF(a.k)
        db.bulk(items(train))
        members = list(train)
        pending = []
        t_update = 0.0  # ILOF insertions (ilof) or batch rebuilds (periodic)
        t_rebuild_each = 0.0  # batch rebuild after every verification event (same databases as ILOF)
        n_events = 0
        done_prev = np.zeros(len(test), dtype=bool)
        cache = {}
        rows = []
        ever = np.zeros(len(test), dtype=bool)
        for s in range(layout.seen.shape[0]):
            seen = layout.seen[s]
            complete = seen >= lengths
            newly = [test[i] for i in np.flatnonzero(complete & ~done_prev & ~y)]  # benign graphs verified now
            done_prev = complete
            if newly and strategy == "ilof":
                t = time.perf_counter()
                for g in newly:
                    for q in grid:
                        db.insert(int(q), g, _state(X, rec, g, min(int(q), tlen[g])))
                t_update += time.perf_counter() - t
                members += newly
                n_events += 1
                t = time.perf_counter()
                OnlineStageLOF(a.k).bulk(items(members))  # cost of the equivalent rebuild from scratch
                t_rebuild_each += time.perf_counter() - t
            elif strategy == "periodic":
                pending += newly
                if (s + 1) % a.rebuild_every == 0 and pending:
                    t = time.perf_counter()
                    members += pending
                    pending = []
                    db = OnlineStageLOF(a.k)
                    db.bulk(items(members))
                    t_update += time.perf_counter() - t
            # metrics on the graphs that are still growing (complete benign graphs are verified)
            act = np.flatnonzero((seen > 0) & ~complete)
            if act.size == 0:
                continue
            q = quantize(seen[act], grid)
            sc = np.empty(act.size)
            by_q = {}
            for j, qq in enumerate(q):
                by_q.setdefault(int(qq), []).append(j)
            for qq, js in by_q.items():
                d = db._get(qq)
                ver = (id(d), id(d.lof), d.lof._version if d.lof is not None else -1, len(d.count))
                todo = [j for j in js if (act[j], qq, ver) not in cache]
                if todo:
                    v = db.score(qq, np.vstack([_state(X, rec, test[act[j]], qq) for j in todo]))
                    for j, val in zip(todo, v):
                        cache[(act[j], qq, ver)] = float(val)
                for j in js:
                    sc[j] = cache[(act[j], qq, ver)]
            al = sc > np.array([thr[int(qq)] for qq in q])
            ever[act[al]] = True
            m_known = ~y[act] & ~new[act]
            m_new = new[act]
            rows.append({"edges": int(layout.edges[s]),
                         "fpr_known": float(al[m_known].mean()) if m_known.any() else None,
                         "fpr_new": float(al[m_new].mean()) if m_new.any() else None,
                         "fnr": float((~al[y[act]]).mean()) if y[act].any() else None,
                         "auc": binary_metrics(y[act], al, sc)["auc"]})

        def mean(key, part=slice(None)):
            v = np.array([r[key] for r in rows[part] if r[key] is not None and r[key] == r[key]], dtype=float)
            return float(v.mean()) if v.size else None

        third = len(rows) // 3
        summ = {"fpr_known": mean("fpr_known"), "fpr_new": mean("fpr_new"), "fnr": mean("fnr"), "auc": mean("auc"),
                "fpr_new_last_third": mean("fpr_new", slice(2 * third, None)),
                "attacks_detected": float(ever[y].mean()), "new_benign_ever_alarmed": float(ever[new].mean()),
                "known_benign_ever_alarmed": float(ever[~y & ~new].mean()),
                "update_seconds": t_update, "rebuild_each_seconds": t_rebuild_each if strategy == "ilof" else None,
                "verification_events": n_events if strategy == "ilof" else None}
        results["strategies"][strategy] = {"summary": summ, "rows": rows[:: max(1, len(rows) // 100)]}
        print(f"[drift seed {seed}] {strategy:8s} " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                                         for k, v in summ.items()), flush=True)
    with open(Path(a.out) / f"drift_seed{seed}.json", "w") as fh:
        json.dump(results, fh, indent=1, default=float)


def unsup(es, ds, seed, rates, a, out):
    rng = np.random.default_rng([seed, 11])
    benign = [g for c in ds.benign_classes("ALL") for g in c.gids]
    every = sorted(benign + [g for c in ds.attack_classes() for g in c.gids])
    lengths_all = {g: es.num_edges(g) for g in every}
    grid = stages(max(lengths_all.values()))
    rec = stage_record(es, every, grid)
    # prototypes: m graphs drawn at random among the benign graphs of the host (no attack label is used; at the
    # attack rates studied, a random sample of the stream is benign with high probability)
    protos = [int(g) for g in rng.choice(benign, size=a.m, replace=False)]
    reps = {"ged": GEDFeatures(m=a.m, kind=a.kind, workers=a.workers, prototypes=protos), "size": SizeFeatures(),
            "trivial": TrivialFeatures()}
    feats = {}
    for name, feat in reps.items():
        if name == "ged":
            feat.fit(es, [], {}, seed)
        feats[name] = compute_features(feat, es, rec, Path(a.out) / "cache", f"unsup|{seed}")
    for rate in rates:
        r_rng = np.random.default_rng([seed, 12, int(rate * 1000)])
        n_att = max(2, int(round(rate / (1 - rate) * len(benign))))
        camps = ds.attack_classes()
        attacks = []
        for i, c in enumerate(camps):
            n = n_att // len(camps) + (1 if i < n_att % len(camps) else 0)
            attacks += [int(g) for g in r_rng.choice(list(c.gids), size=n, replace=False)]
        pool = sorted(benign + attacks)
        y = np.array([ds.is_attack(g) for g in pool])
        lengths = np.array([lengths_all[g] for g in pool])
        layout = simulate(lengths, a.group_size, 10000, np.random.default_rng([seed, RNG_STREAM]))
        res = {"seed": seed, "rate": rate, "attacks": attacks, "prototypes": protos, "representations": {}}
        for name, X in feats.items():
            for k in a.ks:
                db = OnlineStageLOF(k)
                stage_of = np.zeros(len(pool), dtype=np.int64)  # last stage inserted per graph
                online = np.full(len(pool), np.nan)  # LOF of each graph when it completes (online score)
                aucs = []
                for s in range(layout.seen.shape[0]):
                    seen = layout.seen[s]
                    act = np.flatnonzero(seen > 0)
                    q = quantize(np.minimum(seen[act], lengths[act]), grid)
                    for i, qq in zip(act, q):
                        if qq > stage_of[i]:
                            for q2 in grid[(grid > stage_of[i]) & (grid <= qq)]:
                                db.insert(int(q2), pool[i], _state(X, rec, pool[i], int(q2)))
                            stage_of[i] = qq
                    for i, qq in zip(act, q):
                        if np.isnan(online[i]) and seen[i] >= lengths[i]:
                            online[i] = db.value(int(qq), pool[i])
                    if s % a.eval_every == 0 or s == layout.seen.shape[0] - 1:
                        sc = np.array([db.value(int(qq), pool[i]) for i, qq in zip(act, q)])
                        ok = ~np.isnan(sc)
                        if ok.sum() > 1 and 0 < y[act][ok].sum() < ok.sum():
                            aucs.append(binary_metrics(y[act][ok], np.zeros(ok.sum(), bool), sc[ok])["auc"])
                # end of the stream: every graph is scored by the LOF of its final state
                fin = np.array([db.value(int(quantize(L, grid)), g) for g, L in zip(pool, lengths)])
                fin = np.nan_to_num(fin, nan=1.0)
                m = binary_metrics(y, np.zeros(len(pool), bool), fin)
                on = binary_metrics(y, np.zeros(len(pool), bool), np.nan_to_num(online, nan=1.0))
                # cost of recomputing the LOF of the largest stage database from scratch
                big = max(db.db.values(), key=lambda d: len(d.count))
                t = time.perf_counter()
                static_lof(np.vstack(list(big.vec.values())), k)
                t_static = time.perf_counter() - t
                r = {"online_auc": on["auc"], "online_ap": on["ap"], "final_auc": m["auc"], "final_ap": m["ap"],
                     "mean_auc_along_stream": float(np.mean(aucs)) if aucs else None,
                     "ilof_seconds": db.seconds, "ilof_operations": db.operations,
                     "static_recompute_seconds_largest_stage": t_static, "largest_stage_points": len(big.count)}
                res["representations"][f"{name}_k{k}"] = r
                print(f"[unsup seed {seed} rate {rate}] {name} k={k}: " +
                      " ".join(f"{kk}={v:.4g}" if isinstance(v, float) else f"{kk}={v}" for kk, v in r.items()),
                      flush=True)
        with open(Path(a.out) / f"unsup_rate{rate}_seed{seed}.json", "w") as fh:
            json.dump(res, fh, indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["drift", "unsup"])
    ap.add_argument("--edges", default="data/streamspot-dataset-001.tsv")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--rates", nargs="+", type=float, default=[0.05])
    ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--k", type=int, default=5, help="drift: LOF neighbours")
    ap.add_argument("--kind", default="both", choices=["norm", "resid", "both"], help="GED features")
    ap.add_argument("--ks", nargs="+", type=int, default=[10, 20, 50])
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--group-size", type=int, default=50)
    ap.add_argument("--rebuild-every", type=int, default=200, help="drift: snapshots between two periodic rebuilds")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--out", default="results/ilof")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    es = load_edges(Path(a.edges), cache_dir=Path(a.cache), verbose=True)
    ds = streamspot()
    for seed in a.seeds:
        if a.experiment == "drift":
            drift(es, ds, seed, a, a.out)
        else:
            unsup(es, ds, seed, a.rates, a, a.out)


if __name__ == "__main__":
    main()
