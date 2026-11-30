import numpy as np

from isgad.ilof import static_lof
from isgad.online import OnlineStageLOF


def test_online_stage_lof_matches_static_on_distinct_points(rng):
    k = 4
    db = OnlineStageLOF(k=k)
    pts = {}
    for step in range(300):
        stage = int(rng.integers(2))
        if pts and rng.random() < 0.3:
            key = list(pts)[int(rng.integers(len(pts)))]
            db.delete(pts[key][0], key)
            del pts[key]
        else:
            key = step
            x = rng.integers(0, 5, size=2).astype(float)  # many duplicates
            db.insert(stage, key, x)
            pts[key] = (stage, x)
        for s in (0, 1):
            keys = [kk for kk, (st, _) in pts.items() if st == s]
            distinct = {}
            for kk in keys:  # distinct points in order of first insertion still present
                distinct.setdefault(pts[kk][1].tobytes(), pts[kk][1])
            if len(distinct) <= k:
                assert all(np.isnan(db.value(s, kk)) for kk in keys)
                continue
            d = db._get(s)
            order = sorted(distinct, key=lambda b: d.lof._s.stamp[d.lof._key2slot[b]])
            ref = dict(zip(order, static_lof(np.vstack([distinct[b] for b in order]), k)))
            for kk in keys:
                assert abs(db.value(s, kk) - ref[pts[kk][1].tobytes()]) < 1e-9
