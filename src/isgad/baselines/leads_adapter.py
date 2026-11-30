"""LEADS (Kiouche, Lagraa, Amrouche & Seba, Pattern Recognition 2021) on ISGAD's graph states.

The prototypes and the training vectors come from the real LEADS engine (``leads-core train``, SPS-C selection of
M = 25 prototype label structures, github.com/AbdErrahmaneKIOUCHE/LEADS); the cluster model from ``leads.clustering``
with the defaults of LEADS's StreamSpot configuration. The embedding of a graph after any number of edges

    E_G[j] = sum_v deg(v) / (2 |E|) * sim(LS_v, p_j),   sim = 1 - d(LS_v, p_j) / (1 + max out-degree + max in-degree)

is recomputed here with the same incremental update as the engine (the label-structure distances change by -1, 0
or +1 per edge; ``leads/core/embedding.cpp``), which makes it possible to score graphs truncated to any length.

* :class:`LeadsFeatures`: the embedding, usable with ISGAD's detectors;
* :class:`LeadsMethod`: the original LEADS detector (distance to the nearest cluster centre; anomaly when it exceeds
  that cluster's threshold).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
from numba import njit, types
from numba.typed import Dict as NDict

from ..data import EdgeStream
from ..features import StateFeatures

__all__ = ["LeadsFeatures", "LeadsMethod", "leads_core"]

DEFAULT_EDGES = Path("data/streamspot-dataset-001.tsv")
_I64 = types.int64


def leads_core() -> Path:
    """The LEADS C++ engine: $LEADS_CORE, else the one of the installed `leads` package, else `leads-core` on PATH."""
    import shutil

    env = os.environ.get("LEADS_CORE")
    if env:
        return Path(env)
    try:
        from leads.core import core_binary

        return Path(core_binary())
    except Exception:  # pragma: no cover
        found = shutil.which("leads-core")
        if found:
            return Path(found)
        raise FileNotFoundError("leads-core not found: build LEADS (make) or set LEADS_CORE")


def read_prototypes(path: Path, labels: Sequence[str]):
    """prototypes.tsv of leads-core -> (types (M,), out counts (M, L), in counts (M, L)) on the EdgeStream labels."""
    index = {s: i for i, s in enumerate(labels)}
    types_, outs, ins = [], [], []
    L = len(labels)
    for line in open(path):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        out = np.zeros(L, dtype=np.int64)
        inn = np.zeros(L, dtype=np.int64)
        for field, arr in ((f[3], out), (f[4], inn)):
            if field != "-":
                for item in field.split():
                    lab, c = item.rsplit(":", 1)
                    arr[index[lab]] += int(c)
        assert out.sum() == int(f[1]) and inn.sum() == int(f[2])
        types_.append(index[f[0]])
        outs.append(out)
        ins.append(inn)
    return np.array(types_, dtype=np.int64), np.vstack(outs), np.vstack(ins)


@njit(cache=True)
def _leads_pass(src, st, dst, dt, et, record, L, ptype, pout, pin):
    """E_G after record[r] edges (LEADS embedding), one incremental pass over the edges."""
    M = ptype.size
    R = record.size
    out = np.zeros((R, M))
    n_max = src.size + dst.size + 1
    vmap = NDict.empty(key_type=_I64, value_type=_I64)
    vtype = np.zeros(n_max, dtype=np.int64)
    vout = np.zeros((n_max, L), dtype=np.int64)
    vin = np.zeros((n_max, L), dtype=np.int64)
    dout = np.zeros(n_max, dtype=np.int64)
    din = np.zeros(n_max, dtype=np.int64)
    dist = np.zeros((n_max, M), dtype=np.int64)
    pd_out = pout.sum(axis=1)
    pd_in = pin.sum(axis=1)
    W = np.zeros(M)
    nv = 0
    r = 0
    for k in range(src.size + 1):
        while r < R and record[r] == k:
            if k > 0:
                for j in range(M):
                    out[r, j] = W[j] / (2.0 * k)
            r += 1
        if k == src.size:
            break
        lab = et[k]
        for side in range(2):
            outgoing = side == 0
            x = src[k] if outgoing else dst[k]
            t = st[k] if outgoing else dt[k]
            if x not in vmap:
                i = nv
                vmap[x] = i
                nv += 1
                vtype[i] = t
                if outgoing:
                    vout[i, lab] = 1
                    dout[i] = 1
                else:
                    vin[i, lab] = 1
                    din[i] = 1
                for j in range(M):
                    d = 1 if ptype[j] != t else 0
                    # out side
                    common = 0
                    for l in range(L):
                        a = vout[i, l]
                        b = pout[j, l]
                        common += a if a < b else b
                    d += max(dout[i], pd_out[j]) - common
                    common = 0
                    for l in range(L):
                        a = vin[i, l]
                        b = pin[j, l]
                        common += a if a < b else b
                    d += max(din[i], pd_in[j]) - common
                    dist[i, j] = d
                    norm = 1.0 + max(dout[i], pd_out[j]) + max(din[i], pd_in[j])
                    W[j] += 1.0 - d / norm  # degree 1
                continue
            i = vmap[x]
            old_deg = dout[i] + din[i]
            new_deg = old_deg + 1
            no = dout[i] + (1 if outgoing else 0)
            ni = din[i] + (0 if outgoing else 1)
            for j in range(M):
                old_sim = 1.0 - dist[i, j] / (1.0 + max(dout[i], pd_out[j]) + max(din[i], pd_in[j]))
                if outgoing:
                    delta = (1 if dout[i] >= pd_out[j] else 0) - (1 if vout[i, lab] < pout[j, lab] else 0)
                else:
                    delta = (1 if din[i] >= pd_in[j] else 0) - (1 if vin[i, lab] < pin[j, lab] else 0)
                dist[i, j] += delta
                new_sim = 1.0 - dist[i, j] / (1.0 + max(no, pd_out[j]) + max(ni, pd_in[j]))
                W[j] += new_deg * new_sim - old_deg * old_sim
            if outgoing:
                vout[i, lab] += 1
                dout[i] += 1
            else:
                vin[i, lab] += 1
                din[i] += 1
    return out


class LeadsFeatures(StateFeatures):
    name = "leads"

    def __init__(self, M: int = 25, edges_path: Path = DEFAULT_EDGES, workdir: Optional[Path] = None):
        self.M = int(M)
        self.edges_path = Path(edges_path)
        self.workdir = workdir
        self.seed = 0
        self.ptype = self.pout = self.pin = None
        self.train_vectors: Dict[int, np.ndarray] = {}

    def describe(self):
        return {"name": self.name, "M": self.M, "seed": self.seed}

    def fit(self, es, train, groups, seed=0):
        """Runs `leads-core train` on the training graphs (class = benign activity, as in LEADS)."""
        self.seed = int(seed)
        cls_of = {}
        for c, (_, gids) in enumerate(groups.items()):
            for g in gids:
                cls_of[int(g)] = c
        work = Path(self.workdir or tempfile.mkdtemp(prefix="isgad_leads_"))
        work.mkdir(parents=True, exist_ok=True)
        tr = work / "train_gids.tsv"
        with open(tr, "w") as fh:
            fh.write("# gid\tclass\n")
            fh.writelines(f"{g}\t{cls_of.get(int(g), 0)}\n" for g in sorted(train))
        subprocess.run([str(leads_core()), "train", "--edges", str(self.edges_path), "--train-gids", str(tr),
                        "--M", str(self.M), "--median-sample", "0", "--seed", str(self.seed),
                        "--prototypes-out", str(work / "prototypes.tsv"),
                        "--vectors-out", str(work / "train_vectors.tsv")],
                       check=True, capture_output=True)
        self.ptype, self.pout, self.pin = read_prototypes(work / "prototypes.tsv", es.labels)
        data = np.loadtxt(work / "train_vectors.tsv", ndmin=2)
        self.train_vectors = {int(r[0]): r[1:] for r in data}
        self.work = work
        return self

    def transform(self, es, record):
        out = {}
        for g, r in record.items():
            r = np.unique(np.asarray(r, dtype=np.int64))
            n = int(r.max()) if r.size else 0
            s, st, d, dt, et = es.edges(g, n)
            out[g] = _leads_pass(s.astype(np.int64), st.astype(np.int64), d.astype(np.int64),
                                 dt.astype(np.int64), et.astype(np.int64), r, es.L, self.ptype, self.pout, self.pin)
        return out


class LeadsMethod:
    """The original LEADS detector on graph states: score = distance to the nearest cluster centre (LEADS's
    evaluation.score = "distance"), alarm when it exceeds the threshold of that cluster."""

    name = "leads"

    def __init__(self, M: int = 25, edges_path: Path = DEFAULT_EDGES, workdir: Optional[Path] = None):
        self.features = LeadsFeatures(M, edges_path, workdir)  # edges_path: the file read by leads-core
        self.model = None

    def describe(self):
        return {"name": self.name, **self.features.describe(), "clustering": "leads defaults (k 3-19, n_init 30, "
                "max_iter 1000, num_devs 3, threshold cluster, reference medoid)"}

    def fit(self, es, train, groups, seed=0):
        from leads import clustering

        f = self.features.fit(es, train, groups, seed)
        gids = np.array(sorted(f.train_vectors))
        # training vectors recomputed on the same edge stream as the test graphs (equal to leads-core's output on
        # the original stream, up to 1e-13; required when `es` is a projection of the file read by leads-core)
        X = np.vstack([f.transform(es, {int(g): np.array([es.num_edges(int(g))])})[int(g)][0] for g in gids])
        self.model = clustering.fit(gids, X, k_min=3, k_max=19, n_init=30, max_iter=1000, num_devs=3.0,
                                    threshold="cluster", threshold_reference="medoid", seed=int(seed))
        return self

    def _dist(self, X):
        D = np.linalg.norm(X[:, None, :] - self.model.centroids[None, :, :], axis=2)
        c = np.argmin(D, axis=1)
        return D[np.arange(len(X)), c], c

    def score_records(self, es, record):
        self._last = {}
        X = self.features.transform(es, record)
        out = {}
        for g, x in X.items():
            d, c = self._dist(x)
            out[g] = d
            self._last[g] = d > self.model.effective_thresholds()[c]
        return out

    def alarm_records(self, es, record):
        return {g: self._last[g] for g in record}

    def threshold(self, n):  # not used for decisions (per-cluster thresholds); kept for the interface
        return np.full(np.shape(n), np.inf)
