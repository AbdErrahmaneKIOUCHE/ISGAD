"""Mimicry (evasion) attacks on StreamSpot (Goyal, Han, Wang & Bates, NDSS 2023).

The artefact of the paper (bitbucket.org/sts-lab/mimicry-provenance-generator, folder StreamSpot-Evasion-Graphs,
archive unicornStreamSpot.zip) contains, in StreamSpot format:

* ``allFiles/trainGraphs`` (75 files) and ``allFiles/testGraphs`` (25 files): exact copies of the StreamSpot CNN graphs
  500-574 and 575-599 (same edges, same order);
* ``allFiles/attackGraphs`` (100 files): the StreamSpot drive-by-download attack graphs 300-399;
* ``allFiles/evasion`` (100 files, ~745 k edges each): evasion graphs. Each one contains all the edges of one
  drive-by-download graph (300-399) and all the edges of the CNN graph 574 (a training graph), i.e. the attack is
  hidden inside the largest benign behaviour of the training set (checked by `inspect`).

`load` builds the corresponding dataset on top of the StreamSpot stream: benign CNN graphs keep their StreamSpot ids,
drive-by graphs their ids 300-399, and evasion graph i gets id 1000 + i. The fixed split of the paper trains on CNN
500-574 and tests on CNN 575-599 plus the attack graphs (evasion graphs, or the original drive-by graphs).
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..data import Dataset, EdgeStream, GraphClass

__all__ = ["load", "EVASION_OFFSET", "TRAIN", "TEST"]

EVASION_OFFSET = 1000
TRAIN = list(range(500, 575))
TEST = list(range(575, 600))
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "data" / "raw" / "mimicry"


def _read(path: str, labels: Dict[str, int]):
    import pyarrow.csv as pacsv

    t = pacsv.read_csv(path, read_options=pacsv.ReadOptions(column_names=["s", "st", "d", "dt", "e", "g"]),
                       parse_options=pacsv.ParseOptions(delimiter="\t"))
    cols = []
    for c in ("s", "st", "d", "dt", "e"):
        a = t.column(c).to_numpy(zero_copy_only=False)
        if c in ("st", "dt", "e"):
            a = np.array([labels[x] for x in a.tolist()], dtype=np.int32)
        else:
            a = a.astype(np.int64)
        cols.append(a)
    return cols


def load(streamspot: EdgeStream, root: Path = DEFAULT_ROOT, cache: bool = True) -> Tuple[EdgeStream, Dataset]:
    """EdgeStream with the CNN graphs, the drive-by graphs and the 100 evasion graphs, and the Dataset."""
    root = Path(root)
    evdir = root / "extracted" / "allFiles" / "evasion"
    cpath = root / "cache" / "evasion.npz"
    labels = {s: i for i, s in enumerate(streamspot.labels)}
    if cache and cpath.exists():
        with np.load(cpath) as z:
            ev = {k: z[k] for k in z.files}
    else:
        files = sorted(glob.glob(str(evdir / "*.csv")))
        if not files:
            raise FileNotFoundError(f"no evasion graphs in {evdir} (extract unicornStreamSpot.zip there)")
        parts = [_read(f, labels) for f in files]
        ev = {"offsets": np.concatenate([[0], np.cumsum([p[0].size for p in parts])]).astype(np.int64)}
        for i, c in enumerate(("src", "src_type", "dst", "dst_type", "e_type")):
            ev[c] = np.concatenate([p[i] for p in parts])
        ev["names"] = np.array([int(os.path.basename(f).split(".")[0]) for f in files], dtype=np.int64)
        if cache:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cpath, **ev)
    base = streamspot.subset(list(range(300, 400)) + list(range(500, 600)))
    n_ev = ev["offsets"].size - 1
    gids = np.concatenate([base.gids, EVASION_OFFSET + ev["names"]])
    offsets = np.concatenate([base.offsets, base.offsets[-1] + ev["offsets"][1:]])
    es = EdgeStream(streamspot.labels, gids.astype(np.int64), offsets.astype(np.int64),
                    **{c: np.concatenate([getattr(base, c), ev[c].astype(getattr(base, c).dtype)])
                       for c in ("src", "src_type", "dst", "dst_type", "e_type")})
    ds = Dataset("mimicry", [GraphClass("cnn", tuple(range(500, 600))),
                             GraphClass("drive-by-download", tuple(range(300, 400)), True),
                             GraphClass("evasion", tuple(int(EVASION_OFFSET + i) for i in ev["names"]), True)],
                 {"CNN": ["cnn"]}, fixed_train=tuple(TRAIN))
    assert n_ev == 100
    return es, ds


def inspect(es: EdgeStream) -> List[dict]:
    """For every evasion graph, the StreamSpot graphs whose (src, dst, type) triples it contains."""
    out = []
    keys = {}
    for g in list(range(300, 400)) + [574]:
        s, _, d, _, e = es.edges(g)
        keys[g] = set(zip(s.tolist(), d.tolist(), e.tolist()))
    for g in es.gids[es.gids >= EVASION_OFFSET]:
        s, _, d, _, e = es.edges(int(g))
        k = set(zip(s.tolist(), d.tolist(), e.tolist()))
        contrib = [(h, len(k & keys[h]), len(keys[h])) for h in keys if k & keys[h]]
        out.append({"gid": int(g), "edges": int(s.size), "distinct": len(k), "contains": contrib,
                    "extra": len(k - set().union(*[keys[h] for h, _, _ in contrib]))})
    return out
