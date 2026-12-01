"""ProvMirage Host-based Penetration dataset (Zhang, Luo & Zhou, Zenodo 2026, doi:10.5281/zenodo.23086500,
CC-BY-4.0).

Linux Audit + SPADE provenance of an Ubuntu 24.04 host running four vulnerable services, attacked from a Kali host
(reconnaissance and exploitation). About 33 minutes of benign activity and two attack runs are cut into 125 benign
and 25 attack graphs of 5,000-7,000 edges (``Host-based Penetration Dataset/{benign,attack}/*.json`` in the archive
``host.zip``; one JSON file per graph with typed nodes and edges, edge time and event id, and benign (0) / attack
(1) / ambiguous (-1) labels on every edge).

:func:`convert` reads the archive (without extracting it) and writes the ISGAD edge file
``data/provmirage_host.tsv`` (``src, src_type, dst, dst_type, edge_type, gid``):

* edges in (time, event id) order (stable; this is the order of the files), from ``raw_from`` to ``raw_to`` (the
  direction recorded by SPADE; reversing every edge of every graph leaves d_B unchanged);
* vertex type ``<type>/<subtype>`` (``Process`` has no subtype), edge type ``<type>/<operation>``, spaces replaced
  by ``_``;
* vertices renumbered 0..n-1 per graph in order of first appearance;
* gids: benign graphs 0-124 (``benign_000`` ... ``benign_124``, which is also their time order), attack graphs
  125-149 (``attack_000_*`` ... ``attack_024_*``).

The per-edge labels of the attack graphs are written to ``data/provmirage_host_edge_labels.tsv`` (gid, edge index
in the edge file, is_attack_edge, ambiguous) for time-to-detection measurements, and the graph metadata (file,
time range, attack run, first attack edge) to ``data/provmirage_host_gids.tsv``.

The graphs are consecutive slices of a few traces: random folds put temporally adjacent slices on both sides.
``host(fold=k, blocked=True)`` uses folds of 25 consecutive benign graphs instead.
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..data import Dataset, GraphClass
from .unicorn import sha256

__all__ = ["N_BENIGN", "N_ATTACK", "ATTACK_OFFSET", "ATTACK_RUN", "ZIP_SHA256", "folds", "host", "read_graph",
           "convert"]

N_BENIGN = 125
N_ATTACK = 25
ATTACK_OFFSET = N_BENIGN
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ZIP = ROOT / "data" / "raw" / "provmirage" / "host.zip"
ZIP_SHA256 = "f20b927081ef049002e29205e51a9287f5b4df4896d30024f8ddad1aa6fbfd53"
PREFIX = "Host-based Penetration Dataset/"
# attack run of every attack graph (file attack_<i>_attack_<run>.json -> gid 125 + i)
_RUN2 = {1, 3, 5, 7, 9, 11, 13}
ATTACK_RUN = {ATTACK_OFFSET + i: ("attack_002" if i in _RUN2 else "attack_001") for i in range(N_ATTACK)}


def default_paths() -> Dict[str, Path]:
    d = ROOT / "data"
    return {"edges": d / "provmirage_host.tsv", "gids": d / "provmirage_host_gids.tsv",
            "labels": d / "provmirage_host_edge_labels.tsv"}


# ------------------------------------------------------------------------------------------------ dataset ---
def folds(n_folds: int = 5, seed: int = 0, blocked: bool = False) -> List[List[int]]:
    """Benign test graphs of every fold: a seeded permutation cut into n_folds parts, or (blocked) n_folds blocks of
    consecutive benign graphs (time order)."""
    order = np.arange(N_BENIGN) if blocked else np.random.default_rng([int(seed), 5]).permutation(N_BENIGN)
    return [sorted(int(g) for g in part) for part in np.array_split(order, n_folds)]


def host(fold: Optional[int] = None, n_folds: int = 5, seed: int = 0, blocked: bool = False) -> Dataset:
    """Host-based Penetration set: benign graphs 0-124, attack graphs 125-149 (two attack runs). With `fold`, the
    training graphs are fixed to the 100 benign graphs outside that fold (test = 25 benign + 25 attack graphs)."""
    runs = sorted(set(ATTACK_RUN.values()))
    classes = [GraphClass("benign", tuple(range(N_BENIGN)), False)]
    classes += [GraphClass(r, tuple(g for g, rr in sorted(ATTACK_RUN.items()) if rr == r), True) for r in runs]
    fixed = None
    name = "provmirage-host"
    if fold is not None:
        test = set(folds(n_folds, seed, blocked)[int(fold)])
        fixed = tuple(g for g in range(N_BENIGN) if g not in test)
        name += f"-{'blocked' if blocked else 'fold'}{int(fold)}"
    return Dataset(name, classes, {"ALL": ["benign"]}, fixed)


# ------------------------------------------------------------------------------------------------ parsing ---
def _clean(s: str) -> str:
    return s.replace(" ", "_").replace("\t", "_")


def read_graph(g: dict) -> dict:
    """Edges of one graph (JSON object of the archive) in (time, event id) order: dense vertex ids, type strings,
    edge labels (1 attack, 0 benign, -1 ambiguous) and times."""
    ntype = {}
    for n in g["nodes"]:
        sub = (n.get("attributes") or {}).get("subtype")
        ntype[n["id"]] = _clean(n["type"] + (f"/{sub}" if sub else ""))
    E = g["edges"]

    def event(e):
        s = str(e.get("event_id", ""))
        return int(s) if s.isdigit() else -1

    order = sorted(range(len(E)), key=lambda i: (float(E[i]["time"]), event(E[i]), i))
    vid: Dict[str, int] = {}
    src, dst, st, dt, et, lab, tm = [], [], [], [], [], [], []
    missing = 0
    for i in order:
        e = E[i]
        a, b = e["raw_from"], e["raw_to"]
        for x in (a, b):
            if x not in vid:
                vid[x] = len(vid)
            if x not in ntype:
                missing += 1
        src.append(vid[a])
        dst.append(vid[b])
        st.append(ntype.get(a, "unknown"))
        dt.append(ntype.get(b, "unknown"))
        et.append(_clean(f"{e['type']}/{e.get('operation')}"))
        lab.append(int(e.get("label", 0)))
        tm.append(float(e["time"]))
    return {"src": np.array(src, dtype=np.int64), "dst": np.array(dst, dtype=np.int64), "src_type": st,
            "dst_type": dt, "e_type": et, "label": np.array(lab, dtype=np.int64), "time": np.array(tm),
            "num_vertices": len(vid), "missing_endpoint_types": missing, "in_file_order": order == list(range(len(E)))}


def _members(z: zipfile.ZipFile, kind: str) -> List[str]:
    return sorted(n for n in z.namelist() if n.startswith(f"{PREFIX}{kind}/") and n.endswith(".json")
                  and not os.path.basename(n).startswith("._"))


def convert(zip_path: Path = DEFAULT_ZIP, out: Optional[Path] = None, check_sha: bool = True) -> dict:
    """Converts host.zip into data/provmirage_host.tsv, _gids.tsv and _edge_labels.tsv (or into `out`)."""
    t0 = time.perf_counter()
    zip_path = Path(zip_path)
    zsha = sha256(zip_path)
    if check_sha and zsha != ZIP_SHA256:
        raise ValueError(f"{zip_path}: SHA-256 {zsha}, expected {ZIP_SHA256}")
    paths = default_paths()
    if out is not None:
        paths = {k: Path(out) / p.name for k, p in paths.items()}
    paths["edges"].parent.mkdir(parents=True, exist_ok=True)
    meta = []
    vtypes, etypes = set(), set()
    with zipfile.ZipFile(zip_path) as z, open(paths["edges"], "w") as fe, open(paths["labels"], "w") as fl:
        benign, attack = _members(z, "benign"), _members(z, "attack")
        if len(benign) != N_BENIGN or len(attack) != N_ATTACK:
            raise ValueError(f"expected {N_BENIGN} benign and {N_ATTACK} attack graphs, found {len(benign)} and "
                             f"{len(attack)}")
        fl.write("gid\tedge\tis_attack_edge\tambiguous\n")
        for gid, name in enumerate(benign + attack):
            g = json.loads(z.read(name))
            r = read_graph(g)
            is_att = gid >= ATTACK_OFFSET
            if is_att and ATTACK_RUN[gid] not in name:
                raise ValueError(f"{name}: attack run differs from ATTACK_RUN[{gid}]")
            fe.writelines(f"{s}\t{a}\t{d}\t{b}\t{e}\t{gid}\n" for s, a, d, b, e in
                          zip(r["src"].tolist(), r["src_type"], r["dst"].tolist(), r["dst_type"], r["e_type"]))
            if is_att:
                fl.writelines(f"{gid}\t{i}\t{int(v == 1)}\t{int(v == -1)}\n" for i, v in enumerate(r["label"].tolist()))
            vtypes.update(r["src_type"])
            vtypes.update(r["dst_type"])
            etypes.update(r["e_type"])
            hit = np.flatnonzero(r["label"] == 1)
            meta.append({"gid": gid, "class": ATTACK_RUN[gid] if is_att else "benign",
                         "file": os.path.basename(name), "edges": int(r["src"].size), "vertices": r["num_vertices"],
                         "t_start": float(r["time"].min()), "t_end": float(r["time"].max()),
                         "attack_edges": int(hit.size), "ambiguous_edges": int((r["label"] == -1).sum()),
                         "first_attack_edge": int(hit[0]) if hit.size else -1,
                         "missing_endpoint_types": r["missing_endpoint_types"], "in_file_order": r["in_file_order"]})
    cols = ["gid", "class", "file", "edges", "vertices", "t_start", "t_end", "attack_edges", "ambiguous_edges",
            "first_attack_edge"]
    with open(paths["gids"], "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in meta:
            fh.write("\t".join(f"{r[c]:.3f}" if c.startswith("t_") else str(r[c]) for c in cols) + "\n")
    E = np.array([r["edges"] for r in meta])
    V = np.array([r["vertices"] for r in meta])
    att = np.array([r["gid"] >= ATTACK_OFFSET for r in meta])
    return {
        "dataset": "provmirage-host", "doi": "10.5281/zenodo.23086500", "zip_sha256": zsha, "graphs": len(meta),
        "edges": int(E.sum()), "vertices": int(V.sum()), "vertex_types": len(vtypes), "edge_types": len(etypes),
        "edges_benign_mean": float(E[~att].mean()), "edges_attack_mean": float(E[att].mean()),
        "edges_benign_median": float(np.median(E[~att])), "edges_attack_median": float(np.median(E[att])),
        "vertices_benign_mean": float(V[~att].mean()), "vertices_attack_mean": float(V[att].mean()),
        "attack_edges": int(sum(r["attack_edges"] for r in meta)),
        "ambiguous_edges": int(sum(r["ambiguous_edges"] for r in meta)),
        "missing_endpoint_types": int(sum(r["missing_endpoint_types"] for r in meta)),
        "graphs_not_in_file_order": int(sum(not r["in_file_order"] for r in meta)),
        "files": {k: str(p) for k, p in paths.items()},
        "bytes": {k: os.path.getsize(p) for k, p in paths.items()},
        "sha256": {k: sha256(p) for k, p in paths.items()},
        "seconds": time.perf_counter() - t0,
    }
