"""UNICORN supply-chain APT datasets SC-1 (wget) and SC-2 (Shellshock) (Han, Pasquier, Bates, Mickens & Seltzer,
NDSS 2020).

Whole-system CamFlow provenance graphs of a continuous-integration server: 125 benign graphs and 25 graphs of a
supply-chain attack (SC-1: trojaned wget 1.17, CVE-2016-4971; SC-2: Shellshock, CVE-2014-6271). The edge lists
pre-processed by the UNICORN authors are Git LFS objects of github.com/margoseltzer/camflow-apt-new-label (SC-1)
and github.com/margoseltzer/shellshock-apt-new-label (SC-2): ``attack/camflow-attack-{0,1,2}.gz.tar`` and
``benign/camflow-benign-{0..12}.gz.tar``, gzip-compressed tar archives of 10 (last archive: 5) graphs each, one
text file per graph (``camflow-attack.txt.<i>``, ``camflow-benign.txt.<i>`` or ``camflow-normal.txt.<i>``), one
edge per line::

    <src hash> \\t <dst hash> \\t <src type hash>:<dst type hash>:<edge type hash>:<logical timestamp> \\t

Lines are not in stream order. :func:`convert` writes one ISGAD edge file per scenario (``src, src_type, dst,
dst_type, edge_type, gid``, see :mod:`isgad.data`):

* the edges of every graph are sorted by logical timestamp (stable; the timestamps are unique in every graph);
* vertices are renumbered 0..n-1 per graph in order of first appearance;
* vertex types become ``v<k>`` and edge types ``e<k>``, k being the rank of the hash among the hashes of that kind
  in the scenario (the map is written next to the edge file);
* graph ``camflow-benign.txt.<i>`` (or ``camflow-normal.txt.<i>``) gets gid i (0-124) and ``camflow-attack.txt.<i>``
  gid 125 + i (125-149).

:func:`sc1` / :func:`sc2` return the :class:`isgad.data.Dataset`. The protocol of UNICORN is a 5-fold
cross-validation on the benign graphs: train on 100 benign graphs, test on the 25 others and the 25 attack graphs
(:func:`folds`, ``sc1(fold=k)``).
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import re
import shutil
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ..data import Dataset, GraphClass

__all__ = ["SCENARIOS", "N_BENIGN", "N_ATTACK", "ATTACK_OFFSET", "folds", "dataset", "sc1", "sc2", "parse_edge_list",
           "read_archive", "member_gid", "convert", "sha256"]

N_BENIGN = 125
N_ATTACK = 25
ATTACK_OFFSET = N_BENIGN
ROOT = Path(__file__).resolve().parents[3]
RAW_ROOT = ROOT / "data" / "raw" / "unicorn"


@dataclass(frozen=True)
class Scenario:
    key: str
    repository: str
    attack: str  # name of the attack class
    sizes: Dict[str, int]  # expected byte size of every archive (Git LFS pointers)


_SC1_SIZES = {
    "attack/camflow-attack-0.gz.tar": 113517204, "attack/camflow-attack-1.gz.tar": 111460205,
    "attack/camflow-attack-2.gz.tar": 57528557, "benign/camflow-benign-0.gz.tar": 117288478,
    "benign/camflow-benign-1.gz.tar": 116721073, "benign/camflow-benign-2.gz.tar": 115686363,
    "benign/camflow-benign-3.gz.tar": 119315076, "benign/camflow-benign-4.gz.tar": 117315152,
    "benign/camflow-benign-5.gz.tar": 119318592, "benign/camflow-benign-6.gz.tar": 118058416,
    "benign/camflow-benign-7.gz.tar": 113277880, "benign/camflow-benign-8.gz.tar": 113784307,
    "benign/camflow-benign-9.gz.tar": 114793853, "benign/camflow-benign-10.gz.tar": 112901750,
    "benign/camflow-benign-11.gz.tar": 111590562, "benign/camflow-benign-12.gz.tar": 57227390,
}
_SC2_SIZES = {
    "attack/camflow-attack-0.gz.tar": 112471485, "attack/camflow-attack-1.gz.tar": 108406752,
    "attack/camflow-attack-2.gz.tar": 54427817, "benign/camflow-benign-0.gz.tar": 108935369,
    "benign/camflow-benign-1.gz.tar": 109705652, "benign/camflow-benign-2.gz.tar": 106932824,
    "benign/camflow-benign-3.gz.tar": 106451603, "benign/camflow-benign-4.gz.tar": 106635562,
    "benign/camflow-benign-5.gz.tar": 106809217, "benign/camflow-benign-6.gz.tar": 106546384,
    "benign/camflow-benign-7.gz.tar": 106120490, "benign/camflow-benign-8.gz.tar": 104866918,
    "benign/camflow-benign-9.gz.tar": 106850044, "benign/camflow-benign-10.gz.tar": 104798932,
    "benign/camflow-benign-11.gz.tar": 105786147, "benign/camflow-benign-12.gz.tar": 49142134,
}
SCENARIOS = {
    "sc1": Scenario("sc1", "margoseltzer/camflow-apt-new-label", "wget", _SC1_SIZES),
    "sc2": Scenario("sc2", "margoseltzer/shellshock-apt-new-label", "shellshock", _SC2_SIZES),
}


def default_paths(key: str) -> Dict[str, Path]:
    """Edge file, gid map and type map of a scenario in data/."""
    d = ROOT / "data"
    return {"edges": d / f"unicorn_{key}.tsv", "gids": d / f"unicorn_{key}_gids.tsv",
            "types": d / f"unicorn_{key}_types.tsv"}


# ------------------------------------------------------------------------------------------------ dataset ---
def folds(n_folds: int = 5, seed: int = 0, n_benign: int = N_BENIGN) -> List[List[int]]:
    """Benign test graphs of every fold of the UNICORN protocol (a seeded permutation of the benign gids cut into
    n_folds equal parts; the other benign graphs of a fold are its training graphs)."""
    perm = np.random.default_rng([int(seed), 5]).permutation(n_benign)
    return [sorted(int(g) for g in part) for part in np.array_split(perm, n_folds)]


def dataset(key: str, fold: Optional[int] = None, n_folds: int = 5, seed: int = 0) -> Dataset:
    """SC-1 or SC-2: benign graphs 0-124, attack graphs 125-149. With `fold`, the training graphs are fixed to the
    100 benign graphs outside that fold (UNICORN protocol: test = 25 benign graphs + the 25 attack graphs)."""
    sc = SCENARIOS[key]
    classes = [GraphClass("benign", tuple(range(N_BENIGN)), False),
               GraphClass(sc.attack, tuple(range(ATTACK_OFFSET, ATTACK_OFFSET + N_ATTACK)), True)]
    fixed = None
    name = f"unicorn-{key}"
    if fold is not None:
        test = set(folds(n_folds, seed)[int(fold)])
        fixed = tuple(g for g in range(N_BENIGN) if g not in test)
        name += f"-fold{int(fold)}"
    return Dataset(name, classes, {"ALL": ["benign"]}, fixed)


def sc1(fold: Optional[int] = None, n_folds: int = 5, seed: int = 0) -> Dataset:
    """UNICORN SC-1 (wget supply-chain attack). Edges: data/unicorn_sc1.tsv."""
    return dataset("sc1", fold, n_folds, seed)


def sc2(fold: Optional[int] = None, n_folds: int = 5, seed: int = 0) -> Dataset:
    """UNICORN SC-2 (Shellshock supply-chain attack). Edges: data/unicorn_sc2.tsv."""
    return dataset("sc2", fold, n_folds, seed)


# ------------------------------------------------------------------------------------------------ parsing ---
_MEMBER = re.compile(r"camflow-(benign|normal|attack)\.txt\.(\d+)$")


def member_gid(name: str) -> Optional[int]:
    """gid of an archive member (None for logs and macOS metadata files)."""
    base = os.path.basename(name)
    if base.startswith("._"):
        return None
    m = _MEMBER.match(base)
    if m is None:
        return None
    i = int(m.group(2))
    return ATTACK_OFFSET + i if m.group(1) == "attack" else i


def parse_edge_list(raw: bytes) -> dict:
    """Parses one UNICORN edge list. Returns the edges in logical-time order: dense vertex ids ``src``, ``dst``
    (int64, order of first appearance), type hashes ``src_type``, ``dst_type``, ``e_type`` (uint64), timestamps
    ``ts`` and counters (skipped lines, duplicated timestamps, vertices whose type changes)."""
    import pyarrow as pa
    import pyarrow.csv as pacsv

    skipped = [0]

    def skip(row):
        skipped[0] += 1
        return "skip"

    data = raw.replace(b"\t\n", b"\n").replace(b":", b"\t")
    names = ["s", "d", "st", "dt", "et", "ts"]
    u64 = pa.uint64()
    tab = pacsv.read_csv(
        pa.py_buffer(data),
        read_options=pacsv.ReadOptions(column_names=names, block_size=1 << 26),
        parse_options=pacsv.ParseOptions(delimiter="\t", invalid_row_handler=skip),
        convert_options=pacsv.ConvertOptions(column_types={"s": u64, "d": u64, "st": u64, "dt": u64, "et": u64,
                                                           "ts": pa.int64()}))
    col = {n: tab.column(n).to_numpy() for n in names}
    order = np.argsort(col["ts"], kind="stable")
    col = {n: v[order] for n, v in col.items()}
    E = order.size
    # dense vertex ids in order of first appearance (source before destination within an edge)
    ends = np.empty(2 * E, dtype=np.uint64)
    ends[0::2] = col["s"]
    ends[1::2] = col["d"]
    types = np.empty(2 * E, dtype=np.uint64)
    types[0::2] = col["st"]
    types[1::2] = col["dt"]
    uniq, first, inv = np.unique(ends, return_index=True, return_inverse=True)
    rank = np.empty(uniq.size, dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(uniq.size)
    dense = rank[inv]
    # one type per vertex: the type of its first appearance (counted when an edge disagrees)
    vtype = types[first]
    conflicts = types != vtype[inv]
    n_conflict_vertices = int(np.unique(inv[conflicts]).size) if conflicts.any() else 0
    if conflicts.any():
        types = vtype[inv]
    ts = col["ts"]
    return {"src": dense[0::2].copy(), "dst": dense[1::2].copy(), "src_type": types[0::2].copy(),
            "dst_type": types[1::2].copy(), "e_type": col["et"], "ts": ts,
            "num_vertices": int(uniq.size), "skipped_lines": int(skipped[0]),
            "duplicate_ts": int(E - np.unique(ts).size) if E else 0, "type_conflict_vertices": n_conflict_vertices}


def read_archive(path: Path) -> Iterator[Tuple[str, int, dict]]:
    """(member name, gid, parsed edges) of every graph of a .gz.tar archive."""
    with tarfile.open(path, "r:gz") as tf:
        for info in tf:
            if not info.isfile():
                continue
            gid = member_gid(info.name)
            if gid is None:
                continue
            raw = tf.extractfile(info).read()
            yield info.name, gid, parse_edge_list(raw)


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------- conversion ---
def _parse_archive(task) -> List[dict]:
    """Worker: parses one archive, stores every graph as .npz in tmp, returns the per-graph metadata."""
    rel, path, tmp = task
    out = []
    for member, gid, g in read_archive(Path(path)):
        np.savez(Path(tmp) / f"{gid}.npz", **{k: g[k] for k in ("src", "dst", "src_type", "dst_type", "e_type")})
        out.append({"gid": gid, "archive": rel, "member": os.path.basename(member), "edges": int(g["src"].size),
                    "vertices": g["num_vertices"], "ts_min": int(g["ts"].min()) if g["ts"].size else 0,
                    "ts_max": int(g["ts"].max()) if g["ts"].size else 0, "skipped_lines": g["skipped_lines"],
                    "duplicate_ts": g["duplicate_ts"], "type_conflict_vertices": g["type_conflict_vertices"],
                    "vtypes": np.unique(np.concatenate([g["src_type"], g["dst_type"]])),
                    "etypes": np.unique(g["e_type"])})
    return out


def convert(key: str, raw_root: Path = RAW_ROOT, out: Optional[Path] = None, workers: int = 4,
            tmp_dir: Optional[Path] = None, check_sizes: bool = True, verbose: bool = True) -> dict:
    """Converts the archives of SC-1 / SC-2 (raw_root/<key>/{attack,benign}/*.gz.tar) into the ISGAD edge file
    data/unicorn_<key>.tsv, the gid map data/unicorn_<key>_gids.tsv and the type map data/unicorn_<key>_types.tsv
    (or into the directory `out`). Returns a summary (counts, checksums)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv

    t0 = time.perf_counter()
    sc = SCENARIOS[key]
    src_dir = Path(raw_root) / key
    paths = default_paths(key)
    if out is not None:
        paths = {k: Path(out) / p.name for k, p in paths.items()}
    archives = []
    for rel, size in sc.sizes.items():
        p = src_dir / rel
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing (Git LFS object of github.com/{sc.repository})")
        if check_sizes and p.stat().st_size != size:
            raise ValueError(f"{p}: {p.stat().st_size} bytes, expected {size} (incomplete download?)")
        archives.append((rel, str(p)))
    archive_sha = {rel: sha256(Path(p)) for rel, p in archives}
    paths["edges"].parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"unicorn_{key}_", dir=tmp_dir or paths["edges"].parent))
    try:
        tasks = [(rel, p, str(tmp)) for rel, p in sorted(archives, key=lambda a: -os.path.getsize(a[1]))]
        meta: List[dict] = []
        if workers <= 1:
            for t in tasks:
                meta += _parse_archive(t)
        else:
            with mp.get_context("fork").Pool(min(workers, len(tasks))) as pool:
                for part in pool.imap_unordered(_parse_archive, tasks):
                    meta += part
                    if verbose:
                        print(f"[unicorn {key}] parsed {part[0]['archive'] if part else '?'} "
                              f"({len(meta)} graphs, {time.perf_counter() - t0:.0f} s)", flush=True)
        meta.sort(key=lambda r: r["gid"])
        gids = [r["gid"] for r in meta]
        expected = list(range(N_BENIGN + N_ATTACK))
        if gids != expected:
            raise ValueError(f"unexpected graph ids: {sorted(set(expected) ^ set(gids))}")
        vh = np.unique(np.concatenate([r.pop("vtypes") for r in meta]))
        eh = np.unique(np.concatenate([r.pop("etypes") for r in meta]))
        vcodes = pa.array([f"v{i}" for i in range(vh.size)])
        ecodes = pa.array([f"e{i}" for i in range(eh.size)])
        vcount = np.zeros(vh.size, dtype=np.int64)
        ecount = np.zeros(eh.size, dtype=np.int64)
        schema = pa.schema([("src", pa.int64()), ("src_type", pa.string()), ("dst", pa.int64()),
                            ("dst_type", pa.string()), ("e_type", pa.string()), ("gid", pa.int64())])
        opts = pacsv.WriteOptions(include_header=False, delimiter="\t", quoting_style="none")
        with pacsv.CSVWriter(str(paths["edges"]), schema, write_options=opts) as writer:
            for r in meta:
                with np.load(tmp / f"{r['gid']}.npz") as z:
                    g = {k: z[k] for k in z.files}
                si = np.searchsorted(vh, g["src_type"])
                di = np.searchsorted(vh, g["dst_type"])
                ei = np.searchsorted(eh, g["e_type"])
                ecount += np.bincount(ei, minlength=eh.size)
                # vertex types counted once per vertex
                n = r["vertices"]
                vt = np.empty(n, dtype=np.int64)
                vt[g["src"]] = si
                vt[g["dst"]] = di
                vcount += np.bincount(vt, minlength=vh.size)
                writer.write_table(pa.table([
                    pa.array(g["src"]), pc.take(vcodes, pa.array(si)), pa.array(g["dst"]),
                    pc.take(vcodes, pa.array(di)), pc.take(ecodes, pa.array(ei)),
                    pa.array(np.full(g["src"].size, r["gid"], dtype=np.int64))], schema=schema))
                if verbose and r["gid"] % 25 == 24:
                    print(f"[unicorn {key}] wrote graphs 0-{r['gid']} ({time.perf_counter() - t0:.0f} s)", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    cols = ["gid", "class", "archive", "member", "edges", "vertices", "ts_min", "ts_max", "skipped_lines",
            "duplicate_ts", "type_conflict_vertices"]
    with open(paths["gids"], "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in meta:
            r["class"] = sc.attack if r["gid"] >= ATTACK_OFFSET else "benign"
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")
    with open(paths["types"], "w") as fh:
        fh.write("code\tkind\thash\tcount\n")
        for i, (h, c) in enumerate(zip(vh, vcount)):
            fh.write(f"v{i}\tvertex\t{int(h)}\t{int(c)}\n")
        for i, (h, c) in enumerate(zip(eh, ecount)):
            fh.write(f"e{i}\tedge\t{int(h)}\t{int(c)}\n")
    E = np.array([r["edges"] for r in meta])
    V = np.array([r["vertices"] for r in meta])
    att = np.array([r["gid"] >= ATTACK_OFFSET for r in meta])
    summary = {
        "scenario": key, "repository": sc.repository, "graphs": len(meta), "edges": int(E.sum()),
        "vertices": int(V.sum()), "vertex_types": int(vh.size), "edge_types": int(eh.size),
        "edges_benign_mean": float(E[~att].mean()), "edges_attack_mean": float(E[att].mean()),
        "vertices_benign_mean": float(V[~att].mean()), "vertices_attack_mean": float(V[att].mean()),
        "edges_min": int(E.min()), "edges_max": int(E.max()),
        "skipped_lines": int(sum(r["skipped_lines"] for r in meta)),
        "duplicate_ts": int(sum(r["duplicate_ts"] for r in meta)),
        "type_conflict_vertices": int(sum(r["type_conflict_vertices"] for r in meta)),
        "files": {k: str(p) for k, p in paths.items()},
        "bytes": {k: os.path.getsize(p) for k, p in paths.items()},
        "sha256": {k: sha256(p) for k, p in paths.items()},
        "archives_sha256": archive_sha,
        "seconds": time.perf_counter() - t0,
    }
    return summary
