"""Edge streams of typed graphs.

Input format (StreamSpot), one edge per line, tab separated::

    <src id> <src type> <dst id> <dst type> <edge type> <graph id>

The file is parsed once with pyarrow (multi-threaded) and the edges are grouped by graph, keeping the stream order
inside each graph; the parsed arrays can be cached as a .npz file. Type symbols (vertex and edge types share one
vocabulary) are mapped to integers 0..L-1.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

__all__ = ["EdgeStream", "GraphClass", "Dataset", "load_edges", "STREAMSPOT", "streamspot", "simple_projection"]

COLUMNS = ["src", "src_type", "dst", "dst_type", "e_type", "gid"]


@dataclass
class EdgeStream:
    """Edges of several graphs; edge i of graph number k is row offsets[k] + i of the arrays."""

    labels: List[str]  # type vocabulary
    gids: np.ndarray  # (G,)
    offsets: np.ndarray  # (G + 1,)
    src: np.ndarray
    src_type: np.ndarray
    dst: np.ndarray
    dst_type: np.ndarray
    e_type: np.ndarray
    index: Dict[int, int] = field(init=False, repr=False)

    def __post_init__(self):
        self.index = {int(g): i for i, g in enumerate(self.gids)}

    @property
    def L(self) -> int:
        return len(self.labels)

    def num_edges(self, gid: int) -> int:
        i = self.index.get(int(gid))
        return 0 if i is None else int(self.offsets[i + 1] - self.offsets[i])

    def edges(self, gid: int, n: Optional[int] = None):
        """(src, src_type, dst, dst_type, e_type) of the first n edges (all if None) of a graph."""
        i = self.index[int(gid)]
        a = self.offsets[i]
        b = self.offsets[i + 1] if n is None else min(self.offsets[i + 1], a + int(n))
        return tuple(getattr(self, k)[a:b] for k in ("src", "src_type", "dst", "dst_type", "e_type"))

    def subset(self, gids: Iterable[int]) -> "EdgeStream":
        keep = [self.index[int(g)] for g in gids if int(g) in self.index]
        rows = np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in keep]) if keep else \
            np.zeros(0, dtype=np.int64)
        sizes = np.array([self.offsets[i + 1] - self.offsets[i] for i in keep], dtype=np.int64)
        return EdgeStream(self.labels, self.gids[keep], np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
                          **{k: getattr(self, k)[rows] for k in ("src", "src_type", "dst", "dst_type", "e_type")})


def simple_projection(es: EdgeStream) -> EdgeStream:
    """Keeps the first occurrence of every (src, dst, edge type) of every graph (parallel edges with the same
    label collapsed): the stream of the underlying simple labelled digraphs."""
    parts = []
    sizes = []
    for i in range(es.gids.size):
        a, b = es.offsets[i], es.offsets[i + 1]
        key = np.stack([es.src[a:b], es.dst[a:b], es.e_type[a:b].astype(np.int64)], axis=1)
        _, first = np.unique(key, axis=0, return_index=True)
        first.sort()
        parts.append(a + first)
        sizes.append(first.size)
    rows = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    return EdgeStream(es.labels, es.gids.copy(), np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
                      **{k: getattr(es, k)[rows] for k in ("src", "src_type", "dst", "dst_type", "e_type")})


def _read(path: Path) -> EdgeStream:
    import pyarrow as pa
    import pyarrow.csv as pacsv

    dict_type = pa.dictionary(pa.int32(), pa.string())
    reader = pacsv.open_csv(
        str(path),
        read_options=pacsv.ReadOptions(column_names=COLUMNS, block_size=1 << 26),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(column_types={
            "src": pa.int64(), "dst": pa.int64(), "gid": pa.int64(),
            "src_type": dict_type, "dst_type": dict_type, "e_type": dict_type}),
    )
    vocab: Dict[str, int] = {}
    parts: Dict[str, List[np.ndarray]] = {c: [] for c in COLUMNS}
    for batch in reader:
        for j, name in enumerate(COLUMNS):
            col = batch.column(j)
            if name.endswith("type"):
                local = np.array([vocab.setdefault(s, len(vocab)) for s in col.dictionary.to_pylist()],
                                 dtype=np.int32)
                values = local[col.indices.to_numpy(zero_copy_only=False)]
            else:
                values = col.to_numpy()
            parts[name].append(values)
    cols = {c: (np.concatenate(parts[c]) if parts[c] else np.zeros(0, dtype=np.int64)) for c in COLUMNS}
    order = np.argsort(cols["gid"], kind="stable")
    gid_sorted = cols["gid"][order]
    gids, starts = np.unique(gid_sorted, return_index=True)
    labels = [""] * len(vocab)
    for s, i in vocab.items():
        labels[i] = s
    return EdgeStream(labels=labels, gids=gids.astype(np.int64),
                      offsets=np.append(starts, gid_sorted.size).astype(np.int64),
                      src=cols["src"][order], src_type=cols["src_type"][order].astype(np.int32),
                      dst=cols["dst"][order], dst_type=cols["dst_type"][order].astype(np.int32),
                      e_type=cols["e_type"][order].astype(np.int32))


def _cache_key(path: Path) -> str:
    st = os.stat(path)
    return hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]


def load_edges(path: Path, cache_dir: Optional[Path] = None, verbose: bool = False) -> EdgeStream:
    """Parses a StreamSpot-format edge file (cached as .npz in cache_dir if given)."""
    path = Path(path)
    t = time.perf_counter()
    source = "file"
    if cache_dir is not None:
        cache = Path(cache_dir) / f"edges_{path.stem}_{_cache_key(path)}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as z:
                es = EdgeStream(labels=[str(x) for x in z["labels"]], **{k: z[k] for k in z.files if k != "labels"})
            source = "cache"
        else:
            es = _read(path)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, labels=np.array(es.labels, dtype=str), gids=es.gids, offsets=es.offsets, src=es.src,
                     src_type=es.src_type, dst=es.dst, dst_type=es.dst_type, e_type=es.e_type)
            source = "file (cached)"
    else:
        es = _read(path)
    if verbose:
        print(f"[data] {es.src.size:,} edges of {es.gids.size} graphs from {source} in "
              f"{time.perf_counter() - t:.1f} s", flush=True)
    return es


@dataclass(frozen=True)
class GraphClass:
    name: str
    gids: tuple
    attack: bool = False


@dataclass
class Dataset:
    """Graph classes (activities) of an edge stream and named subsets of benign activities."""

    name: str
    classes: List[GraphClass]
    subsets: Dict[str, List[str]]
    fixed_train: Optional[tuple] = None  # training graphs of a fixed split (otherwise random tau split)

    def __post_init__(self):
        self.class_of = {g: c for c in self.classes for g in c.gids}

    def is_attack(self, gid: int) -> bool:
        c = self.class_of.get(int(gid))
        return bool(c and c.attack)

    def benign_classes(self, subset: Optional[str] = None) -> List[GraphClass]:
        """Benign activities of a subset, in the order of the subset (the order matters for the random splits)."""
        if not subset:
            return [c for c in self.classes if not c.attack]
        by_name = {c.name: c for c in self.classes}
        return [by_name[n] for n in self.subsets[subset] if n in by_name]

    def attack_classes(self) -> List[GraphClass]:
        return [c for c in self.classes if c.attack]

    def without(self, names: Sequence[str], name: Optional[str] = None) -> "Dataset":
        return Dataset(name or self.name, [c for c in self.classes if c.name not in names], self.subsets,
                       self.fixed_train)


STREAMSPOT = [("youtube", 0, False), ("gmail", 100, False), ("vgame", 200, False), ("drive-by-download", 300, True),
              ("download", 400, False), ("cnn", 500, False), ("java", 600, True)]


def streamspot(java: bool = True) -> Dataset:
    """StreamSpot activities (graph g belongs to activity g // 100). The 600-graph benchmark of Manzoor et al.
    (KDD 2016) has one attack class (drive-by download); the 700-graph release of xStream (Manzoor, Lamba &
    Akoglu, KDD 2018) adds 100 Java attack graphs (ids 600-699)."""
    classes = [GraphClass(n, tuple(range(s, s + 100)), a) for n, s, a in STREAMSPOT if java or n != "java"]
    subsets = {"ALL": ["youtube", "gmail", "vgame", "download", "cnn"], "GFC": ["gmail", "vgame", "cnn"],
               "YDC": ["youtube", "download", "cnn"], "YDG": ["youtube", "download", "gmail"]}
    return Dataset("streamspot" if java else "streamspot600", classes, subsets)
