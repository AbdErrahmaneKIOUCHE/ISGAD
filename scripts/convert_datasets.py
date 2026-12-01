"""Converts the raw UNICORN SC-1 / SC-2 and ProvMirage archives into ISGAD edge files (see data/README.md).

    python scripts/convert_datasets.py unicorn --scenarios sc1 sc2 --workers 4
    python scripts/convert_datasets.py provmirage --zip data/raw/provmirage/host.zip

Writes data/unicorn_<sc>.tsv (+ _gids.tsv, _types.tsv) and data/provmirage_host.tsv (+ _gids.tsv,
_edge_labels.tsv), and a summary with counts and SHA-256 checksums (results/gate0/conversion_<name>.json).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from isgad.datasets import provmirage, unicorn  # noqa: E402


def _save(summary: dict, name: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"conversion_{name}.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("archives_sha256",)}, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="dataset", required=True)
    u = sub.add_parser("unicorn")
    u.add_argument("--scenarios", nargs="+", default=["sc1", "sc2"], choices=sorted(unicorn.SCENARIOS))
    u.add_argument("--raw", default=str(unicorn.RAW_ROOT))
    u.add_argument("--out", default=None, help="output directory (default: data/)")
    u.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("provmirage")
    p.add_argument("--zip", default=str(provmirage.DEFAULT_ZIP))
    p.add_argument("--out", default=None, help="output directory (default: data/)")
    for s in (u, p):
        s.add_argument("--summary", default=str(ROOT / "results" / "gate0"), help="directory of the summaries")
    a = ap.parse_args()
    if a.dataset == "unicorn":
        for key in a.scenarios:
            s = unicorn.convert(key, Path(a.raw), Path(a.out) if a.out else None, workers=a.workers)
            _save(s, f"unicorn_{key}", Path(a.summary))
    else:
        s = provmirage.convert(Path(a.zip), Path(a.out) if a.out else None)
        _save(s, "provmirage_host", Path(a.summary))


if __name__ == "__main__":
    main()
