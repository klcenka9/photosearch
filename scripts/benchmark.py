"""Measure search latency on synthetic data and, optionally, indexing speed.

Everything is written into a temporary folder; your photo folders and their
indexes are not touched.
"""

import argparse
import logging
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

import numpy as np

from photosearch.config import AppPaths, load_settings
from photosearch.search import Filters, search
from photosearch.store import ImageRecord, Store

log = logging.getLogger("benchmark")


def _report(text: str) -> None:
    sys.stdout.write(text + "\n")


def _fill(store: Store, count: int, dim: int) -> np.ndarray:
    """Write `count` random unit vectors and rows; return one of them as a query."""
    rng = np.random.default_rng(0)
    records = []
    for start in range(0, count, 4096):
        rows = list(range(start, min(start + 4096, count)))
        vectors = rng.standard_normal((len(rows), dim), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        store.write_vectors(rows, vectors.astype(np.float16))
        records += [
            ImageRecord(f"{row % 100:02d}/{row}.jpg", row, 1, str(row), 4, 3,
                        f"{2000 + row % 25}-06-01T12:00:00", row)
            for row in rows
        ]
    store.commit_changes(records)
    return vectors[0]


def benchmark_search(count: int, dim: int, work: Path) -> None:
    """Time top-50 searches over `count` images."""
    with Store(work, work) as store:
        started = time.perf_counter()
        query = _fill(store, count, dim)
        _report(f"wrote {count} synthetic entries in {time.perf_counter() - started:.1f} s")
        cases = {
            "all": Filters(),
            "one subfolder": Filters(subfolder="07"),
            "one year": Filters(date(2010, 1, 1), date(2010, 12, 31)),
        }
        for name, filters in cases.items():
            started = time.perf_counter()
            hits = search(store, query, 50, filters)
            elapsed = time.perf_counter() - started
            _report(f"search, {name}: {elapsed * 1000:.0f} ms, {len(hits)} hits")
        started = time.perf_counter()
        store.records()
        _report(f"load all rows (start of an update): {time.perf_counter() - started:.2f} s")


def benchmark_index(images: Path, work: Path) -> None:
    """Index a folder with the real model and report images per second."""
    from photosearch.embedder import Embedder
    from photosearch.indexer import index_folder

    settings = load_settings()
    encoder = Embedder(settings.model_id)
    index_dir = work / "index"
    index_dir.mkdir()
    with Store(images.resolve(), index_dir) as store:
        started = time.perf_counter()
        stats = index_folder(store, encoder, settings, AppPaths(work / "data"))
        elapsed = time.perf_counter() - started
    rate = stats.embedded / elapsed
    _report(f"indexed {stats.embedded} images on {encoder.device} in {elapsed:.1f} s "
            f"({rate:.1f}/s, {stats.failed} failed)")
    if rate:
        _report(f"at this rate 100,000 images take {100_000 / rate / 3600:.1f} h")


def main() -> int:
    """Run the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--dim", type=int, default=1152)
    parser.add_argument("--images", type=Path, help="also time indexing this folder")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        work = Path(temporary)
        if args.images:
            benchmark_index(args.images, work)
        else:
            benchmark_search(args.count, args.dim, work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
