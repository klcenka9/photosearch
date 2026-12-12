"""Chunked cosine-similarity search with optional filters."""

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path, PurePath

import numpy as np

from photosearch.store import Store

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Filters:
    """Optional restrictions. Both dates are inclusive."""

    date_from: date | None = None
    date_to: date | None = None
    subfolder: str = ""


@dataclass(frozen=True)
class SearchResult:
    """One hit, with the absolute path resolved at query time."""

    path: Path
    rel_path: str
    score: float
    sha1: str
    size: int
    width: int
    height: int
    exif_date: str | None
    rerank_score: int | None = None  # 0-10, set by AI reranking


def search(
    store: Store, query: np.ndarray, top_k: int, filters: Filters = Filters()
) -> list[SearchResult]:
    """Return the `top_k` images most similar to a normalized query vector."""
    ids, emb_rows = store.filtered_rows(
        filters.date_from.isoformat() if filters.date_from else None,
        (filters.date_to + timedelta(days=1)).isoformat() if filters.date_to else None,
        PurePath(filters.subfolder).as_posix() if filters.subfolder else "",
    )
    if not len(ids) or top_k <= 0:
        return []
    scores = np.empty(len(ids), dtype=np.float32)
    query = query.astype(np.float32)
    for positions, vectors in store.read_vectors(emb_rows):
        scores[positions] = vectors @ query
    best = _top_indices(scores, top_k)
    rows = store.rows_by_id(ids[best])
    return [_result(store.root, row, scores[i]) for row, i in zip(rows, best)]


def _top_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
    """Indices of the highest scores, best first."""
    if top_k < len(scores):
        candidates = np.argpartition(scores, -top_k)[-top_k:]
    else:
        candidates = np.arange(len(scores))
    return candidates[np.argsort(-scores[candidates], kind="stable")]


def _result(root: Path, row, score: np.float32) -> SearchResult:
    return SearchResult(
        path=root / row["rel_path"],
        rel_path=row["rel_path"],
        score=float(score),
        sha1=row["sha1"],
        size=row["size"],
        width=row["width"],
        height=row["height"],
        exif_date=row["exif_date"],
    )
