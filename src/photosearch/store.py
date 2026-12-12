"""SQLite image metadata and sharded .npy embedding storage.

An index lives in `<photo folder>/.photosearch/`, so it moves with the photos.
Read-only folders fall back to the per-user data folder.

Embeddings are kept in fixed-size shards that are never resized; `emb_row`
addresses a vector across shards. Vectors are flushed to disk before the rows
that reference them are committed, so a committed row is always complete.
"""

import hashlib
import logging
import sqlite3
from collections.abc import Iterable, Iterator
from dataclasses import astuple, dataclass
from itertools import count
from pathlib import Path

import numpy as np

from photosearch.errors import FolderError, ModelMismatchError, NoIndexError

log = logging.getLogger(__name__)

INDEX_DIR_NAME = ".photosearch"
DB_NAME = "index.db"
SHARD_ROWS = 4096
SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY,
    rel_path TEXT NOT NULL UNIQUE,
    mtime INTEGER NOT NULL,      -- nanoseconds
    size INTEGER NOT NULL,
    sha1 TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    exif_date TEXT,              -- ISO 8601
    emb_row INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@dataclass(frozen=True)
class ImageRecord:
    """One row of the images table, without its id."""

    rel_path: str
    mtime: int
    size: int
    sha1: str
    width: int
    height: int
    exif_date: str | None
    emb_row: int


def index_dir_for(root: Path, data_dir: Path, create: bool) -> Path:
    """Locate (or choose) the index folder for a photo folder."""
    inside = root / INDEX_DIR_NAME
    key = hashlib.sha1(str(root).encode("utf-8", "surrogateescape")).hexdigest()[:16]
    fallback = data_dir / "libraries" / key
    for folder in (inside, fallback):
        if (folder / DB_NAME).is_file():
            return folder
    if not create:
        raise NoIndexError(f"'{root}' has not been indexed yet.")
    try:
        inside.mkdir(exist_ok=True)
        probe = inside / ".probe"
        probe.touch()
        probe.unlink()
        return inside
    except OSError as error:
        log.warning("Cannot write into %s (%s); keeping the index in %s", root, error, fallback)
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


class Store:
    """The index of one photo folder. Use one instance per thread."""

    def __init__(self, root: Path, index_dir: Path) -> None:
        """Open or create the index in `index_dir`."""
        self.root = root
        self.index_dir = index_dir
        try:
            self._db = sqlite3.connect(index_dir / DB_NAME, timeout=30)
            self._db.row_factory = sqlite3.Row
            self._db.executescript(_SCHEMA)
        except sqlite3.Error as error:
            raise FolderError(f"Cannot open the index in '{index_dir}': {error}") from error

    @classmethod
    def open(cls, root: Path, data_dir: Path, create: bool = False) -> "Store":
        """Open the index of a photo folder."""
        root = root.expanduser().resolve()
        if not root.is_dir():
            raise FolderError(f"Folder '{root}' does not exist.")
        return cls(root, index_dir_for(root, data_dir, create))

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # --- model metadata -------------------------------------------------

    def _meta(self) -> dict[str, str]:
        return dict(self._db.execute("SELECT key, value FROM meta"))

    def check_model(self, model_id: str, dim: int) -> None:
        """Refuse to mix embeddings of different models."""
        meta = self._meta()
        if not meta:
            return
        expected = {"model_id": model_id, "dim": str(dim), "schema_version": str(SCHEMA_VERSION)}
        if any(meta.get(key) != value for key, value in expected.items()):
            raise ModelMismatchError(
                f"This index was built with model '{meta.get('model_id')}', not '{model_id}'. "
                "Rebuild the index or switch the model back."
            )

    def set_model(self, model_id: str, dim: int) -> None:
        values = {"model_id": model_id, "dim": str(dim), "schema_version": str(SCHEMA_VERSION)}
        with self._db:
            self._db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", values.items())

    def clear(self) -> None:
        """Forget all images so that the next run rebuilds everything."""
        with self._db:
            self._db.execute("DELETE FROM images")
            self._db.execute("DELETE FROM meta")
        for shard in self.index_dir.glob("embeddings_*.npy"):
            shard.unlink()

    # --- rows -----------------------------------------------------------

    def count(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM images").fetchone()[0]

    def subfolders(self) -> list[str]:
        """Return every folder (POSIX, relative) that contains indexed photos."""
        folders: set[str] = set()
        for (rel_path,) in self._db.execute("SELECT rel_path FROM images"):
            parts = rel_path.split("/")[:-1]
            folders.update("/".join(parts[: depth + 1]) for depth in range(len(parts)))
        return sorted(folders, key=str.casefold)

    def records(self) -> dict[str, ImageRecord]:
        """Return every row keyed by relative path."""
        columns = ", ".join(ImageRecord.__dataclass_fields__)
        rows = self._db.execute(f"SELECT {columns} FROM images")
        return {row["rel_path"]: ImageRecord(*row) for row in rows}

    def commit_changes(
        self,
        upserts: Iterable[ImageRecord] = (),
        moves: Iterable[tuple[str, ImageRecord]] = (),
        deletes: Iterable[str] = (),
    ) -> None:
        """Apply moves (old path, new record), upserts and deletes in one transaction."""
        columns = list(ImageRecord.__dataclass_fields__)
        names = ", ".join(columns)
        marks = ", ".join("?" * len(columns))
        updates = ", ".join(f"{name}=excluded.{name}" for name in columns[1:])
        assignments = ", ".join(f"{name}=?" for name in columns)
        with self._db:
            self._db.executemany("DELETE FROM images WHERE rel_path=?", [(p,) for p in deletes])
            self._db.executemany(
                f"UPDATE images SET {assignments} WHERE rel_path=?",
                [(*astuple(record), old) for old, record in moves],
            )
            self._db.executemany(
                f"INSERT INTO images ({names}) VALUES ({marks}) "
                f"ON CONFLICT(rel_path) DO UPDATE SET {updates}",
                [astuple(record) for record in upserts],
            )

    def filtered_rows(
        self, date_from: str | None = None, date_before: str | None = None, subfolder: str = ""
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (ids, emb_rows) of the images matching the filters."""
        clauses, values = [], []
        if date_from:
            clauses.append("exif_date >= ?")
            values.append(date_from)
        if date_before:
            clauses.append("exif_date < ?")
            values.append(date_before)
        prefix = subfolder.strip("/")
        if prefix and prefix != ".":
            # "0" is the character after "/", so this is a prefix range.
            clauses.append("rel_path >= ? AND rel_path < ?")
            values.extend((prefix + "/", prefix + "0"))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._db.execute(f"SELECT id, emb_row FROM images {where} ORDER BY id", values)
        table = np.array([tuple(row) for row in rows], dtype=np.int64).reshape(-1, 2)
        return table[:, 0], table[:, 1]

    def rows_by_id(self, ids: Iterable[int]) -> list[sqlite3.Row]:
        """Return full rows in the order of `ids`."""
        query = "SELECT * FROM images WHERE id=?"
        rows = (self._db.execute(query, (int(i),)).fetchone() for i in ids)
        return [row for row in rows if row is not None]

    # --- vectors --------------------------------------------------------

    def _shard_path(self, number: int) -> Path:
        return self.index_dir / f"embeddings_{number:05d}.npy"

    def free_rows(self) -> Iterator[int]:
        """Yield vector rows that no committed image references."""
        used = {row[0] for row in self._db.execute("SELECT emb_row FROM images")}
        return (row for row in count() if row not in used)

    def write_vectors(self, rows: list[int], vectors: np.ndarray) -> None:
        """Write vectors into their rows and flush them to disk."""
        rows_array = np.asarray(rows, dtype=np.int64)
        for number in np.unique(rows_array // SHARD_ROWS):
            selected = rows_array // SHARD_ROWS == number
            path = self._shard_path(int(number))
            if path.exists():
                shard = np.lib.format.open_memmap(path, mode="r+")
            else:
                shape = (SHARD_ROWS, vectors.shape[1])
                shard = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)
            shard[rows_array[selected] % SHARD_ROWS] = vectors[selected]
            shard.flush()
            del shard  # release the file handle (matters on Windows)

    def read_vectors(self, rows: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (positions in `rows`, float32 vectors), one shard at a time."""
        for number in np.unique(rows // SHARD_ROWS):
            positions = np.flatnonzero(rows // SHARD_ROWS == number)
            shard = np.load(self._shard_path(int(number)), mmap_mode="r")
            yield positions, np.asarray(shard[rows[positions] % SHARD_ROWS], dtype=np.float32)
            del shard
