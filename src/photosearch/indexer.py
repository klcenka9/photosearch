"""Incremental, resumable folder indexing with bounded memory."""

import logging
import os
import threading
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from photosearch.config import AppPaths, Settings
from photosearch.errors import FolderError
from photosearch.imaging import (
    ALL_EXTENSIONS,
    Photo,
    can_decode,
    file_sha1,
    load_photo,
    missing_formats,
    thumbnail_path,
    write_thumbnail,
)
from photosearch.platform_utils import extended_path
from photosearch.store import INDEX_DIR_NAME, ImageRecord, Store

if TYPE_CHECKING:  # importing the embedder loads PyTorch, which the GUI defers
    from photosearch.embedder import Encoder

log = logging.getLogger(__name__)
error_log = logging.getLogger("photosearch.errors")


@dataclass(frozen=True)
class FileInfo:
    """A photo found on disk."""

    rel_path: str
    size: int
    mtime: int


@dataclass
class IndexStats:
    """Outcome of one indexing run."""

    found: int = 0
    unchanged: int = 0
    embedded: int = 0
    reused: int = 0  # moved, touched or duplicate files: no re-embedding
    deleted: int = 0
    failed: int = 0
    cancelled: bool = False


@dataclass(frozen=True)
class Progress:
    """Reported after every processed file."""

    done: int
    total: int
    current: str


class IndexControl:
    """Thread-safe pause and cancel switches."""

    def __init__(self) -> None:
        self._cancelled = threading.Event()
        self._running = threading.Event()
        self._running.set()

    def pause(self) -> None:
        self._running.clear()

    def resume(self) -> None:
        self._running.set()

    def cancel(self) -> None:
        self._cancelled.set()
        self._running.set()

    def should_stop(self) -> bool:
        """Block while paused, then tell whether the run was cancelled."""
        self._running.wait()
        return self._cancelled.is_set()


@dataclass
class _Prepared:
    info: FileInfo
    sha1: str = ""
    photo: Photo | None = None  # None when an existing embedding can be reused
    error: Exception | None = None


def scan(root: Path, control: IndexControl) -> tuple[list[FileInfo], list[str]]:
    """Return all photos under `root` and the sub-folders that could not be read."""
    base = extended_path(root)
    files: list[FileInfo] = []
    unreadable: list[str] = []

    def on_error(error: OSError) -> None:
        relative = Path(error.filename).relative_to(base).as_posix()
        if relative == ".":
            raise FolderError(f"Cannot read folder '{root}': {error.strerror}")
        error_log.error("Cannot read folder %s: %s", relative, error.strerror)
        unreadable.append(relative)

    for folder, subfolders, names in os.walk(base, onerror=on_error):
        if control.should_stop():
            break
        subfolders[:] = sorted(name for name in subfolders if name != INDEX_DIR_NAME)
        for name in sorted(names):
            info = _file_info(base, Path(folder) / name)
            if info:
                files.append(info)
    return files, unreadable


def _file_info(base: Path, path: Path) -> FileInfo | None:
    if path.suffix.lower() not in ALL_EXTENSIONS or path.is_symlink():
        return None
    rel_path = path.relative_to(base).as_posix()
    try:
        rel_path.encode("utf-8")
        status = path.stat()
    except (OSError, UnicodeError) as error:
        error_log.error("Skipping %r: %s", rel_path, error)
        return None
    return FileInfo(rel_path, status.st_size, status.st_mtime_ns)


class _Run:
    """State of one indexing run; all database writes happen on this thread."""

    def __init__(self, store: Store, encoder: "Encoder", settings: Settings, paths: AppPaths) -> None:
        self.store = store
        self.encoder = encoder
        self.settings = settings
        self.thumbnails = paths.thumbnail_dir
        self.stats = IndexStats()
        self.base = extended_path(store.root)
        self.known = store.records()
        self.by_sha1 = {record.sha1: record for record in self.known.values()}
        self.vanished: set[str] = set()
        self.vanished_by_sha1: dict[str, list[str]] = {}
        self.free = store.free_rows()
        self.lost_thumbnails: dict[str, str] = {}  # unchanged path -> sha1
        self.batch: list[_Prepared] = []
        self.batches = 0
        self.vectors: list = []
        self.upserts: list[ImageRecord] = []
        self.moves: list[tuple[str, ImageRecord]] = []
        self.failed_paths: list[str] = []

    def set_vanished(self, records: dict[str, ImageRecord]) -> None:
        """Remember missing files, indexed by content to recognise moves."""
        self.vanished = set(records)
        for path, record in records.items():
            self.vanished_by_sha1.setdefault(record.sha1, []).append(path)

    def prepare(self, info: FileInfo) -> _Prepared:
        """Worker thread: hash and, if needed, decode and thumbnail one file."""
        item = _Prepared(info)
        if info.rel_path in self.lost_thumbnails:
            self._restore_thumbnail(info.rel_path)
            return item
        try:
            path = self.base / info.rel_path
            item.sha1 = file_sha1(path)
            thumbnail = thumbnail_path(self.thumbnails, item.sha1)
            if item.sha1 not in self.by_sha1 or not thumbnail.exists():
                photo = load_photo(path)
                self._save_thumbnail(photo, thumbnail)
                if item.sha1 not in self.by_sha1:
                    item.photo = photo
        except Exception as error:  # any bad file must not stop the run
            item.error = error
        return item

    def _save_thumbnail(self, photo: Photo, target: Path) -> None:
        """A thumbnail is only a cache: failing to write it must not lose the photo."""
        try:
            write_thumbnail(photo.image, target, self.settings.thumbnail_size)
        except OSError as error:
            log.warning("Cannot write thumbnail %s: %s", target, error)

    def _restore_thumbnail(self, rel_path: str) -> None:
        """Recreate a missing thumbnail; the row and embedding stay as they are."""
        target = thumbnail_path(self.thumbnails, self.lost_thumbnails[rel_path])
        try:
            self._save_thumbnail(load_photo(self.base / rel_path), target)
        except Exception as error:
            error_log.error("%s: cannot recreate thumbnail: %s", rel_path, error)

    def handle(self, item: _Prepared) -> None:
        """Route a prepared file to reuse, embedding or failure."""
        if item.error is not None:
            error_log.error("%s: %s: %s", item.info.rel_path, type(item.error).__name__, item.error)
            self.stats.failed += 1
            self.failed_paths.append(item.info.rel_path)
        elif item.info.rel_path in self.lost_thumbnails:
            return
        elif item.photo is None:
            self._reuse(item)
            # Runs that only move or touch files must checkpoint too.
            limit = self.settings.batch_size * self.settings.checkpoint_batches
            if len(self.upserts) + len(self.moves) >= limit:
                self.checkpoint()
        else:
            self.batch.append(item)
            if len(self.batch) >= self.settings.batch_size:
                self.embed_batch()

    def _reuse(self, item: _Prepared) -> None:
        source = self.by_sha1[item.sha1]
        info = item.info
        record = replace(source, rel_path=info.rel_path, size=info.size, mtime=info.mtime)
        candidates = self.vanished_by_sha1.get(item.sha1)
        if candidates and info.rel_path not in self.known:
            old_path = candidates.pop()
            self.vanished.discard(old_path)
            self.moves.append((old_path, record))  # keeps the row id
        else:
            self.upserts.append(record)
        self.stats.reused += 1

    def embed_batch(self) -> None:
        if not self.batch:
            return
        vectors = self.encoder.encode_images([item.photo.image for item in self.batch])
        for item, vector in zip(self.batch, vectors, strict=True):
            info, photo = item.info, item.photo
            row = next(self.free)
            self.vectors.append((row, vector))
            self.upserts.append(
                ImageRecord(
                    info.rel_path, info.mtime, info.size, item.sha1,
                    photo.width, photo.height, photo.exif_date, row,
                )
            )
        self.stats.embedded += len(self.batch)
        self.batch.clear()
        self.batches += 1
        if self.batches % self.settings.checkpoint_batches == 0:
            self.checkpoint()

    def checkpoint(self, deletes: Iterable[str] = ()) -> None:
        """Flush vectors first, then commit the rows that reference them."""
        if self.vectors:
            rows, vectors = zip(*self.vectors)
            self.store.write_vectors(list(rows), np.stack(vectors))
        self.store.commit_changes(self.upserts, self.moves, deletes)
        self.vectors.clear()
        self.upserts.clear()
        self.moves.clear()


def _prefetch(
    pool: ThreadPoolExecutor, work: Callable[[FileInfo], _Prepared], files: list[FileInfo], window: int
) -> Iterator[_Prepared]:
    """Like pool.map, but never holds more than `window` decoded images."""
    pending: deque = deque()
    for info in files:
        pending.append(pool.submit(work, info))
        if len(pending) >= window:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


@contextmanager
def _error_file(path: Path) -> Iterator[None]:
    """Send per-file errors to errors.log for the duration of a run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8", delay=True)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    error_log.addHandler(handler)
    try:
        yield
    finally:
        error_log.removeHandler(handler)
        handler.close()


def index_folder(
    store: Store,
    encoder: "Encoder",
    settings: Settings,
    paths: AppPaths,
    control: IndexControl | None = None,
    on_progress: Callable[[Progress], None] | None = None,
) -> IndexStats:
    """Bring the index up to date with the folder.

    Cancelling keeps everything processed so far. Rows of missing files are
    removed only after a complete run.
    """
    control = control or IndexControl()
    paths.ensure()
    for warning in missing_formats():
        log.warning(warning)
    store.check_model(encoder.model_id, encoder.dim)
    store.set_model(encoder.model_id, encoder.dim)
    with _error_file(paths.error_log):
        files, unreadable = scan(store.root, control)
        if control.should_stop():  # an incomplete file list proves nothing
            return IndexStats(found=len(files), cancelled=True)
        run = _Run(store, encoder, settings, paths)
        run.stats.found = len(files)
        todo = _select_changed(run, files)
        run.set_vanished(_find_vanished(run.known, files, unreadable))
        _process(run, todo, control, on_progress)
        _finish(run, len(files), control)
    return run.stats


def _select_changed(run: _Run, files: list[FileInfo]) -> list[FileInfo]:
    todo = []
    for info in files:
        record = run.known.get(info.rel_path)
        if record and (record.size, record.mtime) == (info.size, info.mtime):
            run.stats.unchanged += 1
            thumbnail = thumbnail_path(run.thumbnails, record.sha1)
            if not thumbnail.exists() and can_decode(Path(info.rel_path)):
                run.lost_thumbnails[info.rel_path] = record.sha1
                todo.append(info)
        elif can_decode(Path(info.rel_path)):
            todo.append(info)
    return todo


def _find_vanished(
    known: dict[str, ImageRecord], files: list[FileInfo], unreadable: list[str]
) -> dict[str, ImageRecord]:
    present = {info.rel_path for info in files}
    hidden = tuple(folder + "/" for folder in unreadable)
    return {
        path: record
        for path, record in known.items()
        if path not in present and not path.startswith(hidden)
    }


def _process(
    run: _Run,
    todo: list[FileInfo],
    control: IndexControl,
    on_progress: Callable[[Progress], None] | None,
) -> None:
    workers = min(8, os.cpu_count() or 1)
    window = max(2 * run.settings.batch_size, workers)
    with ThreadPoolExecutor(workers) as pool:
        for done, item in enumerate(_prefetch(pool, run.prepare, todo, window), start=1):
            run.handle(item)
            if on_progress:
                on_progress(Progress(done, len(todo), item.info.rel_path))
            if control.should_stop():
                break
    run.embed_batch()


def _finish(run: _Run, found: int, control: IndexControl) -> None:
    deletes: list[str] = []
    run.stats.cancelled = control.should_stop()
    if run.stats.cancelled:
        log.info("Indexing cancelled; progress is saved.")
    elif not found and run.known:
        log.warning("No photos found, so nothing is removed from the index.")
    else:
        # A changed file that can no longer be read must not keep its old vector.
        stale = [path for path in run.failed_paths if path in run.known]
        deletes = [*run.vanished, *stale]
        run.stats.deleted = len(run.vanished)
    run.checkpoint(deletes)
