"""List model for search results with lazily loaded thumbnails."""

import logging
from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import QAbstractListModel, QModelIndex, QObject, Qt
from PySide6.QtGui import QImage, QPixmap

from photosearch.gui.workers import TaskRunner
from photosearch.imaging import ensure_thumbnail
from photosearch.platform_utils import extended_path
from photosearch.search import SearchResult

log = logging.getLogger(__name__)

RESULT_ROLE = Qt.ItemDataRole.UserRole + 1
_CACHE_LIMIT = 400  # pixmaps kept in memory, several screens' worth


class ResultsModel(QAbstractListModel):
    """Search results; a thumbnail is read only when its tile is painted."""

    def __init__(self, thumbnail_dir: Path, thumbnail_size: int, parent: QObject | None = None):
        super().__init__(parent)
        self._thumbnail_dir = thumbnail_dir
        self._size = thumbnail_size
        self._results: list[SearchResult] = []
        self._rows: dict[str, list[int]] = {}  # sha1 -> rows (duplicates share it)
        self._cache: OrderedDict[str, QPixmap] = OrderedDict()
        self._pending: set[str] = set()
        self.loader = TaskRunner(4, self)
        self._requests = 0

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._results)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        result = self._results[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return result.path.name
        if role == Qt.ItemDataRole.ToolTipRole:
            return result.rel_path
        if role == Qt.ItemDataRole.DecorationRole:
            return self._thumbnail(result)
        if role == RESULT_ROLE:
            return result
        return None

    def set_results(self, results: list[SearchResult]) -> None:
        self.beginResetModel()
        self.loader.pool.clear()  # forget queued thumbnails of the old results
        self._pending.clear()
        self._results = list(results)
        self._rows = {}
        for row, result in enumerate(self._results):
            self._rows.setdefault(result.sha1, []).append(row)
        self.endResetModel()

    def _thumbnail(self, result: SearchResult) -> QPixmap | None:
        pixmap = self._cache.get(result.sha1)
        if pixmap is not None:
            self._cache.move_to_end(result.sha1)
            return pixmap
        if result.sha1 not in self._pending:
            self._pending.add(result.sha1)
            path, sha1, folder, size = extended_path(result.path), result.sha1, self._thumbnail_dir, self._size
            self._requests += 1
            self.loader.run(
                lambda: QImage(str(ensure_thumbnail(path, sha1, folder, size))),
                lambda image: self._loaded(sha1, image),
                lambda _error: self._loaded(sha1, QImage()),
                priority=self._requests,  # newest first: the tiles now on screen
            )
        return None

    def _loaded(self, sha1: str, image: QImage) -> None:
        self._pending.discard(sha1)
        # A null pixmap is cached too, so a broken file is not retried forever.
        self._cache[sha1] = QPixmap.fromImage(image)
        while len(self._cache) > _CACHE_LIMIT:
            self._cache.popitem(last=False)
        for row in self._rows.get(sha1, []):
            index = self.index(row)
            self.dataChanged.emit(index, index, [Qt.ItemDataRole.DecorationRole])
