"""List duplicate photos and move the ticked ones to the trash."""

import logging
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QFile, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from photosearch import imaging
from photosearch.duplicates import extra_copies, find_duplicates
from photosearch.gui.i18n import tr
from photosearch.store import ImageRecord, Store

log = logging.getLogger(__name__)

_PREVIEW = 320


def move_to_trash(path: Path) -> bool:
    """Move a file to the system trash; never deletes permanently."""
    result = QFile.moveToTrash(str(path))
    return bool(result[0] if isinstance(result, tuple) else result)


class DuplicatesDialog(QDialog):
    """Groups of duplicates with a checkbox per file."""

    def __init__(
        self,
        folder: Path,
        data_dir: Path,
        parent: QWidget | None = None,
        trash: Callable[[Path], bool] = move_to_trash,
    ) -> None:
        super().__init__(parent)
        self.folder, self.data_dir, self._trash = folder, data_dir, trash
        with Store.open(folder, data_dir) as store:
            self.records = store.records()
        self.setWindowTitle(tr("Duplicate photos"))
        self.resize(1000, 640)
        self.by_size = QCheckBox(tr("Same file size"))
        self.by_date = QCheckBox(tr("Same capture date"))
        options = QHBoxLayout()
        for box in (self.by_size, self.by_date):
            box.setChecked(True)
            box.toggled.connect(self.refresh)
            options.addWidget(box)
        options.addStretch()
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([tr("Photo"), tr("Size"), tr("Date"), tr("Content")])
        self.tree.setColumnWidth(0, 340)
        self.tree.currentItemChanged.connect(self._show_preview)
        self.tree.itemChanged.connect(self._update_button)
        self.preview = QLabel()
        self.preview.setFixedWidth(_PREVIEW)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        middle = QHBoxLayout()
        middle.addWidget(self.tree, stretch=1)
        middle.addWidget(self.preview)
        self.summary = QLabel()
        self.delete_button = QPushButton(tr("Move ticked to trash…"))
        self.delete_button.clicked.connect(self.delete_ticked)
        bottom = QHBoxLayout()
        bottom.addWidget(self.summary, stretch=1)
        bottom.addWidget(self.delete_button)
        layout = QVBoxLayout(self)
        layout.addLayout(options)
        layout.addLayout(middle)
        layout.addLayout(bottom)
        self.refresh()

    def refresh(self) -> None:
        groups = find_duplicates(
            self.records.values(), self.by_size.isChecked(), self.by_date.isChecked()
        )
        self.tree.blockSignals(True)
        self.tree.clear()
        for number, group in enumerate(groups, 1):
            title = tr("Group {number} ({count} photos)").format(number=number, count=len(group))
            parent = QTreeWidgetItem(self.tree, [title])
            extras = extra_copies(group)
            hashes = [record.sha1 for record in group]
            for record in group:
                self._add_file(parent, record, record.rel_path in extras, hashes.count(record.sha1) > 1)
            parent.setExpanded(True)
        self.tree.blockSignals(False)
        self.summary.setText(tr("Groups of duplicates: {count}").format(count=len(groups)))
        self.preview.clear()
        self._update_button()

    def _add_file(self, parent: QTreeWidgetItem, record: ImageRecord, tick: bool, identical: bool) -> None:
        content = tr("identical file") if identical else tr("different content")
        size = f"{record.size / 1_000_000:.2f} MB"
        item = QTreeWidgetItem(parent, [record.rel_path, size, record.exif_date or "", content])
        item.setData(0, Qt.ItemDataRole.UserRole, record.rel_path)
        # Only exact copies are ticked in advance; similar files are the user's call.
        item.setCheckState(0, Qt.CheckState.Checked if tick else Qt.CheckState.Unchecked)

    def _items(self) -> list[tuple[QTreeWidgetItem, list[QTreeWidgetItem]]]:
        groups = (self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount()))
        return [(group, [group.child(i) for i in range(group.childCount())]) for group in groups]

    def ticked(self) -> list[str]:
        return [
            item.data(0, Qt.ItemDataRole.UserRole)
            for _group, items in self._items()
            for item in items
            if item.checkState(0) == Qt.CheckState.Checked
        ]

    def _update_button(self) -> None:
        self.delete_button.setEnabled(bool(self.ticked()))

    def _show_preview(self, item: QTreeWidgetItem | None) -> None:
        self.preview.clear()
        rel_path = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        if not rel_path:
            return
        try:
            image = imaging.load_photo(self.folder / rel_path, _PREVIEW).image
        except Exception as error:  # any broken file: the list still works
            log.warning("Cannot preview %s: %s", rel_path, error)
            return
        data = image.tobytes()
        frame = QImage(data, image.width, image.height, 3 * image.width, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(frame.copy())
        self.preview.setPixmap(
            pixmap.scaled(_PREVIEW, _PREVIEW, Qt.AspectRatioMode.KeepAspectRatio,
                          Qt.TransformationMode.SmoothTransformation)
        )

    def confirm(self, count: int, whole_groups: int) -> bool:
        text = tr("Move {count} photos to the trash?").format(count=count)
        if whole_groups:
            warning = tr("Warning: in {count} groups every photo is ticked, so none will remain.")
            text += "\n\n" + warning.format(count=whole_groups)
        buttons = QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        answer = QMessageBox.question(
            self, tr("Duplicate photos"), text, buttons, QMessageBox.StandardButton.No
        )
        return answer == QMessageBox.StandardButton.Yes

    def delete_ticked(self) -> None:
        paths = self.ticked()
        whole = sum(
            all(item.checkState(0) == Qt.CheckState.Checked for item in items)
            for _group, items in self._items()
        )
        if not paths or not self.confirm(len(paths), whole):
            return
        removed, failed = [], 0
        for rel_path in paths:
            path = self.folder / rel_path
            try:
                # A file changed since indexing may no longer be a duplicate.
                unchanged = path.stat().st_size == self.records[rel_path].size
            except OSError:
                unchanged = False
            if unchanged and self._trash(path):
                removed.append(rel_path)
            else:
                failed += 1
        with Store.open(self.folder, self.data_dir) as store:
            store.commit_changes(deletes=removed)
        for rel_path in removed:
            del self.records[rel_path]
        self.refresh()
        message = tr("Moved to the trash: {count}.").format(count=len(removed))
        if failed:
            message += " " + tr("Not moved (changed, missing or no trash): {count}.").format(count=failed)
        self.summary.setText(message)
