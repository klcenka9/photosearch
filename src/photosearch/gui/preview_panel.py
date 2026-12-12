"""Large preview of the selected image with zoom, details and actions."""

import logging
from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication, QImage, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QFormLayout,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from photosearch.gui.i18n import tr
from photosearch.gui.workers import TaskRunner, error_message
from photosearch.imaging import load_photo
from photosearch.platform_utils import extended_path, open_file, open_in_file_manager
from photosearch.search import SearchResult

log = logging.getLogger(__name__)

_PREVIEW_SIDE = 2160
_ZOOM_STEP = 1.25


class ZoomView(QGraphicsView):
    """Wheel to zoom, drag to pan, double-click to fit."""

    def __init__(self) -> None:
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self._item = QGraphicsPixmapItem()
        self._item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene().addItem(self._item)
        self._fitted = True
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._item.setPixmap(pixmap)
        self.scene().setSceneRect(self._item.boundingRect())
        self.fit()

    def fit(self) -> None:
        self._fitted = True
        self.resetTransform()
        if not self._item.pixmap().isNull():
            self.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)

    def zoom(self, factor: float) -> None:
        scale = self.transform().m11() * factor
        if 0.02 < scale < 20:
            self._fitted = False
            self.scale(factor, factor)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.angleDelta().y():
            self.zoom(_ZOOM_STEP if event.angleDelta().y() > 0 else 1 / _ZOOM_STEP)

    def mouseDoubleClickEvent(self, event) -> None:
        self.fit()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fitted:
            self.fit()


def _format_size(size: int) -> str:
    return f"{size / 1_048_576:.1f} MB" if size >= 1_048_576 else f"{size / 1024:.0f} kB"


class PreviewPanel(QWidget):
    """Right-hand panel."""

    failed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._result: SearchResult | None = None
        self._request = 0
        self.runner = TaskRunner(1, self)
        self.view = ZoomView()
        self.path_label = self._value_label()
        self.size_label = self._value_label()
        self.date_label = self._value_label()
        self._buttons: list[QPushButton] = []
        layout = QVBoxLayout(self)
        layout.addWidget(self.view, stretch=1)
        layout.addLayout(self._zoom_row())
        layout.addLayout(self._details())
        layout.addLayout(self._action_row())
        self.show_result(None)

    @staticmethod
    def _value_label() -> QLabel:
        label = QLabel()
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return label

    def _zoom_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addStretch()
        for text, action in (
            ("−", lambda: self.view.zoom(1 / _ZOOM_STEP)),
            ("Fit", self.view.fit),
            ("+", lambda: self.view.zoom(_ZOOM_STEP)),
        ):
            button = QPushButton(tr(text))
            button.clicked.connect(action)
            row.addWidget(button)
        row.addStretch()
        return row

    def _details(self) -> QFormLayout:
        form = QFormLayout()
        form.addRow(tr("Path:"), self.path_label)
        form.addRow(tr("Size:"), self.size_label)
        form.addRow(tr("EXIF date:"), self.date_label)
        return form

    def _action_row(self) -> QVBoxLayout:
        row = QVBoxLayout()
        for text, action in (
            ("Open image", self._open),
            ("Open in file manager", self._reveal),
            ("Copy path", self._copy),
        ):
            button = QPushButton(tr(text))
            button.clicked.connect(action)
            row.addWidget(button)
            self._buttons.append(button)
        return row

    def show_result(self, result: SearchResult | None) -> None:
        """Show details at once and load the picture in the background."""
        self._result = result
        self._request += 1
        for button in self._buttons:
            button.setEnabled(result is not None)
        self.view.set_pixmap(QPixmap())
        if result is None:
            for label in (self.path_label, self.size_label, self.date_label):
                label.setText("—")
            return
        self.path_label.setText(str(result.path))
        self.size_label.setText(f"{result.width} × {result.height}, {_format_size(result.size)}")
        self.date_label.setText(result.exif_date.replace("T", " ") if result.exif_date else "—")
        self._load(result, self._request)

    def _load(self, result: SearchResult, request: int) -> None:
        def decode() -> QImage | None:
            if request != self._request:  # the selection has already moved on
                return None
            image = load_photo(extended_path(result.path), _PREVIEW_SIDE).image
            data = image.tobytes()
            qimage = QImage(data, image.width, image.height, 3 * image.width, QImage.Format.Format_RGB888)
            return qimage.copy()  # own the pixels

        def show(image: QImage | None) -> None:
            if image is not None and request == self._request:
                self.view.set_pixmap(QPixmap.fromImage(image))

        def missing(_error: BaseException) -> None:
            if request == self._request:
                self.failed.emit(tr("Cannot show {name}").format(name=result.path.name))

        self.runner.run(decode, show, missing)

    def _system_action(self, action: Callable) -> None:
        if self._result is None:
            return
        try:
            action(self._result.path)
        except Exception as error:
            log.warning("System action failed: %s", error)
            self.failed.emit(error_message(error))

    def _open(self) -> None:
        self._system_action(open_file)

    def _reveal(self) -> None:
        self._system_action(open_in_file_manager)

    def _copy(self) -> None:
        if self._result:
            QGuiApplication.clipboard().setText(str(self._result.path))
