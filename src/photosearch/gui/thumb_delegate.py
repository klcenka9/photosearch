"""Paints one result tile: thumbnail, score and file name."""

import logging

from PySide6.QtCore import QModelIndex, QRect, QSize, Qt
from PySide6.QtGui import QPainter, QPalette
from PySide6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem

from photosearch.gui.i18n import tr
from photosearch.gui.results_model import RESULT_ROLE

log = logging.getLogger(__name__)

IMAGE_SIDE = 200
_MARGIN = 8


def score_text(result) -> str:
    """The similarity, preceded by the AI score when there is one."""
    local = tr("score {score}").format(score=f"{result.score:.3f}")
    return local if result.rerank_score is None else f"AI {result.rerank_score}/10 · {local}"


class ThumbnailDelegate(QStyledItemDelegate):
    """Fixed-size tiles, so the view can lay out thousands of them quickly."""

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        line = option.fontMetrics.height()
        side = IMAGE_SIDE + 2 * _MARGIN
        return QSize(side, side + 2 * line + _MARGIN)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        result = index.data(RESULT_ROLE)
        if result is None:
            return
        painter.save()
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if selected:
            painter.fillRect(option.rect, option.palette.highlight())
        area = QRect(option.rect.left() + _MARGIN, option.rect.top() + _MARGIN, IMAGE_SIDE, IMAGE_SIDE)
        self._paint_image(painter, option, area, index)
        role = QPalette.ColorRole.HighlightedText if selected else QPalette.ColorRole.Text
        painter.setPen(option.palette.color(role))
        line = option.fontMetrics.height()
        text = QRect(area.left(), area.bottom() + _MARGIN // 2, IMAGE_SIDE, line)
        name = option.fontMetrics.elidedText(result.path.name, Qt.TextElideMode.ElideMiddle, IMAGE_SIDE)
        painter.drawText(text, Qt.AlignmentFlag.AlignCenter, name)
        painter.drawText(text.translated(0, line), Qt.AlignmentFlag.AlignCenter, score_text(result))
        painter.restore()

    def _paint_image(self, painter, option, area: QRect, index: QModelIndex) -> None:
        pixmap = index.data(Qt.ItemDataRole.DecorationRole)
        if pixmap is None or pixmap.isNull():
            painter.fillRect(area, option.palette.alternateBase())
            label = tr("loading") if pixmap is None else tr("no preview")
            painter.setPen(option.palette.color(QPalette.ColorRole.PlaceholderText))
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, label)
            return
        size = pixmap.size().scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRect(0, 0, size.width(), size.height())
        target.moveCenter(area.center())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(target, pixmap)
