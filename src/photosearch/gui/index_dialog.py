"""Progress dialogs for indexing and for the first-run model download."""

import logging
import time

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from photosearch.gui.i18n import tr
from photosearch.gui.workers import DownloadWorker, IndexWorker, error_message
from photosearch.indexer import IndexStats, Progress

log = logging.getLogger(__name__)


def format_duration(seconds: float) -> str:
    """Format a duration as h:mm:ss or m:ss."""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


class RateMeter:
    """Images per second and time left, ignoring time spent paused."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._start: float | None = None
        self._first = 0
        self._paused_at: float | None = None
        self._paused = 0.0

    def pause(self) -> None:
        self._paused_at = self._clock()

    def resume(self) -> None:
        if self._paused_at is not None:
            self._paused += self._clock() - self._paused_at
            self._paused_at = None

    def update(self, done: int, total: int) -> tuple[float, float] | None:
        """Return (rate, seconds left), or None while there is too little data."""
        now = self._clock()
        if self._start is None:
            self._start, self._first = now, done
            return None
        elapsed = now - self._start - self._paused
        if elapsed < 1 or done <= self._first:
            return None
        rate = (done - self._first) / elapsed
        return rate, (total - done) / rate


class IndexDialog(QDialog):
    """Non-modal, so searching stays possible while indexing runs."""

    def __init__(self, worker: IndexWorker, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Indexing photos"))
        self.setMinimumWidth(520)
        self._worker = worker
        self._meter = RateMeter()
        self._running = True
        self.status = QLabel(tr("Loading the model and scanning the folder…"))
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)  # busy until the first file
        self.rate = QLabel(" ")
        self.current = QLabel(" ")
        self.current.setTextFormat(Qt.TextFormat.PlainText)
        self.pause_button = QPushButton(tr("Pause"))
        self.cancel_button = QPushButton(tr("Cancel"))
        self.pause_button.clicked.connect(self._toggle_pause)
        self.cancel_button.clicked.connect(self.reject)
        self._build()
        worker.progressed.connect(self._on_progress)
        worker.succeeded.connect(self._on_success)
        worker.failed.connect(self._on_failure)

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        for widget in (self.status, self.bar, self.rate, self.current):
            layout.addWidget(widget)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.pause_button)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)

    def _toggle_pause(self) -> None:
        if self.pause_button.text() == tr("Pause"):
            self._worker.control.pause()
            self._meter.pause()
            self.pause_button.setText(tr("Resume"))
            self.status.setText(tr("Paused"))
        else:
            self._worker.control.resume()
            self._meter.resume()
            self.pause_button.setText(tr("Pause"))
            self.status.setText(tr("Indexing…"))

    def reject(self) -> None:
        """Cancel while running (also Esc and the close button); close afterwards."""
        if not self._running:
            super().reject()
            return
        self._worker.control.cancel()
        self.status.setText(tr("Cancelling; saving progress…"))
        self.pause_button.setEnabled(False)
        self.cancel_button.setEnabled(False)

    def _on_progress(self, progress: Progress) -> None:
        self.bar.setRange(0, progress.total)
        self.bar.setValue(progress.done)
        if self.cancel_button.isEnabled() and self.pause_button.text() == tr("Pause"):
            message = tr("Indexing {done} of {total}")
            self.status.setText(message.format(done=progress.done, total=progress.total))
        estimate = self._meter.update(progress.done, progress.total)
        if estimate:
            rate, left = estimate
            message = tr("{rate} images/s, about {left} left")
            self.rate.setText(message.format(rate=f"{rate:.1f}", left=format_duration(left)))
        name = self.current.fontMetrics().elidedText(
            progress.current, Qt.TextElideMode.ElideMiddle, self.current.width()
        )
        self.current.setText(name)

    def _finished(self, message: str) -> None:
        self._running = False
        self.status.setText(message)
        self.status.setWordWrap(True)
        self.rate.setText(" ")
        self.current.setText(" ")
        self.bar.setRange(0, 1)
        self.bar.setValue(1)
        self.pause_button.hide()
        self.cancel_button.setText(tr("Close"))
        self.cancel_button.setEnabled(True)

    def _on_success(self, stats: IndexStats) -> None:
        if stats.cancelled:
            self._finished(tr("Cancelled. Progress is saved; run the update again to continue."))
            return
        summary = tr("Done. {indexed} indexed, {known} already known, {removed} removed.").format(
            indexed=stats.embedded, known=stats.unchanged + stats.reused, removed=stats.deleted
        )
        if stats.failed:
            summary += tr(" {failed} files could not be read (see errors.log).").format(failed=stats.failed)
        self._finished(summary)

    def _on_failure(self, error: BaseException) -> None:
        self._finished(error_message(error))


class DownloadDialog(QDialog):
    """Shown while the model is downloaded for the first time."""

    ready = Signal()
    failed = Signal(str)

    def __init__(self, worker: DownloadWorker, model_id: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(tr("Downloading the model"))
        self.setMinimumWidth(460)
        self._worker = worker
        message = tr("Downloading {model}. This happens only once and can be several GB.")
        text = QLabel(message.format(model=model_id))
        text.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.amount = QLabel(" ")
        cancel = QPushButton(tr("Cancel"))
        cancel.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        for widget in (text, self.bar, self.amount):
            layout.addWidget(widget)
        layout.addWidget(cancel, alignment=Qt.AlignmentFlag.AlignRight)
        worker.progressed.connect(self._on_progress)
        worker.succeeded.connect(self._on_success)
        worker.failed.connect(self._on_failure)

    def _on_progress(self, done: int, total: int) -> None:
        if total > 0:
            # Per mille: byte counts overflow QProgressBar's 32-bit range.
            self.bar.setRange(0, 1000)
            self.bar.setValue(min(1000, done * 1000 // total))
            message = tr("{done} of {total} MB")
            self.amount.setText(message.format(done=f"{done / 1e6:,.0f}", total=f"{total / 1e6:,.0f}"))

    def _on_success(self) -> None:
        self.accept()
        self.ready.emit()

    def _on_failure(self, error: BaseException) -> None:
        self.reject()
        self.failed.emit(error_message(error))

    def reject(self) -> None:
        self._worker.cancel()
        super().reject()
