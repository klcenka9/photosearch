"""Background threads that call the core; the UI thread never blocks on it."""

import logging
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QRunnable, QThread, QThreadPool, Qt, Signal, Slot

from photosearch import import_embedder
from photosearch.config import AppPaths, Settings
from photosearch.errors import PhotoSearchError
from photosearch.gui.i18n import tr
from photosearch.indexer import IndexControl, Progress, index_folder
from photosearch.store import Store

log = logging.getLogger(__name__)

_PROGRESS_INTERVAL = 0.1  # seconds; more often only floods the event loop


def error_message(error: BaseException) -> str:
    """Text for a dialog; unexpected errors keep their details in the log."""
    if isinstance(error, PhotoSearchError):
        name = type(error).__name__
        explanation = tr(name)  # translations are keyed by the error's class
        return str(error) if explanation == name else f"{explanation}\n\n{error}"
    if "out of memory" in str(error).lower():
        return tr("The graphics card ran out of memory. Lower the batch size or close other programs.")
    return tr("Something went wrong. Details are in the log (Help > Open log folder).")


def _log_failure(error: BaseException) -> None:
    if isinstance(error, PhotoSearchError):
        log.warning("%s", error)
    else:
        log.error("Background task failed", exc_info=error)


class _Task(QRunnable):
    def __init__(self, work: Callable[[], Any], finished: Callable[[Any, BaseException | None], None]):
        super().__init__()
        self._work = work
        self._finished = finished

    def run(self) -> None:
        try:
            result = self._work()
        except BaseException as error:  # everything must reach the UI thread
            _log_failure(error)
            self._finished(None, error)
        else:
            self._finished(result, None)


class TaskRunner(QObject):
    """Run functions in a thread pool and call back on the UI thread."""

    _done = Signal(object, object, object, object)

    def __init__(self, threads: int, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(threads)
        self._closed = False
        # Queued because the signal is emitted from a worker to an object here.
        self._done.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    def run(
        self,
        work: Callable[[], Any],
        on_done: Callable[[Any], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
        priority: int = 0,
    ) -> None:
        def finished(result: Any, error: BaseException | None) -> None:
            if not self._closed:
                self._done.emit(on_done, on_error, result, error)

        self.pool.start(_Task(work, finished), priority)

    @Slot(object, object, object, object)
    def _deliver(self, on_done, on_error, result, error) -> None:
        if self._closed:
            return
        if error is None and on_done:
            on_done(result)
        elif error is not None and on_error:
            on_error(error)

    def close(self) -> None:
        """Drop queued work and wait for running work to finish."""
        self._closed = True
        self.pool.clear()
        self.pool.waitForDone()


class LockedEncoder:
    """Lets search and indexing share one model without using the GPU at once."""

    def __init__(self, encoder: Any) -> None:
        self._encoder = encoder
        self._lock = threading.Lock()
        self.model_id: str = encoder.model_id
        self.dim: int = encoder.dim
        self.device: str | None = getattr(encoder, "device", None)

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        with self._lock:
            return self._encoder.encode_images(images)

    def encode_text(self, text: str) -> np.ndarray:
        with self._lock:
            return self._encoder.encode_text(text)


def _load_embedder(model_id: str) -> Any:
    return import_embedder().Embedder(model_id)  # loads PyTorch


def _is_cached(model_id: str) -> bool:
    return import_embedder().is_model_cached(model_id)


def _probe_device() -> str:
    return import_embedder().best_device()


def _download(model_id: str, on_progress: Callable, is_cancelled: Callable) -> None:
    import_embedder().download_model(model_id, on_progress, is_cancelled)


class ModelService:
    """Owns the model; loads it once, on whichever worker needs it first.

    The callables exist so that tests can replace PyTorch and the network.
    """

    def __init__(
        self,
        model_id: str,
        factory: Callable[[str], Any] = _load_embedder,
        is_cached: Callable[[str], bool] = _is_cached,
        device: Callable[[], str] = _probe_device,
        download: Callable = _download,
    ) -> None:
        self.model_id = model_id
        self._factory = factory
        self._is_cached = is_cached
        self._device = device
        self._download = download
        self._encoder: LockedEncoder | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._encoder is not None

    def get(self) -> LockedEncoder:
        """Return the model, loading it if needed. Call from a worker."""
        with self._lock:
            if self._encoder is None:
                self._encoder = LockedEncoder(self._factory(self.model_id))
            return self._encoder

    def with_model(self, model_id: str) -> "ModelService":
        """A service for another model, using the same loaders."""
        return ModelService(
            model_id, self._factory, self._is_cached, self._device, self._download
        )

    def release(self) -> None:
        """Forget the loaded model and free its GPU memory. Call from a worker."""
        with self._lock:  # waits for a load in progress
            self._encoder = None
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def is_cached(self) -> bool:
        return self._is_cached(self.model_id)

    def device(self) -> str:
        """The device the loaded model is on, else the one it would get."""
        encoder = self._encoder
        return (encoder.device if encoder else None) or self._device()

    def download(self, on_progress: Callable, is_cancelled: Callable) -> None:
        self._download(self.model_id, on_progress, is_cancelled)


class IndexWorker(QThread):
    """One indexing run in its own thread, with pause and cancel."""

    progressed = Signal(object)  # Progress
    succeeded = Signal(object)  # IndexStats
    failed = Signal(object)  # BaseException

    def __init__(
        self,
        folder,
        paths: AppPaths,
        settings: Settings,
        model: ModelService,
        rebuild: bool = False,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.control = IndexControl()
        self._folder = folder
        self._paths = paths
        self._settings = settings
        self._model = model
        self._rebuild = rebuild
        self._last_progress = 0.0

    def run(self) -> None:
        try:
            encoder = self._model.get()
            with Store.open(self._folder, self._paths.data_dir, create=True) as store:
                if self._rebuild:
                    store.clear()
                stats = index_folder(
                    store, encoder, self._settings, self._paths, self.control, self._report
                )
        except BaseException as error:
            _log_failure(error)
            self.failed.emit(error)
        else:
            self.succeeded.emit(stats)

    def _report(self, progress: Progress) -> None:
        now = time.monotonic()
        if progress.done == progress.total or now - self._last_progress >= _PROGRESS_INTERVAL:
            self._last_progress = now
            self.progressed.emit(progress)


class BackgroundCall(QObject):
    """One slow network call in a daemon thread, so that quitting never waits."""

    succeeded = Signal(object)
    failed = Signal(object)

    def __init__(self, work: Callable[[], Any], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._work = work

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            try:
                result = self._work()
            except BaseException as error:  # everything must reach the UI thread
                _log_failure(error)
                self.failed.emit(error)
            else:
                self.succeeded.emit(result)
        except RuntimeError:  # the window is already gone
            log.debug("Result of a background call was dropped")


class DownloadWorker(QObject):
    """Model download in a daemon thread, so that quitting is never blocked."""

    progressed = Signal(object, object)  # bytes done, bytes total
    succeeded = Signal()
    failed = Signal(object)

    def __init__(self, model: ModelService, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = model
        self._cancelled = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def cancel(self) -> None:
        self._cancelled.set()

    def _run(self) -> None:
        try:
            self._model.download(self.progressed.emit, self._cancelled.is_set)
        except BaseException as error:
            if not self._cancelled.is_set():
                _log_failure(error)
                self.failed.emit(error)
        else:
            self.succeeded.emit()
