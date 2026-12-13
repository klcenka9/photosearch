"""Main window: search bar, library sidebar, result grid and preview."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from PySide6.QtCore import QDate, QEvent, QSettings, Qt, QUrl
from PySide6.QtGui import (
    QAction,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from photosearch import __version__, imaging, updater
from photosearch.config import (
    AppPaths,
    Settings,
    load_last_root,
    save_last_root,
    save_user_settings,
)
from photosearch.errors import (
    MissingApiKeyError,
    ModelMismatchError,
    NoIndexError,
    PhotoSearchError,
    RerankError,
)
from photosearch.gui.duplicates_dialog import DuplicatesDialog
from photosearch.gui.i18n import tr
from photosearch.gui.index_dialog import DownloadDialog, IndexDialog
from photosearch.gui.preview_panel import PreviewPanel
from photosearch.gui.results_model import RESULT_ROLE, ResultsModel
from photosearch.gui.settings_dialog import OFFERED_MODELS, SettingsDialog
from photosearch.gui.thumb_delegate import ThumbnailDelegate
from photosearch.gui.workers import (
    BackgroundCall,
    DownloadWorker,
    IndexWorker,
    ModelService,
    TaskRunner,
    error_message,
)
from photosearch.platform_utils import open_file
from photosearch.rerank import api_key, rerank
from photosearch.search import Filters, SearchResult, search
from photosearch.store import Store

log = logging.getLogger(__name__)


@dataclass
class AppContext:
    """Everything the window needs from outside."""

    paths: AppPaths
    settings: Settings
    model: ModelService
    reranker: Callable = rerank  # replaced in tests: it calls the network
    update_check: Callable | None = None  # set only in the installed application


class MainWindow(QMainWindow):
    """The application window. All core calls go through workers."""

    def __init__(self, context: AppContext) -> None:
        super().__init__()
        self.context = context
        self.folder: Path | None = None
        self.indexed_count = 0
        self._state = QSettings(str(context.paths.data_dir / "gui.ini"), QSettings.Format.IniFormat)
        self._runner = TaskRunner(4, self)
        self._model_ready = False  # the weights are known to be on disk
        self._search_request = 0
        self._searches = 0  # still running in a worker
        self._index_worker: IndexWorker | None = None
        self._downloading: DownloadDialog | None = None
        self._close_requested = False
        self.setWindowTitle("PhotoSearch")
        self.setAcceptDrops(True)
        self._build()
        self._build_menu()
        self._build_shortcuts()
        self._restore()

    # --- construction ----------------------------------------------------

    def _build(self) -> None:
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(self._build_top_bar())
        self.splitter = QSplitter()
        self.splitter.addWidget(self._build_sidebar())
        self.splitter.addWidget(self._build_grid())
        self.preview = PreviewPanel()
        self.preview.failed.connect(self._show_status)
        self.splitter.addWidget(self.preview)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([240, 700, 360])
        layout.addWidget(self.splitter, stretch=1)
        self.setCentralWidget(central)
        self._build_status_bar()

    def _build_top_bar(self) -> QHBoxLayout:
        self.query = QLineEdit()
        self.query.setPlaceholderText(tr("Describe the photo, in Czech or English…"))
        self.query.setClearButtonEnabled(True)
        self.query.returnPressed.connect(self.run_search)
        self.query.setAcceptDrops(False)  # a dropped folder belongs to the window
        self.top_k = QSpinBox()
        self.top_k.setRange(1, 10_000)
        self.top_k.setValue(self.context.settings.top_k)
        self.top_k.setPrefix("K = ")
        self.rerank = QCheckBox(tr("Rerank with AI"))
        self.rerank.setToolTip(tr("Sends the best candidates (reduced copies) and the query to Anthropic."))
        self.search_button = QPushButton(tr("Search"))
        self.search_button.clicked.connect(self.run_search)
        row = QHBoxLayout()
        row.addWidget(self.query, stretch=1)
        self.photo_button = QPushButton(tr("Search by photo…"))
        self.photo_button.clicked.connect(self.choose_photo)
        for widget in (self.top_k, self.rerank, self.search_button, self.photo_button):
            row.addWidget(widget)
        return row

    def _build_sidebar(self) -> QWidget:
        sidebar = QWidget()
        layout = QVBoxLayout(sidebar)
        self.folder_label = QLabel(tr("No folder selected"))
        self.folder_label.setWordWrap(True)
        self.folder_label.setTextFormat(Qt.TextFormat.PlainText)
        self.select_button = QPushButton(tr("Select folder…"))
        self.select_button.clicked.connect(self.choose_folder)
        self.index_button = QPushButton(tr("Index / Update index"))
        self.index_button.clicked.connect(lambda: self.start_indexing())
        self.duplicates_button = QPushButton(tr("Find duplicates…"))
        self.duplicates_button.clicked.connect(self.open_duplicates)
        for widget in (self.folder_label, self.select_button, self.index_button, self.duplicates_button):
            layout.addWidget(widget)
        self.date_filter = QCheckBox(tr("Filter by EXIF date"))
        self.date_from = QDateEdit(QDate.currentDate().addYears(-1))
        self.date_to = QDateEdit(QDate.currentDate())
        layout.addSpacing(16)
        layout.addWidget(self.date_filter)
        for label, edit in (("From", self.date_from), ("To", self.date_to)):
            edit.setCalendarPopup(True)
            edit.setDisplayFormat("yyyy-MM-dd")
            edit.setEnabled(False)
            self.date_filter.toggled.connect(edit.setEnabled)
            layout.addWidget(QLabel(tr(label)))
            layout.addWidget(edit)
        self.subfolder = QComboBox()
        self.subfolder.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._set_subfolders([])
        layout.addSpacing(16)
        layout.addWidget(QLabel(tr("Subfolder")))
        layout.addWidget(self.subfolder)
        layout.addStretch()
        return sidebar

    def _build_grid(self) -> QListView:
        self.results = ResultsModel(
            self.context.paths.thumbnail_dir, self.context.settings.thumbnail_size, self
        )
        self.grid = QListView()
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setUniformItemSizes(True)
        self.grid.setLayoutMode(QListView.LayoutMode.Batched)
        self.grid.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.grid.setItemDelegate(ThumbnailDelegate(self.grid))
        self.grid.setModel(self.results)
        self.grid.selectionModel().currentChanged.connect(self._on_current_changed)
        self.grid.doubleClicked.connect(self._open_result)
        self.grid.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        similar = QAction(tr("Find similar photos"), self.grid)
        similar.triggered.connect(self._find_similar)
        self.grid.addAction(similar)
        return self.grid

    def _build_status_bar(self) -> None:
        self.task_label = QLabel()
        self.count_label = QLabel()
        self._device = ""
        self._gpu_failed = False
        self.device_label = QLabel(tr("Device: {device}").format(device="…"))
        self.statusBar().addWidget(self.task_label, 1)
        self.statusBar().addPermanentWidget(self.count_label)
        self.statusBar().addPermanentWidget(self.device_label)

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu(tr("&File"))
        self.select_action = file_menu.addAction(tr("Select folder…"), self.choose_folder)
        self.reindex_action = file_menu.addAction(tr("Re-index…"), lambda: self.confirm_reindex())
        file_menu.addAction(tr("Find duplicates…"), self.open_duplicates)
        file_menu.addSeparator()
        file_menu.addAction(tr("Quit"), self.close)
        settings_menu = self.menuBar().addMenu(tr("&Settings"))
        self.settings_action = settings_menu.addAction(tr("Settings…"), self.open_settings)
        self.model_action = settings_menu.addAction(tr("Install a better model…"), self.choose_model)
        help_menu = self.menuBar().addMenu(tr("&Help"))
        help_menu.addAction(tr("About"), self._about)
        if self.context.update_check:
            help_menu.addAction(tr("Check for updates…"), lambda: self.check_for_updates(manual=True))
        help_menu.addAction(tr("Open log folder"), self._open_log_folder)

    def _build_shortcuts(self) -> None:
        QShortcut(QKeySequence(QKeySequence.StandardKey.Find), self, self.focus_search)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.clear_search)
        # Not the view's `activated` signal: some desktops emit it on a single click.
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            shortcut = QShortcut(QKeySequence(key), self.grid, self.open_preview)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.query.installEventFilter(self)

    def focus_search(self) -> None:
        self.query.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.query.selectAll()

    def clear_search(self) -> None:
        self.query.clear()
        self.query.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def open_preview(self) -> None:
        """Show the selected photo in the preview panel and give it the focus."""
        current = self.grid.currentIndex()
        if not current.isValid():
            return
        sizes = self.splitter.sizes()
        if sizes[2] == 0:  # collapsed by the user
            sizes[1], sizes[2] = max(0, sizes[1] - 360), 360
            self.splitter.setSizes(sizes)
        self.preview.view.fit()
        self.preview.view.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def eventFilter(self, watched, event) -> bool:
        """Down arrow leaves the search box for the results."""
        if (
            watched is self.query
            and event.type() == QEvent.Type.KeyPress
            and event.key() == Qt.Key.Key_Down
            and self.results.rowCount()
        ):
            if not self.grid.currentIndex().isValid():
                self.grid.setCurrentIndex(self.results.index(0))
            self.grid.setFocus(Qt.FocusReason.ShortcutFocusReason)
            return True
        return super().eventFilter(watched, event)

    # --- startup and persistence ----------------------------------------

    def start(self) -> None:
        """Begin the background work that needs a visible window."""
        self._runner.run(self.context.model.device, self._on_device, self._on_device_error)
        self._runner.run(self.context.model.is_cached, self._on_model_checked, self._show_error)
        if self.context.update_check:
            self.check_for_updates()

    def _restore(self) -> None:
        geometry = self._state.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        else:
            self.resize(1300, 800)
        splitter = self._state.value("splitter")
        if splitter:
            self.splitter.restoreState(splitter)
        self.top_k.setValue(int(self._state.value("top_k", self.context.settings.top_k)))
        self.rerank.setChecked(self._state.value("rerank") == "yes")
        last = load_last_root(self.context.paths)
        if last and last.is_dir():
            self.set_folder(last)
        else:
            self._set_count(0)

    def _save(self) -> None:
        self._state.setValue("geometry", self.saveGeometry())
        self._state.setValue("splitter", self.splitter.saveState())
        self._state.setValue("top_k", self.top_k.value())
        self._state.setValue("rerank", "yes" if self.rerank.isChecked() else "no")
        self._state.sync()

    def closeEvent(self, event) -> None:
        if self._index_worker is not None:
            # Let the worker save its progress; close when it reports back.
            self._close_requested = True
            self._index_worker.control.cancel()
            self._show_status(tr("Saving indexing progress before closing…"))
            self.setEnabled(False)
            event.ignore()
            return
        self._save()
        self.hide()  # waiting for running tasks must not look like a freeze
        for runner in (self._runner, self.results.loader, self.preview.runner):
            runner.close()
        super().closeEvent(event)

    # --- model -----------------------------------------------------------

    def _on_device(self, device: str) -> None:
        self._device = device
        self.device_label.setText(tr("Device: {device}").format(device=device.upper()))

    def _note_device(self, device: str) -> None:
        """Show where the model ended up, and say so if the GPU was given up."""
        failed = device == "cpu" and self._device == "cuda"
        self._on_device(device)
        if failed:
            self._gpu_failed = True
            self.show_message(
                tr("The graphics card cannot be used"),
                tr("The model cannot run on this graphics card (not enough free memory, or the card is not supported), so the processor is used. It is much slower."),
            )

    def _on_device_error(self, error: BaseException) -> None:
        self.device_label.setText(tr("Device: unavailable"))
        self._show_error(error)

    def _on_model_checked(self, cached: bool) -> None:
        if not cached:
            self.download_model()
            return
        self._model_ready = True
        self._show_status(tr("Loading the model…"))
        self._runner.run(self.context.model.get, self._on_model_loaded, self._show_error)

    def _on_model_loaded(self, encoder) -> None:
        if encoder.device:
            self._note_device(encoder.device)
        if self.task_label.text() == tr("Loading the model…"):
            self._show_status(tr("Ready"))

    def download_model(self) -> None:
        """Show the download dialog unless one is already open."""
        if self._downloading is not None:
            self._downloading.raise_()
            return
        worker = DownloadWorker(self.context.model, self)
        dialog = DownloadDialog(worker, self.context.model.model_id, self)
        dialog.ready.connect(lambda: self._on_model_checked(True))
        dialog.failed.connect(lambda message: self.show_message(tr("Model download failed"), message))
        dialog.finished.connect(self._download_closed)
        self._downloading = dialog
        self.settings_action.setEnabled(False)
        dialog.show()
        worker.start()

    def _download_closed(self) -> None:
        self._downloading = None
        self.settings_action.setEnabled(self._index_worker is None)

    def _with_model(self, action: Callable[[], None]) -> None:
        """Run `action` once the model is on disk, downloading it first if not."""
        if self._model_ready:
            action()
            return

        model = self.context.model

        def checked(cached: bool) -> None:
            if model is not self.context.model:  # changed in the settings meanwhile
                return
            if cached:
                self._model_ready = True
                action()
            else:
                self.download_model()

        # Checking imports PyTorch the first time, so it happens in a worker.
        self._runner.run(self.context.model.is_cached, checked, self._show_error)

    # --- library ---------------------------------------------------------

    def choose_folder(self) -> None:
        start = str(self.folder or Path.home())
        chosen = QFileDialog.getExistingDirectory(self, tr("Select the photo folder"), start)
        if chosen:
            self.set_folder(Path(chosen))

    def set_folder(self, folder: Path) -> None:
        """Make `folder` the library; its index is read in the background."""
        if self._index_worker is not None:
            self._show_status(tr("Wait for indexing to finish before changing the folder."))
            return
        try:
            self.folder = folder.resolve()
            self.context.paths.ensure()
            save_last_root(self.context.paths, self.folder)
        except OSError as error:
            log.warning("Cannot use folder %s: %s", folder, error)
            message = tr("Cannot use the folder {folder}: {reason}")
            self.show_message(tr("Unreadable folder"), message.format(folder=folder, reason=error.strerror))
            return
        self.folder_label.setText(str(self.folder))
        self._search_request += 1  # results of a running search are obsolete
        self.results.set_results([])
        self.preview.show_result(None)
        self._set_subfolders([])
        self.refresh_library()

    def refresh_library(self) -> None:
        folder, data_dir = self.folder, self.context.paths.data_dir
        if folder is None:
            return

        def read() -> tuple[Path, int, list[str]]:
            try:
                with Store.open(folder, data_dir) as store:
                    return folder, store.count(), store.subfolders()
            except NoIndexError:
                return folder, 0, []

        self._runner.run(read, self._on_library, self._show_error)

    def _on_library(self, library: tuple[Path, int, list[str]]) -> None:
        folder, count, subfolders = library
        if folder != self.folder:
            return
        self._set_count(count)
        self._set_subfolders(subfolders)
        if not count:
            self._show_status(tr('Not indexed yet: press "Index / Update index".'))

    def _set_count(self, count: int) -> None:
        self.indexed_count = count
        self.count_label.setText(tr("Indexed: {count} images").format(count=f"{count:,}"))

    def _set_subfolders(self, subfolders: list[str]) -> None:
        current = self.subfolder.currentData()
        self.subfolder.clear()
        self.subfolder.addItem(tr("All folders"), "")
        for folder in subfolders:
            self.subfolder.addItem(folder, folder)
        self.subfolder.setCurrentIndex(max(0, self.subfolder.findData(current)))

    # --- indexing --------------------------------------------------------

    def confirm_reindex(self, reason: str = "") -> None:
        question = tr("Re-index embeds every photo again, which can take hours. Continue?")
        answer = QMessageBox.question(self, tr("Re-index"), reason + question)
        if answer == QMessageBox.StandardButton.Yes:
            self.start_indexing(rebuild=True)

    def start_indexing(self, rebuild: bool = False) -> None:
        if self._index_worker is not None:
            return
        if self.folder is None:
            self.choose_folder()
        if self.folder is None:
            return
        self._with_model(lambda: self._launch_indexing(rebuild))

    def _launch_indexing(self, rebuild: bool) -> None:
        if self._index_worker is not None:
            return
        self._warn_without_gpu()
        worker = IndexWorker(
            self.folder, self.context.paths, self.context.settings, self.context.model, rebuild, self
        )
        dialog = IndexDialog(worker, self)
        worker.succeeded.connect(self._on_indexed)
        worker.failed.connect(self._on_index_failed)
        worker.finished.connect(self._on_index_thread_finished)
        self._index_worker = worker
        self._set_indexing(True)
        dialog.show()
        worker.start()

    def _warn_without_gpu(self) -> None:
        if self._device != "cpu" or self._gpu_failed or self._state.value("cpu_warned"):
            return
        self._state.setValue("cpu_warned", "yes")
        self.show_message(
            tr("No GPU found"),
            tr("No CUDA graphics card was found, so the CPU is used. Indexing a large folder will take very long."),
        )

    def _set_indexing(self, active: bool) -> None:
        for control in (
            self.select_button, self.index_button, self.select_action,
            self.reindex_action, self.settings_action,
        ):
            control.setEnabled(not active)
        self._show_status(tr("Indexing…") if active else tr("Ready"))

    def _on_indexed(self, _stats) -> None:
        self.refresh_library()

    def _on_index_failed(self, error: BaseException) -> None:
        self.refresh_library()
        if isinstance(error, ModelMismatchError) and not self._close_requested:
            self._index_worker.wait()
            self._index_worker = None
            self._set_indexing(False)
            self.confirm_reindex(tr("The index was built with a different model. "))

    def _on_index_thread_finished(self) -> None:
        worker = self.sender()
        if worker is self._index_worker:
            self._index_worker = None
            self._set_indexing(False)
        worker.deleteLater()
        if self._close_requested and self._index_worker is None:
            self.close()

    # --- search ----------------------------------------------------------

    def filters(self) -> Filters:
        chosen: tuple[date | None, date | None] = (None, None)
        if self.date_filter.isChecked():
            chosen = (self.date_from.date().toPython(), self.date_to.date().toPython())
        return Filters(*chosen, subfolder=self.subfolder.currentData() or "")

    def run_search(self) -> None:
        text = self.query.text().strip()
        if not text:
            return
        if self.folder is None:
            self.show_message(tr("No folder"), tr("Select and index a photo folder first."))
            return
        def encode(encoder):
            return encoder.encode_text(text)

        self._with_model(lambda: self._launch_search(encode, text))

    def choose_photo(self) -> None:
        patterns = " ".join(f"*{suffix}" for suffix in sorted(imaging.ALL_EXTENSIONS))
        name, _filter = QFileDialog.getOpenFileName(
            self, tr("Search by photo…"), "", f"{tr('Photos')} ({patterns} {patterns.upper()})"
        )
        if name:
            self.search_by_photo(Path(name))

    def search_by_photo(self, photo: Path) -> None:
        """Show the photos that look like `photo`."""
        if self.folder is None:
            self.show_message(tr("No folder"), tr("Select and index a photo folder first."))
            return

        def encode(encoder):
            return encoder.encode_images([imaging.load_photo(photo).image])[0]

        self.query.clear()
        self._with_model(lambda: self._launch_search(encode, None))

    def _find_similar(self) -> None:
        current = self.grid.currentIndex()
        if current.isValid():
            self.search_by_photo(current.data(RESULT_ROLE).path)

    def _wants_rerank(self) -> bool:
        """True if the box is ticked and there is a key; explains a missing one."""
        if not self.rerank.isChecked():
            return False
        try:
            api_key(self.context.settings)
        except MissingApiKeyError as error:
            self.show_message(tr("API key missing"), error_message(error))
            return False
        return True

    def _launch_search(self, encode: Callable, text: str | None) -> None:
        """Search for the vector `encode` makes; `text` is None for a photo query."""
        folder, data_dir = self.folder, self.context.paths.data_dir
        model, filters, top_k = self.context.model, self.filters(), self.top_k.value()
        settings = self.context.settings
        reranking = text is not None and self._wants_rerank()
        # The model should see all its candidates even when K is smaller.
        wanted = max(top_k, settings.rerank_candidates) if reranking else top_k
        self._search_request += 1
        request = self._search_request

        def work() -> list[SearchResult]:
            with Store.open(folder, data_dir) as store:
                encoder = model.get()
                store.check_model(encoder.model_id, encoder.dim)
                return search(store, encode(encoder), wanted, filters)

        def done(results: list[SearchResult]) -> None:
            self._searches -= 1
            if request != self._search_request:
                return
            self._show_results(results[:top_k])
            if reranking and results:
                self._launch_rerank(request, text, results, top_k)

        def failed(error: BaseException) -> None:
            self._searches -= 1
            if request != self._search_request:
                return
            self._show_status(tr("Search failed"))
            if isinstance(error, ModelMismatchError):
                self.confirm_reindex(tr("The index was built with a different model. "))
            else:
                self._show_error(error)

        self._show_status(tr("Searching…"))
        self._searches += 1
        self._runner.run(work, done, failed)

    def _show_results(self, results: list[SearchResult]) -> None:
        self.preview.show_result(None)
        self.results.set_results(results)
        self.grid.scrollToTop()
        count = tr("{count} results").format(count=len(results))
        self._show_status(count if results else tr("No matching photos"))

    def _launch_rerank(self, request: int, text: str, results: list, top_k: int) -> None:
        reranker, settings = self.context.reranker, self.context.settings
        thumbnails = self.context.paths.thumbnail_dir

        def work() -> tuple[int, list | None, str, int]:
            try:
                return request, reranker(results, text, settings, thumbnails), "", top_k
            except RerankError as error:
                return request, None, str(error), top_k

        call = BackgroundCall(work, self)
        call.succeeded.connect(self._on_reranked)
        call.failed.connect(self._on_rerank_crashed)
        self._show_status(tr("Reranking with AI…"))
        call.start()

    def _on_reranked(self, outcome: tuple) -> None:
        request, ranked, reason, top_k = outcome
        if request != self._search_request:
            return
        if ranked is None:
            self._warn_rerank(tr(reason))
            return
        current = self.grid.currentIndex()
        selected = current.data(RESULT_ROLE).rel_path if current.isValid() else None
        self._show_results(ranked[:top_k])
        for row, result in enumerate(ranked[:top_k]):
            if result.rel_path == selected:
                self.grid.setCurrentIndex(self.results.index(row))
        count = len(ranked[:top_k])
        self._show_status(tr("{count} results, reranked by AI").format(count=count))

    def _on_rerank_crashed(self, error: BaseException) -> None:
        self._warn_rerank(type(error).__name__)

    def _warn_rerank(self, reason: str) -> None:
        message = tr("AI rerank failed ({reason}); showing the local order.").format(reason=reason)
        self._show_status(message)
        self.show_message(tr("Rerank with AI"), message)  # does not block

    # --- settings --------------------------------------------------------

    def open_settings(self) -> None:
        if self._searches:
            self._show_status(tr("Wait for the current search to finish."))
            return
        dialog = SettingsDialog(self.context.settings, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.apply_settings(dialog.changes())
        dialog.deleteLater()

    def choose_model(self) -> None:
        """Offer the stronger models; choosing one downloads it."""
        if self._searches or self._index_worker is not None or self._downloading is not None:
            self._show_status(tr("Wait for the current task to finish."))
            return
        current = self.context.settings.model_id
        ids = [model_id for model_id, _label in OFFERED_MODELS]
        labels = [tr(label) for _model_id, label in OFFERED_MODELS]
        label, accepted = QInputDialog.getItem(
            self,
            tr("Install a better model…"),
            tr("The chosen model is downloaded now. Then index your folder again."),
            labels,
            ids.index(current) if current in ids else 0,
            False,
        )
        if accepted and ids[labels.index(label)] != current:
            self.apply_settings({"model_id": ids[labels.index(label)]})

    def apply_settings(self, changes: dict) -> None:
        """Save changed settings and use them at once (language after a restart)."""
        if not changes:
            return
        try:
            save_user_settings(self.context.paths.config_file, changes)
        except OSError as error:
            message = tr("Cannot save the settings: {reason}").format(reason=error.strerror)
            self.show_message(tr("Settings"), message)
            return
        self.context.settings = replace(self.context.settings, **changes)
        self._show_status(tr("Settings saved."))
        if "model_id" in changes:
            self._switch_model(changes["model_id"])
        if "language" in changes:
            self.show_message(tr("Settings"), tr("Restart PhotoSearch to change the language."))

    def _switch_model(self, model_id: str) -> None:
        old = self.context.model
        self.context.model = old.with_model(model_id)
        self._model_ready = False
        self._search_request += 1  # results from the old model are obsolete
        self.results.set_results([])
        self.preview.show_result(None)
        model = self.context.model

        def check(_result) -> None:
            def checked(cached: bool) -> None:
                if model is self.context.model:
                    self._on_model_checked(cached)

            self._runner.run(model.is_cached, checked, self._show_error)

        # Free the old model first; two of them do not fit on a small card.
        self._runner.run(old.release, check, self._show_error)

    def _on_current_changed(self, current, _previous) -> None:
        self.preview.show_result(current.data(RESULT_ROLE) if current.isValid() else None)

    def _open_result(self, index) -> None:
        try:
            open_file(index.data(RESULT_ROLE).path)
        except Exception as error:
            self._show_error(error)

    # --- drag and drop ---------------------------------------------------

    @staticmethod
    def _dropped_folder(event: QDragEnterEvent | QDropEvent) -> Path | None:
        for url in event.mimeData().urls():
            if url.isLocalFile() and Path(url.toLocalFile()).is_dir():
                return Path(url.toLocalFile())
        return None

    @staticmethod
    def _dropped_photo(event: QDragEnterEvent | QDropEvent) -> Path | None:
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if url.isLocalFile() and path.suffix.lower() in imaging.ALL_EXTENSIONS and path.is_file():
                return path
        return None

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._dropped_photo(event) or (
            self._index_worker is None and self._dropped_folder(event)
        ):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        folder = self._dropped_folder(event)
        if folder:
            event.acceptProposedAction()
            self.set_folder(folder)
            return
        photo = self._dropped_photo(event)
        if photo:
            event.acceptProposedAction()
            self.search_by_photo(photo)

    # --- duplicates ------------------------------------------------------

    def open_duplicates(self) -> None:
        if self.folder is None or not self.indexed_count:
            self.show_message(tr("No folder"), tr("Select and index a photo folder first."))
            return
        if self._index_worker is not None:
            self._show_status(tr("Wait for indexing to finish before looking for duplicates."))
            return
        try:
            dialog = DuplicatesDialog(self.folder, self.context.paths.data_dir, self)
        except PhotoSearchError as error:
            self._show_error(error)
            return
        dialog.exec()
        dialog.deleteLater()
        self._search_request += 1  # shown results may point to removed files
        self.results.set_results([])
        self.preview.show_result(None)
        self.refresh_library()

    # --- updates ---------------------------------------------------------

    def check_for_updates(self, manual: bool = False) -> None:
        """Offer a newer release; stay silent at startup if there is none."""

        def found(update) -> None:
            if update:
                self._offer_update(update)
            elif manual:
                self._show_status(tr("PhotoSearch is up to date."))

        def failed(error: BaseException) -> None:
            if manual:
                self._show_status(tr("Cannot check for updates."))

        call = BackgroundCall(self.context.update_check, self)
        call.succeeded.connect(found)
        call.failed.connect(failed)
        call.start()

    def _offer_update(self, update) -> None:
        text = tr("Version {version} is available. Download and install it now? PhotoSearch will restart.")
        box = QMessageBox(
            QMessageBox.Icon.Question,
            tr("Update"),
            text.format(version=update.version),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            self,
        )
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def answered(button: int) -> None:
            if button == QMessageBox.StandardButton.Yes:
                self._download_update(update)

        box.finished.connect(answered)
        box.open()

    def _download_update(self, update) -> None:
        call = BackgroundCall(lambda: updater.download(update), self)
        call.succeeded.connect(self._install_update)
        call.failed.connect(lambda _error: self._show_status(tr("The update could not be downloaded.")))
        self._show_status(tr("Downloading the update…"))
        call.start()

    def _install_update(self, installer: Path) -> None:
        if self._index_worker is not None:
            self.show_message(tr("Update"), tr("Indexing is running. Use Help > Check for updates when it ends."))
            return
        try:
            updater.install(installer)
        except OSError:
            log.exception("The installer could not be started")
            self._show_status(tr("The update could not be downloaded."))
            return
        self.close()

    # --- messages --------------------------------------------------------

    def _show_status(self, text: str) -> None:
        self.task_label.setText(text)

    def show_message(self, title: str, message: str) -> None:
        """A friendly, non-blocking error or warning dialog."""
        box = QMessageBox(QMessageBox.Icon.Warning, title, message, parent=self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def _show_error(self, error: BaseException) -> None:
        self.show_message("PhotoSearch", error_message(error))

    def _about(self) -> None:
        text = tr("PhotoSearch {version}\nLocal semantic photo search.\nModel: {model}")
        QMessageBox.about(
            self,
            tr("About PhotoSearch"),
            text.format(version=__version__, model=self.context.model.model_id),
        )

    def _open_log_folder(self) -> None:
        folder = self.context.paths.log_dir
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
