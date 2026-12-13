"""GUI smoke tests on the offscreen platform, with a stand-in model."""

import threading
from dataclasses import replace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QMessageBox

from photosearch.config import load_settings
from photosearch.errors import ModelLoadError, NoIndexError, RerankError
from photosearch.gui.i18n import install_language, tr
from photosearch.gui.index_dialog import RateMeter, format_duration
from photosearch.gui.main_window import AppContext, MainWindow
from photosearch.gui.results_model import RESULT_ROLE
from photosearch.gui.settings_dialog import MODELS, SettingsDialog
from photosearch.gui.theme import apply_theme
from photosearch.gui.thumb_delegate import score_text
from photosearch.gui.workers import ModelService, error_message

from conftest import FakeEncoder


def service(**overrides) -> ModelService:
    options = {
        "factory": lambda _id: FakeEncoder(),
        "is_cached": lambda _id: True,
        "device": lambda: "cpu",
    }
    options.update(overrides)
    return ModelService("fake-model", **options)


@pytest.fixture
def open_window(library, qtbot, monkeypatch):
    """Factory for a window whose dialogs are recorded instead of shown."""
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(MainWindow, "show_message", lambda self, *args: messages.append(args))

    def build(model: ModelService | None = None) -> MainWindow:
        library.paths.ensure()
        window = MainWindow(AppContext(library.paths, library.settings, model or service()))
        window.messages = messages
        qtbot.addWidget(window)
        window.show()
        window.start()
        return window

    return build


@pytest.fixture
def photos(library):
    library.add("červená.jpg", "red")
    library.add("léto/modrá.jpg", "blue")
    library.add("zelená.jpg", "green")
    return library


def index_through_gui(window, qtbot) -> None:
    window.start_indexing()
    qtbot.waitUntil(lambda: window.indexed_count == 3 and window._index_worker is None)


def search_through_gui(window, qtbot, text: str) -> None:
    window.query.setText(text)
    qtbot.keyClick(window.query, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: window.results.rowCount() > 0)


def test_search_by_photo_ranks_similar_first(open_window, photos, qtbot):
    window = open_window()
    window.set_folder(photos.root)
    index_through_gui(window, qtbot)
    window.search_by_photo(photos.root / "léto/modrá.jpg")
    qtbot.waitUntil(lambda: window.results.rowCount() > 0)
    assert window.results.index(0).data(RESULT_ROLE).rel_path == "léto/modrá.jpg"


def test_update_is_offered(open_window, qtbot):
    from photosearch.updater import Update

    window = open_window()
    window.context.update_check = lambda: Update("9.0.0", "https://x.invalid", 1, "0")
    window.check_for_updates()
    qtbot.waitUntil(lambda: any(box.isVisible() for box in window.findChildren(QMessageBox)))


def test_duplicates_dialog_removes_only_ticked_copy(open_window, photos, qtbot, monkeypatch):
    import shutil

    from photosearch.gui.duplicates_dialog import DuplicatesDialog

    shutil.copy2(photos.root / "zelená.jpg", photos.root / "zelená kopie.jpg")
    window = open_window()
    window.set_folder(photos.root)
    window.start_indexing()
    qtbot.waitUntil(lambda: window.indexed_count == 4 and window._index_worker is None)
    trashed = []
    dialog = DuplicatesDialog(
        window.folder, window.context.paths.data_dir, window,
        trash=lambda path: trashed.append(path.name) or True,
    )
    dialog.by_date.setChecked(False)  # the test images carry no EXIF date
    monkeypatch.setattr(dialog, "confirm", lambda count, whole: count == 1 and whole == 0)
    assert dialog.ticked() == ["zelená kopie.jpg"]
    dialog.delete_ticked()
    assert trashed == ["zelená kopie.jpg"]
    assert "zelená kopie.jpg" not in dialog.records


def test_better_model_is_applied(open_window, qtbot, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    window = open_window()
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args: (args[3][2], True))
    window.choose_model()
    assert window.context.settings.model_id == "google/siglip2-giant-opt-patch16-384"


def test_window_opens(open_window, qtbot):
    window = open_window()
    assert window.isVisible()
    qtbot.waitUntil(lambda: window.device_label.text() == "Device: CPU")
    assert window.indexed_count == 0


def test_index_then_search_populates_the_model(open_window, photos, qtbot):
    window = open_window()
    window.set_folder(photos.root)
    index_through_gui(window, qtbot)
    search_through_gui(window, qtbot, "blue")

    assert window.results.rowCount() == 3
    first = window.results.index(0)
    assert first.data(RESULT_ROLE).rel_path == "léto/modrá.jpg"
    qtbot.waitUntil(lambda: first.data(Qt.ItemDataRole.DecorationRole) is not None)
    assert not first.data(Qt.ItemDataRole.DecorationRole).isNull()

    window.grid.setCurrentIndex(first)
    assert window.preview.path_label.text().endswith("modrá.jpg")
    qtbot.waitUntil(lambda: not window.preview.view._item.pixmap().isNull())


def test_subfolder_filter_and_top_k(open_window, photos, qtbot):
    photos.index()
    window = open_window()
    window.set_folder(photos.root)
    qtbot.waitUntil(lambda: window.subfolder.count() == 2)
    window.subfolder.setCurrentIndex(1)
    search_through_gui(window, qtbot, "red")
    assert window.results.rowCount() == 1
    window.subfolder.setCurrentIndex(0)
    window.top_k.setValue(2)
    window.run_search()
    qtbot.waitUntil(lambda: window.results.rowCount() == 2)


def test_last_folder_is_remembered(open_window, photos, qtbot):
    photos.index()
    first = open_window()
    first.set_folder(photos.root)
    first.close()
    second = open_window()
    assert second.folder == photos.root.resolve()
    qtbot.waitUntil(lambda: second.indexed_count == 3)


def test_search_without_index_shows_a_friendly_message(open_window, library, qtbot):
    window = open_window()
    window.set_folder(library.root)
    window.query.setText("red")
    window.run_search()
    qtbot.waitUntil(lambda: bool(window.messages))
    assert "not been indexed" in window.messages[0][1]


def test_model_failure_shows_a_friendly_message(open_window, qtbot):
    def broken(_model_id):
        raise ModelLoadError("Could not load model 'x'.")

    window = open_window(service(factory=broken))
    qtbot.waitUntil(lambda: bool(window.messages))
    assert window.messages[0][1] == "Could not load model 'x'."


def test_first_run_downloads_the_model(open_window, qtbot):
    steps = []

    def download(_model_id, on_progress, _cancelled):
        on_progress(5_000_000_000, 5_000_000_000)  # larger than a 32-bit integer
        steps.append("done")

    window = open_window(service(is_cached=lambda _id: False, download=download))
    qtbot.waitUntil(lambda: steps == ["done"] and window.context.model.loaded)
    assert window._downloading is None


def test_closing_while_indexing_saves_progress(open_window, photos, qtbot):
    encoding, release = threading.Event(), threading.Event()

    class SlowEncoder(FakeEncoder):
        def encode_images(self, images):
            encoding.set()
            release.wait(10)
            return super().encode_images(images)

    window = open_window(service(factory=lambda _id: SlowEncoder()))
    window.set_folder(photos.root)
    window.start_indexing()
    qtbot.waitUntil(encoding.is_set)
    window.close()
    assert window.isVisible()  # stays until the worker has saved
    release.set()
    qtbot.waitUntil(lambda: not window.isVisible())
    assert window._index_worker is None
    assert len(photos.rows()) == 2  # the batch that was running
    assert photos.index().failed == 0


def test_rate_and_duration():
    now = [0.0]
    meter = RateMeter(clock=lambda: now[0])
    assert meter.update(10, 110) is None
    now[0] = 2.0
    meter.pause()
    now[0] = 100.0
    meter.resume()
    assert meter.update(30, 110) == (10.0, 8.0)
    assert format_duration(3725) == "1:02:05"


def shown_names(window) -> list[str]:
    rows = range(window.results.rowCount())
    return [window.results.index(row).data(RESULT_ROLE).rel_path for row in rows]


def rerank_window(open_window, photos, qtbot, reranker):
    photos.index()
    window = open_window()
    window.context.reranker = reranker
    window.context.settings = replace(window.context.settings, anthropic_api_key="test-key")
    window.set_folder(photos.root)
    window.rerank.setChecked(True)
    return window


def test_rerank_reorders_the_results(open_window, photos, qtbot):
    seen = {}

    def reranker(results, query, settings, thumbnails):
        seen["count"] = len(results)
        scored = [replace(r, rerank_score=i) for i, r in enumerate(results)]
        return scored[::-1]

    window = rerank_window(open_window, photos, qtbot, reranker)
    window.top_k.setValue(1)
    window.query.setText("red")
    window.run_search()
    qtbot.waitUntil(lambda: "reranked" in window.task_label.text())
    assert seen["count"] == 3  # all candidates, although K is 1
    assert window.results.rowCount() == 1
    first = window.results.index(0).data(RESULT_ROLE)
    assert first.rerank_score == 2
    assert score_text(first).startswith("AI 2/10")


def test_rerank_failure_keeps_the_local_order(open_window, photos, qtbot):
    def reranker(*_args):
        raise RerankError("no connection to the API")

    window = rerank_window(open_window, photos, qtbot, reranker)
    search_through_gui(window, qtbot, "red")
    qtbot.waitUntil(lambda: "AI rerank failed (no connection" in window.task_label.text())
    assert shown_names(window)[0] == "červená.jpg"
    assert "no connection" in window.messages[0][1]


def test_rerank_without_a_key_explains_and_still_searches(open_window, photos, qtbot, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    photos.index()
    window = open_window()
    window.context.reranker = lambda *_args: pytest.fail("no key, so no call")
    window.set_folder(photos.root)
    window.rerank.setChecked(True)
    search_through_gui(window, qtbot, "red")
    assert "ANTHROPIC_API_KEY" in window.messages[0][1]
    assert window.results.rowCount() == 3


def test_settings_dialog_reports_only_changes(open_window, qtbot):
    window = open_window()
    dialog = SettingsDialog(window.context.settings, window)
    assert dialog.model.currentText() == window.context.settings.model_id
    assert dialog.changes() == {}
    dialog.batch_size.setValue(5)
    dialog.language.setCurrentIndex(dialog.language.findData("cs"))
    assert dialog.changes() == {"batch_size": 5, "language": "cs"}


def test_changing_settings_saves_them_and_switches_the_model(open_window, photos, qtbot, monkeypatch):
    class OtherEncoder(FakeEncoder):
        model_id = MODELS[-1]

    photos.index()
    loaded = []

    def factory(model_id):
        loaded.append(model_id)
        return OtherEncoder() if model_id == MODELS[-1] else FakeEncoder()

    offered = []
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *args: offered.append(args[2]) or QMessageBox.StandardButton.No,
    )
    window = open_window(service(factory=factory))
    window.set_folder(photos.root)
    qtbot.waitUntil(lambda: window.context.model.loaded)
    window.apply_settings({"model_id": MODELS[-1], "batch_size": 3})

    qtbot.waitUntil(lambda: loaded[-1] == MODELS[-1] and window.context.model.loaded)
    assert window.context.settings.batch_size == 3
    assert load_settings([window.context.paths.config_file]).model_id == MODELS[-1]
    window.query.setText("red")
    window.run_search()  # the index still belongs to the old model
    qtbot.waitUntil(lambda: bool(offered))
    assert "different model" in offered[0]


def test_keyboard_shortcuts(open_window, photos, qtbot):
    photos.index()
    window = open_window()
    window.set_folder(photos.root)
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    window.grid.setFocus()

    qtbot.keyClick(window.grid, Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier)
    assert window.query.hasFocus()
    search_through_gui(window, qtbot, "red")

    qtbot.keyClick(window.query, Qt.Key.Key_Down)
    assert window.grid.hasFocus() and window.grid.currentIndex().row() == 0
    qtbot.keyClick(window.grid, Qt.Key.Key_Right)
    assert window.grid.currentIndex().row() == 1

    window.splitter.setSizes([240, 700, 0])
    qtbot.keyClick(window.grid, Qt.Key.Key_Return)
    assert window.splitter.sizes()[2] > 0
    assert window.preview.view.hasFocus()

    qtbot.keyClick(window.preview.view, Qt.Key.Key_Escape)
    assert window.query.text() == "" and window.query.hasFocus()


def test_czech_interface(open_window, qtbot):
    application = QApplication.instance()
    translators = install_language(application, "cs")
    try:
        window = open_window()
        assert window.search_button.text() == "Hledat"
        assert window.query.placeholderText().startswith("Popište")
        assert "zaindexovaná" in error_message(NoIndexError("detail"))
        assert tr("unknown text") == "unknown text"
    finally:
        for translator in translators:
            application.removeTranslator(translator)
    assert tr("Search") == "Search"
    assert error_message(NoIndexError("detail")) == "detail"


def test_theme_follows_the_system_setting(qapp):
    original = qapp.palette()
    try:
        apply_theme(qapp)
        hints = qapp.styleHints()
        changed = hints.colorSchemeChanged
        changed.emit(Qt.ColorScheme.Dark)
        assert qapp.palette().color(QPalette.ColorRole.Window).lightness() < 128
        changed.emit(Qt.ColorScheme.Light)
        assert qapp.palette().color(QPalette.ColorRole.Window).lightness() > 128
    finally:
        qapp.setPalette(original)


def test_unusable_graphics_card_is_shown_as_cpu(open_window, qtbot):
    class FellBack(FakeEncoder):
        device = "cpu"

    loaded = threading.Event()

    def factory(_id):
        loaded.wait(5)  # after the window has been told there is a GPU
        return FellBack()

    window = open_window(service(factory=factory, device=lambda: "cuda"))
    qtbot.waitUntil(lambda: window.device_label.text() == "Device: CUDA")
    loaded.set()
    qtbot.waitUntil(lambda: window.device_label.text() == "Device: CPU")
    assert [title for title, _ in window.messages] == ["The graphics card cannot be used"]
