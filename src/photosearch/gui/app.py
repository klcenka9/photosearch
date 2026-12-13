"""GUI entry point."""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler

from photosearch.config import AppPaths, app_paths, bundled_root, load_settings

log = logging.getLogger(__name__)


def _setup_logging(paths: AppPaths) -> None:
    handler = RotatingFileHandler(
        paths.log_dir / "photosearch.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _prepare_environment() -> None:
    """Settings that must be in place before the model libraries are imported."""
    # Windowed builds and pythonw have no console; progress bars would crash.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    # The Xet downloader ignores cancellation, so the window uses plain HTTP.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def main() -> int:
    """Start the application and return its exit code."""
    _prepare_environment()
    paths = app_paths()
    paths.ensure()
    _setup_logging(paths)
    if sys.platform == "win32":
        # Importing Qt before PyTorch can break PyTorch's DLL loading on Windows.
        try:
            import torch  # noqa: F401
        except (ImportError, OSError):
            log.exception("PyTorch could not be imported")

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from photosearch import updater
    from photosearch.gui.i18n import install_language, tr
    from photosearch.gui.main_window import AppContext, MainWindow
    from photosearch.gui.theme import apply_theme
    from photosearch.gui.workers import ModelService

    application = QApplication.instance() or QApplication(sys.argv[:1])
    application.setApplicationName("PhotoSearch")
    application.setDesktopFileName("photosearch")
    application.setWindowIcon(QIcon(str(bundled_root() / "assets" / "icon.png")))
    settings = load_settings()
    apply_theme(application)
    install_language(application, settings.language)
    context = AppContext(paths, settings, ModelService(settings.model_id))
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        context.update_check = updater.check  # only an installed copy can be replaced
    window = MainWindow(context)

    def report(kind, value, traceback) -> None:
        log.error("Unhandled error", exc_info=(kind, value, traceback))
        window.show_message("PhotoSearch", tr("Something went wrong. Details are in the log."))

    sys.excepthook = report
    window.show()
    window.start()
    return application.exec()
