"""Dark and light theme following the operating system."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

_ROLES = (
    "Window", "WindowText", "Base", "AlternateBase", "Text", "Button", "ButtonText",
    "BrightText", "ToolTipBase", "ToolTipText", "PlaceholderText", "Highlight",
    "HighlightedText", "Link",
)
_DARK = (
    "#232629", "#eff0f1", "#1b1e20", "#2a2e32", "#eff0f1", "#31363b", "#eff0f1",
    "#ffffff", "#31363b", "#eff0f1", "#8a9096", "#2f6fb0", "#ffffff", "#5aa7ea",
)
_LIGHT = (
    "#eff0f1", "#1f2224", "#ffffff", "#f5f6f7", "#1f2224", "#e6e8ea", "#1f2224",
    "#ffffff", "#ffffff", "#1f2224", "#6b7075", "#2f6fb0", "#ffffff", "#1a62a8",
)
_DISABLED = {"dark": "#6e747a", "light": "#9a9fa4"}


def palette(dark: bool) -> QPalette:
    """The application palette for one of the two schemes."""
    result = QPalette()
    for role, colour in zip(_ROLES, _DARK if dark else _LIGHT):
        result.setColor(getattr(QPalette.ColorRole, role), QColor(colour))
    disabled = QColor(_DISABLED["dark" if dark else "light"])
    for role in ("WindowText", "Text", "ButtonText"):
        result.setColor(QPalette.ColorGroup.Disabled, getattr(QPalette.ColorRole, role), disabled)
    return result


def _is_dark(scheme: Qt.ColorScheme, current: QPalette) -> bool:
    if scheme == Qt.ColorScheme.Unknown:
        # Some desktops give Qt their colours but not the scheme's name.
        return current.color(QPalette.ColorRole.Window).lightness() < 128
    return scheme == Qt.ColorScheme.Dark


def apply_theme(application: QApplication) -> None:
    """Style the application and keep it in step with the system setting."""
    hints = application.styleHints()
    dark = _is_dark(hints.colorScheme(), application.palette())
    application.setStyle("Fusion")
    application.setPalette(palette(dark))

    def follow(scheme: Qt.ColorScheme) -> None:
        if scheme != Qt.ColorScheme.Unknown:
            application.setPalette(palette(scheme == Qt.ColorScheme.Dark))

    hints.colorSchemeChanged.connect(follow)
