"""Settings dialog: model, batch size, API key and interface language."""

from typing import Any

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from photosearch.config import Settings
from photosearch.gui.i18n import LANGUAGES, tr

# Multilingual SigLIP 2 models with a fixed input size.
MODELS = (
    "google/siglip2-giant-opt-patch16-384",
    "google/siglip2-so400m-patch16-384",
    "google/siglip2-so400m-patch16-512",
    "google/siglip2-so400m-patch14-384",
    "google/siglip2-large-patch16-384",
    "google/siglip2-base-patch16-384",
)


# Offered in Settings > Better model: (model id, what the user is choosing).
OFFERED_MODELS = (
    ("google/siglip2-so400m-patch16-384", "Standard (4.6 GB)"),
    ("google/siglip2-so400m-patch16-512", "Finer detail (4.6 GB, slower)"),
    ("google/siglip2-giant-opt-patch16-384", "Largest (7.5 GB, needs an 8 GB graphics card)"),
)


class SettingsDialog(QDialog):
    """Edits a copy of the settings; `changes()` returns what differs."""

    def __init__(self, settings: Settings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self.setWindowTitle(tr("Settings"))
        self.setMinimumWidth(480)
        self.model = QComboBox()
        self.model.addItems(MODELS)
        if settings.model_id not in MODELS:  # set by hand in config.toml
            self.model.addItem(settings.model_id)
        self.model.setCurrentText(settings.model_id)
        self.batch_size = QSpinBox()
        self.batch_size.setRange(1, 256)
        self.batch_size.setValue(settings.batch_size)
        self.api_key = QLineEdit(settings.anthropic_api_key)
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key.setPlaceholderText(tr("Empty = use ANTHROPIC_API_KEY"))
        self.language = QComboBox()
        for code, name in LANGUAGES.items():
            self.language.addItem(name, code)
        self.language.setCurrentIndex(max(0, self.language.findData(settings.language)))
        self._build()

    def _build(self) -> None:
        form = QFormLayout()
        form.addRow(tr("Model"), self.model)
        form.addRow(tr("Batch size"), self.batch_size)
        form.addRow(tr("Anthropic API key"), self.api_key)
        form.addRow(tr("Language"), self.language)
        note = QLabel(tr(
            "All listed models understand Czech. Changing the model means indexing again. "
            "The API key is saved as plain text in config.toml."
        ))
        note.setWordWrap(True)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(note)
        layout.addWidget(buttons)

    def changes(self) -> dict[str, Any]:
        """The edited values that are not what they were."""
        values = {
            "model_id": self.model.currentText(),
            "batch_size": self.batch_size.value(),
            "anthropic_api_key": self.api_key.text().strip(),
            "language": self.language.currentData(),
        }
        return {k: v for k, v in values.items() if v != getattr(self._settings, k)}
