"""Settings and per-user folder locations."""

import json
import logging
import os
import sys
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from platformdirs import user_data_path

APP_NAME = "photosearch"
CONFIG_FILENAME = "config.toml"

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    """User-tunable settings. See config.toml for what each key means."""

    model_id: str = "google/siglip2-so400m-patch16-384"
    batch_size: int = 8
    checkpoint_batches: int = 10
    top_k: int = 50
    rerank_candidates: int = 30
    anthropic_api_key: str = ""
    rerank_model: str = "claude-opus-5-5"
    language: str = "en"
    thumbnail_size: int = 256


@dataclass(frozen=True)
class AppPaths:
    """Folders and files PhotoSearch writes to."""

    data_dir: Path

    @property
    def config_file(self) -> Path:
        return self.data_dir / CONFIG_FILENAME

    @property
    def state_file(self) -> Path:
        return self.data_dir / "state.json"

    @property
    def thumbnail_dir(self) -> Path:
        return self.data_dir / "cache" / "thumbnails"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def error_log(self) -> Path:
        return self.log_dir / "errors.log"

    def ensure(self) -> None:
        """Create all folders if they do not exist yet."""
        for folder in (self.data_dir, self.thumbnail_dir, self.log_dir):
            folder.mkdir(parents=True, exist_ok=True)


def app_paths() -> AppPaths:
    """Return the per-user paths for this operating system."""
    # appauthor=False avoids an extra "<author>" folder level on Windows.
    return AppPaths(user_data_path(APP_NAME, appauthor=False))


def bundled_root() -> Path:
    """Return the folder of shipped files: the source tree or the frozen build."""
    frozen_root = getattr(sys, "_MEIPASS", None)
    return Path(frozen_root) if frozen_root else Path(__file__).resolve().parents[2]


def bundled_config_file() -> Path:
    """Return the config.toml shipped with the application."""
    return bundled_root() / CONFIG_FILENAME


def _read_toml(path: Path) -> Mapping[str, Any]:
    """Read a TOML file; a missing or broken file yields no values."""
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        log.warning("Ignoring unreadable config file %s: %s", path, error)
        return {}


def _is_valid(value: Any, expected: type) -> bool:
    """Check type exactly (bool is not an int) and require positive numbers."""
    if type(value) is not expected:
        return False
    return expected is not int or value > 0


def load_settings(files: Iterable[Path] | None = None) -> Settings:
    """Load settings; later files override earlier ones.

    Unknown keys and invalid values are logged and ignored.
    """
    if files is None:
        files = (bundled_config_file(), app_paths().config_file)
    types = {field.name: type(field.default) for field in fields(Settings)}
    values: dict[str, Any] = {}
    for path in files:
        for key, value in _read_toml(path).items():
            if key in types and _is_valid(value, types[key]):
                values[key] = value
            else:
                log.warning("Ignoring invalid setting %r in %s", key, path)
    return Settings(**values)


def _toml_value(value: Any) -> str:
    """Format the flat value types a config file holds."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    # JSON string escapes are valid in TOML basic strings; DEL must be escaped too.
    return json.dumps(str(value), ensure_ascii=False).replace("\x7f", "\\u007f")


def save_user_settings(path: Path, changes: Mapping[str, Any]) -> None:
    """Merge `changes` into the user's config.toml (comments are not kept).

    The file may hold the API key, so only the owner can read it on Linux.
    """
    known = {field.name for field in fields(Settings)}
    values = {key: value for key, value in _read_toml(path).items() if key in known}
    values.update(changes)
    text = "".join(f"{key} = {_toml_value(value)}\n" for key, value in values.items())
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(text)
    os.replace(temporary, path)


def save_last_root(paths: AppPaths, root: Path) -> None:
    """Remember the most recently indexed photo folder."""
    paths.state_file.write_text(json.dumps({"last_root": str(root)}), encoding="utf-8")


def load_last_root(paths: AppPaths) -> Path | None:
    """Return the most recently indexed photo folder, if known."""
    try:
        return Path(json.loads(paths.state_file.read_text(encoding="utf-8"))["last_root"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
