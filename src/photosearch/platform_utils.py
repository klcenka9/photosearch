"""OS-specific helpers."""

import logging
import os
import subprocess
import sys
from pathlib import Path

from photosearch.errors import PhotoSearchError

log = logging.getLogger(__name__)


def extended_path(path: Path) -> Path:
    """Return a form of `path` that works beyond 260 characters on Windows."""
    if sys.platform != "win32":
        return path
    text = os.path.abspath(path)
    if text.startswith("\\\\?\\"):
        return Path(text)
    if text.startswith("\\\\"):  # network share: \\server\share
        return Path("\\\\?\\UNC\\" + text[2:])
    return Path("\\\\?\\" + text)


def _child_environment() -> dict[str, str]:
    """Undo PyInstaller's library path so system programs start normally."""
    environment = dict(os.environ)
    if getattr(sys, "frozen", False) and sys.platform != "win32":
        original = environment.pop("LD_LIBRARY_PATH_ORIG", None)
        environment.pop("LD_LIBRARY_PATH", None)
        if original is not None:
            environment["LD_LIBRARY_PATH"] = original
    return environment


def _start(command: list[str] | str) -> None:
    try:
        subprocess.Popen(command, env=_child_environment())
    except OSError as error:
        raise PhotoSearchError(f"Could not start the system program: {error}") from error


def open_file(path: Path) -> None:
    """Open a file in the system's default application."""
    if not path.exists():
        raise PhotoSearchError(f"The file no longer exists: {path}")
    if sys.platform == "win32":
        try:
            os.startfile(path)
        except OSError as error:
            raise PhotoSearchError(f"Could not open {path}: {error}") from error
    else:
        _start(["xdg-open", str(path)])


def open_in_file_manager(path: Path) -> None:
    """Show a file in Explorer (selected) or open its folder on Linux."""
    if sys.platform == "win32":
        # A single string: Explorer needs exactly this quoting.
        _start(f'explorer /select,"{os.path.normpath(path)}"')
    else:
        folder = path if path.is_dir() else path.parent
        _start(["xdg-open", str(folder)])
