"""Find a newer release on GitHub, download its installer and run it."""

import hashlib
import json
import re
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from photosearch import __version__
from photosearch.errors import PhotoSearchError

LATEST_RELEASE = "https://api.github.com/repos/klcenka9/photosearch/releases/latest"
ASSET_NAME = "PhotoSearch-Setup.exe"
_VERSION_TAG = re.compile(r"v(\d+)\.(\d+)\.(\d+)")


class UpdateError(PhotoSearchError):
    """Checking for or downloading an update failed; expected when offline."""


@dataclass(frozen=True)
class Update:
    """A newer published version and where to get it."""

    version: str
    url: str
    size: int
    sha256: str


def parse_release(release: dict, current: str = __version__) -> Update | None:
    """Return the update a GitHub release offers, or None."""
    tag = _VERSION_TAG.fullmatch(release.get("tag_name", ""))
    if not tag:
        return None
    version = ".".join(tag.groups())
    if tuple(map(int, tag.groups())) <= tuple(map(int, current.split("."))):
        return None
    for asset in release.get("assets", []):
        digest = asset.get("digest") or ""
        url = asset.get("browser_download_url", "")
        if asset.get("name") == ASSET_NAME and digest.startswith("sha256:") and url.startswith("https://"):
            return Update(version, url, asset["size"], digest.removeprefix("sha256:"))
    return None


def check(url: str = LATEST_RELEASE) -> Update | None:
    """Ask GitHub for the newest release."""
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            return parse_release(json.load(response))
    except (OSError, ValueError) as error:
        raise UpdateError(f"cannot check for updates: {error}") from error


def download(update: Update, folder: Path | None = None) -> Path:
    """Download the installer and verify it; raises OSError on a bad file."""
    target = (folder or Path(tempfile.mkdtemp(prefix="photosearch-update-"))) / ASSET_NAME
    digest = hashlib.sha256()
    with urllib.request.urlopen(update.url, timeout=60) as response, target.open("wb") as file:
        while block := response.read(1 << 20):
            digest.update(block)
            file.write(block)
    if target.stat().st_size != update.size or digest.hexdigest() != update.sha256:
        target.unlink()
        raise OSError("the downloaded installer is damaged")
    return target


def install(installer: Path) -> None:
    """Start the installer; the application must quit right after."""
    # The closing application may still hold its files: let the installer end it.
    flags = ["/SILENT", "/NORESTART", "/FORCECLOSEAPPLICATIONS", "/NORESTARTAPPLICATIONS"]
    subprocess.Popen([str(installer), *flags, "/UPDATE"])
