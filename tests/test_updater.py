"""The updater only accepts a newer, verifiable release."""

import hashlib

import pytest

from photosearch import updater


def release(tag="v0.3.0", content=b"setup", **asset):
    entry = {
        "name": updater.ASSET_NAME,
        "browser_download_url": "https://example.invalid/setup.exe",
        "size": len(content),
        "digest": "sha256:" + hashlib.sha256(content).hexdigest(),
    }
    return {"tag_name": tag, "assets": [entry | asset]}


def test_newer_version_is_offered():
    assert updater.parse_release(release(), "0.2.0").version == "0.3.0"


@pytest.mark.parametrize("tag", ["v0.2.0", "v0.1.9", "windows-4"])
def test_other_releases_are_ignored(tag):
    assert updater.parse_release(release(tag), "0.2.0") is None


def test_unverifiable_asset_is_ignored():
    assert updater.parse_release(release(digest=None), "0.2.0") is None


def test_download_is_verified(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"setup")
    good = updater.Update("1", source.as_uri(), 5, hashlib.sha256(b"setup").hexdigest())
    target = tmp_path / "out"
    target.mkdir()
    assert updater.download(good, target).read_bytes() == b"setup"
    with pytest.raises(OSError):
        updater.download(updater.Update("1", source.as_uri(), 5, "0" * 64), target)
    assert not (target / updater.ASSET_NAME).exists()
