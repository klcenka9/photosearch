"""Indexer: incremental updates, crashes, broken files and image decoding."""

import io
import os
import shutil
import sys

import pytest
from PIL import Image

from photosearch.imaging import HEIC_AVAILABLE, thumbnail_path
from photosearch.indexer import IndexControl
from photosearch.platform_utils import extended_path
from photosearch.store import Store

IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
COLOURS = ["red", "green", "blue", "yellow", "cyan", "magenta", "white", "gray", "navy", "olive"]


@pytest.fixture
def filled(library):
    """Ten distinct photos, three of them in a sub-folder."""
    for number, colour in enumerate(COLOURS):
        folder = "léto/" if number < 3 else ""
        library.add(f"{folder}{colour}.jpg", colour, size=(96 + number, 80))
    return library


def thumbnails(library) -> list:
    return [thumbnail_path(library.paths.thumbnail_dir, row.sha1) for row in library.rows().values()]


def test_first_run_then_nothing_to_do(filled, encoder_factory):
    stats = filled.index()
    assert (stats.found, stats.embedded, stats.failed) == (10, 10, 0)
    assert all(path.is_file() for path in thumbnails(filled))
    assert "léto/red.jpg" in filled.rows()  # relative, POSIX-style
    encoder = encoder_factory()
    assert filled.index(encoder).unchanged == 10
    assert encoder.encoded == 0


def test_add_modify_delete_move(filled, encoder_factory):
    filled.index()
    (filled.root / "cyan.jpg").rename(filled.root / "léto" / "přesunuto.jpg")
    (filled.root / "navy.jpg").unlink()
    filled.add("olive.jpg", "orange", size=(130, 80))
    filled.add("nová.png", "pink")
    encoder = encoder_factory()
    stats = filled.index(encoder)
    assert (stats.embedded, stats.reused, stats.deleted) == (2, 1, 1)
    assert encoder.encoded == 2
    rows = filled.rows()
    assert "léto/přesunuto.jpg" in rows and "cyan.jpg" not in rows and "navy.jpg" not in rows


def test_moving_one_of_two_identical_files(library):
    shutil.copy(library.add("a.jpg"), library.root / "b.jpg")
    library.index()
    for name in ("a.jpg", "b.jpg"):
        (library.root / name).rename(library.root / f"moved-{name}")
        stats = library.index()
        assert (stats.reused, stats.deleted, len(library.rows())) == (1, 0, 2)


def test_touched_file_is_not_embedded_again(filled, encoder_factory):
    filled.index()
    path = filled.root / "gray.jpg"
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 5_000_000_000))
    encoder = encoder_factory()
    assert filled.index(encoder).reused == 1
    assert encoder.encoded == 0


def test_moving_the_whole_library_keeps_the_index(filled, encoder_factory, tmp_path):
    filled.index()
    filled.root = filled.root.rename(tmp_path / "přesunutá knihovna")
    encoder = encoder_factory()
    assert filled.index(encoder).unchanged == 10
    assert encoder.encoded == 0


def test_new_data_folder_restores_thumbnails(filled, encoder_factory):
    """Switching OS or clearing the cache must not need re-embedding."""
    filled.index()
    shutil.rmtree(filled.paths.data_dir)
    encoder = encoder_factory()
    stats = filled.index(encoder)
    assert (stats.unchanged, encoder.encoded) == (10, 0)
    assert all(path.is_file() for path in thumbnails(filled))


def test_thumbnail_write_failure_keeps_the_photo(filled, monkeypatch):
    def refuse(*_):
        raise PermissionError("file is in use")

    monkeypatch.setattr("photosearch.indexer.write_thumbnail", refuse)
    stats = filled.index()
    assert (stats.embedded, stats.failed, len(filled.rows())) == (10, 0, 10)


def test_broken_files_are_logged_and_skipped(library):
    good = library.add("good.jpg")
    (library.root / "useknutý.jpg").write_bytes(good.read_bytes()[:200])
    (library.root / "text.jpg").write_text("not an image", encoding="utf-8")
    stats = library.index()
    assert (stats.embedded, stats.failed) == (1, 2)
    log_text = library.paths.error_log.read_text(encoding="utf-8")
    assert "useknutý.jpg" in log_text and "text.jpg" in log_text


def test_file_that_becomes_unreadable_loses_its_old_row(library):
    path = library.add("a.jpg")
    library.add("b.jpg", "blue")
    library.index()
    path.write_text("now garbage", encoding="utf-8")
    assert library.index().failed == 1
    assert list(library.rows()) == ["b.jpg"]


def test_cancel_keeps_progress_and_resumes(filled, encoder_factory):
    control = IndexControl()
    stats = filled.index(
        control=control, on_progress=lambda p: control.cancel() if p.done == 5 else None
    )
    saved = len(filled.rows())
    assert stats.cancelled and 0 < saved < 10
    encoder = encoder_factory()
    filled.index(encoder)
    assert (len(filled.rows()), encoder.encoded) == (10, 10 - saved)


def test_cancel_deletes_nothing(filled):
    filled.index()
    (filled.root / "gray.jpg").unlink()
    control = IndexControl()
    control.cancel()  # cancelled while still scanning
    assert filled.index(control=control).cancelled
    assert len(filled.rows()) == 10


def test_crash_before_commit_is_recovered(filled, monkeypatch, encoder_factory):
    real = Store.commit_changes
    calls = []

    def crash_on_second(self, *args):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        real(self, *args)

    monkeypatch.setattr(Store, "commit_changes", crash_on_second)
    with pytest.raises(KeyboardInterrupt):
        filled.index()
    monkeypatch.setattr(Store, "commit_changes", real)
    saved = len(filled.rows())
    assert saved == 4  # exactly the first checkpoint
    encoder = encoder_factory()
    filled.index(encoder)
    assert (len(filled.rows()), encoder.encoded) == (10, 6)
    assert sorted(row.emb_row for row in filled.rows().values()) == list(range(10))


def test_empty_folder_deletes_nothing(filled):
    filled.index()
    for path in list(filled.root.rglob("*.jpg")):
        path.unlink()
    assert filled.index().deleted == 0
    assert len(filled.rows()) == 10


def test_unreadable_subfolder_deletes_nothing(filled, monkeypatch):
    filled.index()
    real = os.scandir

    def deny(path):
        if os.path.basename(path) == "léto":
            raise PermissionError(13, "denied", str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", deny)
    assert filled.index().deleted == 0
    assert len(filled.rows()) == 10


def test_long_and_non_ascii_paths(library):
    deep = "/".join(["velmi dlouhá složka číslo jedna"] * 9) + "/žluťoučký kůň.jpg"
    target = extended_path(library.root / deep)
    target.parent.mkdir(parents=True)
    Image.new("RGB", (64, 64), "red").save(target)
    assert len(str(target)) > 260
    assert library.index().embedded == 1
    assert list(library.rows()) == [deep]


def test_exif_date_and_rotation(library):
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 degrees to display
    exif.get_ifd(0x8769)[36867] = "2023:07:14 10:30:00"
    library.add("otočené.jpg", size=(900, 600), exif=exif)
    library.index()
    row = library.rows()["otočené.jpg"]
    assert (row.width, row.height, row.exif_date) == (600, 900, "2023-07-14T10:30:00")
    with Image.open(thumbnails(library)[0]) as thumbnail:
        assert thumbnail.height > thumbnail.width


def test_transparency_becomes_white(library):
    library.add("průhledná.png", (0, 0, 0, 0))
    library.index()
    with Image.open(thumbnails(library)[0]) as thumbnail:
        assert min(thumbnail.getpixel((5, 5))) > 250


@pytest.mark.skipif(not HEIC_AVAILABLE, reason="pillow-heif is not installed")
def test_heic(library):
    try:
        Image.new("RGB", (64, 64)).save(io.BytesIO(), "HEIF")
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        pytest.skip(f"no HEIC encoder in this build: {error}")
    library.add("telefon.HEIC", "green", format="HEIF")
    assert library.index().embedded == 1


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_symlinks_and_index_folder_are_not_scanned(library):
    path = library.add("a.jpg")
    (library.root / "link.jpg").symlink_to(path)
    library.index()
    library.add(".photosearch/inside.jpg")
    assert library.index().found == 1
