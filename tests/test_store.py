"""Store: rows, vector shards, model checks, index location and settings."""

import os
import subprocess
import sys

import numpy as np
import pytest

from photosearch.config import (
    Settings,
    load_last_root,
    load_settings,
    save_last_root,
    save_user_settings,
)
from photosearch.errors import FolderError, ModelMismatchError, NoIndexError
from photosearch.store import ImageRecord, Store, index_dir_for

IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


def record(rel_path: str, emb_row: int = 0, date: str | None = None) -> ImageRecord:
    return ImageRecord(rel_path, 123_456_789_012, 10, "abc", 4, 3, date, emb_row)


def test_records_round_trip_move_and_delete(library):
    with library.store() as store:
        store.commit_changes([record("léto/žába.jpg"), record("b.jpg", 1)])
        row_id = store._db.execute("SELECT id FROM images WHERE rel_path='b.jpg'").fetchone()[0]
        store.commit_changes(moves=[("b.jpg", record("c.jpg", 1))], deletes=["léto/žába.jpg"])
        assert store.records() == {"c.jpg": record("c.jpg", 1)}
        assert store.rows_by_id([row_id])[0]["rel_path"] == "c.jpg"


def test_vectors_survive_several_shards(library):
    vectors = np.random.default_rng(0).random((11, 8)).astype(np.float16)
    with library.store() as store:
        store.write_vectors(list(range(11)), vectors)
        assert len(list(store.index_dir.glob("embeddings_*.npy"))) == 3
        read = np.empty((11, 8), dtype=np.float32)
        for positions, block in store.read_vectors(np.arange(11)):
            read[positions] = block
    np.testing.assert_array_equal(read, vectors.astype(np.float32))


def test_free_rows_skip_used_ones(library):
    with library.store() as store:
        store.commit_changes([record("a.jpg", 0), record("b.jpg", 2)])
        free = store.free_rows()
        assert [next(free) for _ in range(3)] == [1, 3, 4]


@pytest.mark.parametrize(("model_id", "dim"), [("other", 8), ("fake-model", 16)])
def test_other_model_is_refused(library, model_id, dim):
    with library.store() as store:
        store.check_model("fake-model", 8)  # an empty index accepts anything
        store.set_model("fake-model", 8)
        store.check_model("fake-model", 8)
        with pytest.raises(ModelMismatchError):
            store.check_model(model_id, dim)


def test_clear_removes_rows_and_shards(library):
    library.add("a.jpg")
    library.index()
    with library.store() as store:
        store.clear()
        assert store.count() == 0
        assert not list(store.index_dir.glob("embeddings_*.npy"))
        store.check_model("other", 3)


def test_index_lives_inside_the_photo_folder(library):
    with library.store() as store:
        assert store.index_dir == store.root / ".photosearch"


def test_unwritable_folder_falls_back_to_the_data_folder(library):
    (library.root / ".photosearch").write_text("in the way", encoding="utf-8")
    with library.store() as store:
        assert store.index_dir.parent == library.paths.data_dir / "libraries"


@pytest.mark.skipif(sys.platform == "win32" or IS_ROOT, reason="needs POSIX permissions")
def test_read_only_folder_falls_back(library):
    library.root.chmod(0o555)
    try:
        folder = index_dir_for(library.root, library.paths.data_dir, create=True)
    finally:
        library.root.chmod(0o755)
    assert folder.is_relative_to(library.paths.data_dir)


def test_missing_folder_and_missing_index(library, tmp_path):
    with pytest.raises(FolderError):
        Store.open(tmp_path / "nope", library.paths.data_dir)
    with pytest.raises(NoIndexError):
        Store.open(library.root, library.paths.data_dir)
    assert not (library.root / ".photosearch").exists()  # searching creates nothing


def test_settings_override_and_invalid_values(tmp_path):
    good = tmp_path / "good.toml"
    good.write_text("batch_size = 4\ntop_k = true\nbogus = 1\n", encoding="utf-8")
    broken = tmp_path / "broken.toml"
    broken.write_text("this is [broken", encoding="utf-8")
    settings = load_settings([broken, good, tmp_path / "missing.toml"])
    assert (settings.batch_size, settings.top_k) == (4, Settings().top_k)


def test_last_root_is_remembered(library):
    library.paths.ensure()
    assert load_last_root(library.paths) is None
    save_last_root(library.paths, library.root)
    assert load_last_root(library.paths) == library.root


def test_core_does_not_import_qt():
    modules = "cli config embedder imaging indexer platform_utils rerank search store"
    code = (
        "import importlib, sys\n"
        f"for name in {modules.split()!r}:\n"
        "    importlib.import_module('photosearch.' + name)\n"
        "sys.exit(any(m.startswith('PySide6') for m in sys.modules))\n"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_saved_settings_round_trip(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('top_k = 7\nunknown = 1\n', encoding="utf-8")
    key = 'k"ey\\with\x7fstrange čž characters'
    save_user_settings(path, {"anthropic_api_key": key, "batch_size": 3, "language": "cs"})
    loaded = load_settings([path])
    assert (loaded.anthropic_api_key, loaded.batch_size, loaded.top_k, loaded.language) == (key, 3, 7, "cs")
    assert "unknown" not in path.read_text(encoding="utf-8")
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600
