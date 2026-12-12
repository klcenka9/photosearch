"""Shared helpers: a fake model, a photo factory and an index consistency check."""

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from photosearch.config import AppPaths, Settings
from photosearch.indexer import IndexStats, index_folder
from photosearch.store import Store

os.environ["QT_QPA_PLATFORM"] = "offscreen"  # GUI tests never open a real window


class FakeEncoder:
    """Embeds an image as its mean colour; counts how many images it saw."""

    model_id = "fake-model"
    dim = 8

    def __init__(self) -> None:
        self.encoded = 0

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        self.encoded += len(images)
        colours = [np.asarray(image.resize((1, 1)))[0, 0] / 255.0 for image in images]
        vectors = np.stack([np.r_[colour, np.full(5, 0.01)] for colour in colours])
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float16)

    def encode_text(self, text: str) -> np.ndarray:
        axis = {"red": 0, "green": 1, "blue": 2}[text]
        return np.eye(self.dim, dtype=np.float32)[axis]


class Library:
    """A temporary photo folder with its own data folder."""

    def __init__(self, base: Path) -> None:
        self.root = base / "Fotky z dovolené"
        self.root.mkdir()
        self.paths = AppPaths(base / "data")
        self.settings = Settings(batch_size=2, checkpoint_batches=2, thumbnail_size=64)

    def add(self, rel_path: str, colour: str | tuple = "red", size: tuple = (96, 80), **save) -> Path:
        """Create an image file."""
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = "RGBA" if isinstance(colour, tuple) and len(colour) == 4 else "RGB"
        Image.new(mode, size, colour).save(path, **save)
        return path

    def store(self) -> Store:
        return Store.open(self.root, self.paths.data_dir, create=True)

    def index(self, encoder: FakeEncoder | None = None, **options) -> IndexStats:
        """Run the indexer, then check that the index is consistent."""
        with self.store() as store:
            stats = index_folder(
                store, encoder or FakeEncoder(), self.settings, self.paths, **options
            )
            assert_consistent(store)
        return stats

    def rows(self) -> dict:
        with self.store() as store:
            return store.records()


def assert_consistent(store: Store) -> None:
    """Every committed row must point at a real, normalized vector."""
    assert store._db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    ids, emb_rows = store.filtered_rows()
    assert len(ids) == store.count()
    for _, vectors in store.read_vectors(emb_rows):
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-2)


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Library:
    monkeypatch.setattr("photosearch.store.SHARD_ROWS", 4)  # exercise several shards
    return Library(tmp_path)


@pytest.fixture
def encoder_factory() -> Callable[[], FakeEncoder]:
    return FakeEncoder
