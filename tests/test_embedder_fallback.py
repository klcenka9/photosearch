"""An unusable graphics card must not stop the application."""

import pytest

from photosearch import embedder


class Model:
    class config:
        class text_config:
            projection_size = 8


@pytest.fixture
def broken_gpu(monkeypatch):
    """Loading works everywhere, computing fails on the GPU."""
    monkeypatch.setattr(embedder, "_from_pretrained", lambda *args, **kwargs: None)
    monkeypatch.setattr(embedder.Embedder, "_load_model", lambda self, _id: Model())

    def encode_text(self, _text):
        raise RuntimeError("CUDA error: no kernel image is available")

    monkeypatch.setattr(embedder.Embedder, "encode_text", encode_text)


def test_unsupported_gpu_falls_back_to_the_processor(broken_gpu, monkeypatch):
    monkeypatch.setattr(embedder, "best_device", lambda: "cuda")
    assert embedder.Embedder("any").device == "cpu"


def test_requested_device_is_not_replaced(broken_gpu):
    with pytest.raises(embedder.ModelLoadError):
        embedder.Embedder("any", device="cuda")
