"""SigLIP 2 image and text encoding."""

import contextlib
import gc
import logging
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from huggingface_hub import snapshot_download, try_to_load_from_cache
from huggingface_hub.utils import tqdm as hub_tqdm
from PIL import Image
from transformers import AutoModel, AutoProcessor

from photosearch.errors import ModelLoadError

log = logging.getLogger(__name__)

# SigLIP models were trained with text padded to exactly this many tokens.
TEXT_TOKENS = 64


class Encoder(Protocol):
    """What the indexer and search need from a model."""

    model_id: str
    dim: int

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        """Return L2-normalized float16 vectors, one row per image."""

    def encode_text(self, text: str) -> np.ndarray:
        """Return one L2-normalized float32 vector."""


def best_device() -> str:
    """CUDA if available, otherwise CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def is_model_cached(model_id: str) -> bool:
    """Tell whether the model weights are already downloaded."""
    if Path(model_id).is_dir():
        return True
    return any(
        isinstance(try_to_load_from_cache(model_id, name), str)
        for name in ("model.safetensors", "model.safetensors.index.json")
    )


class DownloadCancelled(Exception):
    """The user stopped the model download."""


def download_model(
    model_id: str,
    on_progress: Callable[[int, int], None],
    is_cancelled: Callable[[], bool],
    patterns: list[str] | None = None,
) -> None:
    """Download a model into the Hugging Face cache, reporting (done, total) bytes."""

    class Reporter(hub_tqdm):
        def __init__(self, *args, **kwargs):
            # The snapshot's aggregated byte counter is the one worth showing.
            self._report = kwargs.get("name") == "huggingface_hub.snapshot_download"
            self._bytes = kwargs.get("initial", 0)
            super().__init__(*args, **kwargs)

        def update(self, n: float | None = 1):
            if is_cancelled():
                raise DownloadCancelled
            if self._report:
                self._bytes += n or 0
                on_progress(int(self._bytes), int(self.total or 0))
            return super().update(n)

    try:
        snapshot_download(model_id, tqdm_class=Reporter, allow_patterns=patterns)
    except (OSError, ValueError) as error:
        raise ModelLoadError(f"Could not download model '{model_id}': {error}") from error


def _as_tensor(output: object) -> torch.Tensor:
    """get_*_features returns a tensor or an output object, depending on version."""
    return output if isinstance(output, torch.Tensor) else output.pooler_output


def _normalize(features: torch.Tensor) -> np.ndarray:
    features = features.float()
    return torch.nn.functional.normalize(features, dim=-1).cpu().numpy()


def _from_pretrained(loader: type, model_id: str, **options):
    """Load from the local cache; go online only if something is missing there.

    Without this, every start asks huggingface.co whether the files changed.
    """
    try:
        return loader.from_pretrained(model_id, local_files_only=True, **options)
    except (OSError, ValueError):
        return loader.from_pretrained(model_id, **options)


class Embedder:
    """A SigLIP 2 model on the best available device."""

    def __init__(self, model_id: str, device: str | None = None) -> None:
        """Load the model, downloading it on first use.

        Unless `device` is given, a graphics card that cannot run the model (too
        full, or too old or new for this PyTorch) is given up for the processor.
        """
        self.model_id = model_id
        self.device = device or best_device()
        try:
            self._processor = _from_pretrained(AutoProcessor, model_id)
            try:
                self._model = self._load_model(model_id)
                if self.device == "cuda":
                    self.encode_text("test")  # an unsupported card fails only here
            except RuntimeError as error:
                if device or self.device != "cuda":
                    raise
                log.warning("Cannot use the GPU, using the processor instead: %s", error)
                self.device = "cpu"
                # The traceback holds the model on the GPU until it is cleared.
                traceback.clear_frames(error.__traceback__)
                self._model = None
                gc.collect()
                with contextlib.suppress(RuntimeError):
                    torch.cuda.empty_cache()
                self._model = self._load_model(model_id)
        except (OSError, ValueError, RuntimeError) as error:
            raise ModelLoadError(f"Could not load model '{model_id}': {error}") from error
        self.dim = self._model.config.text_config.projection_size

    def _load_model(self, model_id: str) -> torch.nn.Module:
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        model = _from_pretrained(AutoModel, model_id, dtype=dtype)
        return model.to(self.device).eval()

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        """Encode images, splitting the batch if the GPU runs out of memory."""
        try:
            return self._encode_batch(images)
        except torch.cuda.OutOfMemoryError:
            if len(images) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(images) // 2
            log.warning("GPU out of memory; retrying with batches of %d", half)
            parts = (images[:half], images[half:])
            return np.concatenate([self.encode_images(part) for part in parts])

    @torch.inference_mode()
    def _encode_batch(self, images: list[Image.Image]) -> np.ndarray:
        inputs = self._processor(images=images, return_tensors="pt")
        pixels = inputs["pixel_values"].to(self.device, self._model.dtype)
        features = _as_tensor(self._model.get_image_features(pixel_values=pixels))
        return _normalize(features).astype(np.float16)

    @torch.inference_mode()
    def encode_text(self, text: str) -> np.ndarray:
        """Encode a search query (any language the model knows)."""
        inputs = self._processor(
            text=[text.lower()],
            padding="max_length",
            max_length=TEXT_TOKENS,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        return _normalize(_as_tensor(self._model.get_text_features(**inputs)))[0]
