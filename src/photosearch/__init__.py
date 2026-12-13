"""PhotoSearch: local semantic photo search."""

import importlib
import logging
from types import ModuleType

from photosearch.errors import ModelLoadError

__version__ = "0.2.0"


def import_embedder() -> ModuleType:
    """Import the module that needs PyTorch, with a readable error if it fails.

    A missing or broken native library raises all sorts of errors on import.
    """
    try:
        return importlib.import_module("photosearch.embedder")
    except (ImportError, OSError, RuntimeError) as error:
        logging.getLogger(__name__).debug("Import failed", exc_info=True)
        message = f"PyTorch or its libraries could not be loaded: {error}"
        raise ModelLoadError(message) from error
