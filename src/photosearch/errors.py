"""Exceptions whose message is meant to be shown to the user."""


class PhotoSearchError(Exception):
    """Base class for expected, explainable failures."""


class FolderError(PhotoSearchError):
    """The photo folder is missing or unreadable."""


class NoIndexError(PhotoSearchError):
    """There is no index to search yet."""


class ModelMismatchError(PhotoSearchError):
    """The index was built with a different model."""


class ModelLoadError(PhotoSearchError):
    """The model could not be downloaded or loaded."""


class MissingApiKeyError(PhotoSearchError):
    """Reranking was requested without an Anthropic API key."""


class RerankError(PhotoSearchError):
    """Reranking failed; the message is a short reason."""
