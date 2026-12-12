"""Decode photos (including HEIC and RAW), read EXIF dates, write thumbnails."""

import hashlib
import io
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

log = logging.getLogger(__name__)

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIC_AVAILABLE = True
except ImportError:
    HEIC_AVAILABLE = False

try:
    import rawpy
except ImportError:
    rawpy = None

STANDARD_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
HEIC_EXTENSIONS = frozenset({".heic", ".heif"})
RAW_EXTENSIONS = frozenset(
    {".arw", ".cr2", ".cr3", ".dng", ".nef", ".nrw", ".orf", ".pef", ".raf", ".raw", ".rw2", ".sr2", ".srw"}
)
ALL_EXTENSIONS = STANDARD_EXTENSIONS | HEIC_EXTENSIONS | RAW_EXTENSIONS

_DECODE_SIDE = 768  # comfortably above the model input size
_EXIF_IFD = 0x8769
_DATE_ORIGINAL = 36867
_DATE_TIME = 306
_ORIENTATION = 274


@dataclass
class Photo:
    """A decoded, upright, downscaled RGB image plus facts about the original."""

    image: Image.Image
    width: int
    height: int
    exif_date: str | None


def missing_formats() -> list[str]:
    """Return warnings for optional formats that cannot be decoded here."""
    warnings = []
    if not HEIC_AVAILABLE:
        warnings.append("pillow-heif is unavailable: HEIC photos are skipped.")
    if rawpy is None:
        warnings.append("rawpy is unavailable: RAW photos are skipped.")
    return warnings


def can_decode(path: Path) -> bool:
    """Tell whether this installation can decode the file's format."""
    suffix = path.suffix.lower()
    if suffix in HEIC_EXTENSIONS:
        return HEIC_AVAILABLE
    if suffix in RAW_EXTENSIONS:
        return rawpy is not None
    return suffix in STANDARD_EXTENSIONS


def file_sha1(path: Path) -> str:
    """Return the SHA-1 of the file contents, reading in blocks."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha1").hexdigest()


def load_photo(path: Path, decode_side: int = _DECODE_SIDE) -> Photo:
    """Decode a photo; raises on corrupt or unsupported files."""
    if path.suffix.lower() in RAW_EXTENSIONS:
        return _load_raw(path, decode_side)
    with Image.open(path) as source:
        return _from_pillow(source, decode_side)


def _from_pillow(source: Image.Image, decode_side: int) -> Photo:
    width, height = source.size
    exif = source.getexif()
    if exif.get(_ORIENTATION) in (5, 6, 7, 8):
        width, height = height, width
    date = _exif_date(exif)
    source.draft("RGB", (decode_side, decode_side))  # fast reduced JPEG decode
    image = _to_rgb(ImageOps.exif_transpose(source))
    return Photo(_shrink(image, decode_side), width, height, date)


def _to_rgb(image: Image.Image) -> Image.Image:
    """Convert to RGB, putting transparent areas on white."""
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        return Image.alpha_composite(background, image).convert("RGB")
    return image.convert("RGB")


def _shrink(image: Image.Image, decode_side: int) -> Image.Image:
    """Limit the shorter side to keep memory bounded."""
    scale = decode_side / min(image.size)
    if scale >= 1:
        return image
    size = (round(image.width * scale), round(image.height * scale))
    return image.resize(size, Image.Resampling.LANCZOS, reducing_gap=3.0)


def _load_raw(path: Path, decode_side: int) -> Photo:
    """Use the embedded preview when it is large enough, else develop the RAW."""
    if rawpy is None:
        raise RuntimeError("rawpy is not installed")
    date = _raw_date(path)
    with path.open("rb") as stream, rawpy.imread(stream) as raw:
        sizes = raw.sizes
        width, height = sizes.width, sizes.height
        if sizes.flip in (5, 6):
            width, height = height, width
        preview = _raw_preview(raw, decode_side)
        if preview is None:
            preview = Photo(_shrink(Image.fromarray(raw.postprocess(half_size=True)), decode_side), width, height, None)
    return Photo(preview.image, width, height, date or preview.exif_date)


def _raw_preview(raw: "rawpy.RawPy", decode_side: int) -> Photo | None:
    try:
        thumb = raw.extract_thumb()
        if thumb.format != rawpy.ThumbFormat.JPEG:
            return None
        with Image.open(io.BytesIO(thumb.data)) as source:
            if max(source.size) < decode_side:
                return None
            return _from_pillow(source, decode_side)
    except (rawpy.LibRawError, OSError):
        return None


def _raw_date(path: Path) -> str | None:
    """Many RAW formats are TIFF-based, so Pillow can often read their EXIF."""
    try:
        with Image.open(path) as source:
            return _exif_date(source.getexif())
    except Exception:  # not TIFF-based: the date is simply unknown
        return None


def _exif_date(exif: Image.Exif) -> str | None:
    """Return the capture time as an ISO string, or None."""
    for value in (exif.get_ifd(_EXIF_IFD).get(_DATE_ORIGINAL), exif.get(_DATE_TIME)):
        try:
            text = str(value).strip("\x00 ")
            return datetime.strptime(text, "%Y:%m:%d %H:%M:%S").isoformat()
        except ValueError:
            continue
    return None


def thumbnail_path(thumbnail_dir: Path, sha1: str) -> Path:
    """Thumbnails are keyed by content, so they survive renames and moves."""
    return thumbnail_dir / sha1[:2] / f"{sha1}.jpg"


def write_thumbnail(image: Image.Image, target: Path, size: int) -> None:
    """Write a JPEG thumbnail atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    thumbnail = image.copy()
    thumbnail.thumbnail((size, size), Image.Resampling.LANCZOS)
    # A unique temporary name: two identical photos may be decoded in parallel.
    temporary = target.with_name(f"{target.name}.{os.getpid()}-{id(image)}.tmp")
    thumbnail.save(temporary, "JPEG", quality=85)
    os.replace(temporary, target)


def ensure_thumbnail(source: Path, sha1: str, thumbnail_dir: Path, size: int) -> Path:
    """Return the cached thumbnail, creating it from the photo if it is missing."""
    target = thumbnail_path(thumbnail_dir, sha1)
    if not target.exists():
        write_thumbnail(load_photo(source).image, target, size)
    return target
