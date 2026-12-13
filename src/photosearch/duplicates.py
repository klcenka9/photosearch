"""Group indexed photos that have the same file size and/or capture date."""

from collections import defaultdict
from collections.abc import Iterable

from photosearch.store import ImageRecord


def find_duplicates(
    records: Iterable[ImageRecord], by_size: bool = True, by_date: bool = True
) -> list[list[ImageRecord]]:
    """Return groups of two or more photos that agree on every chosen property.

    Photos without an EXIF date are left out when grouping by date.
    """
    if not (by_size or by_date):
        return []
    groups: dict[tuple, list[ImageRecord]] = defaultdict(list)
    for record in records:
        if by_date and not record.exif_date:
            continue
        key = (record.size if by_size else None, record.exif_date if by_date else None)
        groups[key].append(record)
    found = (sorted(group, key=lambda r: (len(r.rel_path), r.rel_path)) for group in groups.values())
    return sorted((g for g in found if len(g) > 1), key=lambda g: g[0].rel_path)


def extra_copies(group: list[ImageRecord]) -> set[str]:
    """Paths that are byte-identical to an earlier photo of the group."""
    seen: set[str] = set()
    extras: set[str] = set()
    for record in group:
        if record.sha1 in seen:
            extras.add(record.rel_path)
        seen.add(record.sha1)
    return extras
