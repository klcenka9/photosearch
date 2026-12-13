"""Duplicate grouping and safe removal."""

from photosearch.duplicates import extra_copies, find_duplicates
from photosearch.store import ImageRecord


def record(path, size=10, date="2024-01-01T10:00:00", sha1="a"):
    return ImageRecord(path, 0, size, sha1, 1, 1, date, 0)


def test_groups_need_every_chosen_property():
    records = [record("a"), record("b"), record("c", size=11), record("d", date=None)]
    assert [[r.rel_path for r in g] for g in find_duplicates(records)] == [["a", "b"]]
    assert len(find_duplicates(records, by_date=False)[0]) == 3
    assert len(find_duplicates(records, by_size=False)[0]) == 3
    assert find_duplicates(records, by_size=False, by_date=False) == []


def test_only_identical_copies_are_extra():
    group = [record("a", sha1="x"), record("bb", sha1="x"), record("ccc", sha1="y")]
    assert extra_copies(group) == {"bb"}
