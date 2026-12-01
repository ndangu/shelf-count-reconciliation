"""Photo-to-snapshot conversion tests.

- The two readers are faked -> no photos, no Tesseract; these tests check
  only what snapshots adds on top of them.
- Item Info screens: counts and item come from extract; unread and
  suspect fields join the review column next to the reader's own note.
- Other screens: extract never runs, and counts stay empty.
- Every row: the file name, and time_checked "no" (the clock is a guess).
"""

from pathlib import Path

import pytest

from shelfcount import dpci_reader, extract, snapshots


@pytest.fixture
def readers(monkeypatch):
    """Fake both readers; return the list of photos extract was asked for."""
    calls = []

    def fake_read_photo(path):
        if "info" in path.name:
            return {"screen": "info", "dpci": "001-02-0003", "review": None}
        return {"screen": "history", "dpci": "001-02-0003"}

    def fake_extract_one(path):
        calls.append(path.name)
        return {
            "fit": 12,
            "on_floor": 10,
            "on_hand": 30,
            "in_back": 20,
            "item": "oat milk",
            "missing": "fit2",
            "suspect": "",
        }

    monkeypatch.setattr(dpci_reader, "read_photo", fake_read_photo)
    monkeypatch.setattr(extract, "extract_one", fake_extract_one)
    return calls


def test_info_screen_takes_counts_from_extract(readers):
    row = snapshots.one(Path("photos/IMG_1_info.jpg"))
    assert row["file"] == "IMG_1_info.jpg"
    assert row["time_checked"] == "no"
    assert (row["fit"], row["on_floor"], row["on_hand"], row["in_back"]) == (
        12, 10, 30, 20,
    )
    assert row["item"] == "oat milk"
    # only the unread field is noted; an empty suspect adds nothing
    assert row["review"] == "unread: fit2"
    assert readers == ["IMG_1_info.jpg"]


def test_review_keeps_the_readers_own_note(readers, monkeypatch):
    monkeypatch.setattr(
        dpci_reader,
        "read_photo",
        lambda p: {"screen": "info", "review": "dpci from batch"},
    )
    row = snapshots.one(Path("IMG_2_info.jpg"))
    assert row["review"] == "dpci from batch; unread: fit2"


def test_other_screens_skip_extract(readers):
    row = snapshots.one(Path("IMG_3_history.jpg"))
    assert row["screen"] == "history"
    assert "fit" not in row and "on_hand" not in row
    assert row["time_checked"] == "no"
    assert readers == []
