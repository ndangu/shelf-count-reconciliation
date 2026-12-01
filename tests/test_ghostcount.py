"""Original word-box parsing and inventory audit rule tests.

- Synthetic word boxes and hand-built rows; no photos.
- Count above its label, fit summed across locations, regex fields,
  plausibility flags, the majority vote and the 4 audit rules.
"""

import pandas as pd

from shelfcount.analyze import audit
from shelfcount.extract_baseline import (
    fit_total,
    number_above,
    parse,
    validate,
    vote,
)


def w(t, x, y, h=20, width=None):
    return {"t": t, "x": x, "y": y, "w": width or 10 * len(t), "h": h}


def test_number_above_reads_count_over_its_label():
    ws = [
        w("7", 100, 100),
        w("on", 100, 140),
        w("the", 130, 140),
        w("floor", 170, 140),
    ]
    assert number_above(ws, "floor") == 7


def test_number_above_ignores_numbers_far_away():
    ws = [w("99", 600, 20), w("on", 100, 140), w("floor", 170, 140)]
    assert number_above(ws, "floor") is None


def test_fit_total_sums_multiple_locations():
    ws = [
        w("15", 10, 50),
        w("fit", 40, 50),
        w("15", 200, 50),
        w("fit", 230, 50),
        w("5", 400, 50),
        w("fit", 420, 50),
    ]
    assert fit_total(ws) == 35


def test_parse_extracts_dpci_location_and_back():
    row = parse([], "Item Info 284 00 5678 • 10000002 B46 (7) 33 in back")
    assert row["dpci"] == "284-00-5678"
    assert row["location"] == "B46(7)"
    assert row["in_back"] == 33


def test_validate_flags_implausible_values():
    assert "fit" in validate({"fit": 324, "dpci": "284-00-0008"})
    assert "dpci" in validate({"fit": 8, "dpci": "588-07-2373"})
    assert validate({"fit": 8, "dpci": "288-00-4321"}) == []


def test_vote_prefers_majority_and_skips_missing():
    rows = [{"fit": 24}, {"fit": 324}, {"fit": 24}, {"fit": None}]
    assert vote(rows, "fit") == 24
    assert vote([{"fit": None}], "fit") is None


def test_audit_rules():
    df = pd.DataFrame(
        [
            {
                "item": "cottage",
                "dpci": "a",
                "fit": 8,
                "on_floor": 7,
                "on_hand": 44,
                "in_back": 33,
            },
            {
                "item": "chobani",
                "dpci": "b",
                "fit": 54,
                "on_floor": 0,
                "on_hand": 5,
                "in_back": 9,
            },
            {
                "item": "eggs",
                "dpci": "c",
                "fit": 6,
                "on_floor": 0,
                "on_hand": 11,
                "in_back": 4,
            },
            {
                "item": "dough",
                "dpci": "d",
                "fit": 24,
                "on_floor": 24,
                "on_hand": 23,
                "in_back": 2,
            },
            {
                "item": "dough",
                "dpci": "d",
                "fit": 36,
                "on_floor": 18,
                "on_hand": 23,
                "in_back": 2,
            },
        ]
    )
    r = audit(df).set_index("item")
    assert r.loc["cottage", "excess_backstock"]
    assert r.loc[
        "chobani", "backroom_over_onhand"
    ]  # impossible: back alone > on hand
    assert not r.loc["cottage", "backroom_over_onhand"]
    assert r.loc["eggs", "missed_fill"]
    assert r.loc["dough", "capacity_changed"].all()
