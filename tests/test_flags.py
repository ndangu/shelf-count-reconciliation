"""Audit rules, report aggregation, and item identifier tests.

- Hand-built snapshot tables; no photos.
- Every flag rule, including same-minute ordering, backstock as a work
  log, and fill only when nothing contradicts it.
- Report: a summary with a number not in the data falls back to the
  template.
- dpci_reader: ID-line regex, tie vote, department rule, recovery only
  from a clean, unconflicted pair, history rows.
"""

import pandas as pd
import pytest

from shelfcount import dpci_reader, flags, report


def snaps(*rows):
    cols = [
        "file",
        "screen",
        "date",
        "time",
        "item",
        "dpci",
        "fit",
        "fit2",
        "on_floor",
        "on_hand",
        "in_back",
        "salesfloor",
        "backroom",
        "counted",
        "audit_days",
        "delivery_date",
        "can_scan",
        "skip",
    ]
    out = []
    for i, r in enumerate(rows):
        base = {c: None for c in cols}
        base.update(
            {
                "file": f"p{i}.jpg",
                "date": "05-01",
                "item": "Item",
                "dpci": "284-11-0001",
            }
        )
        base.update(r)
        out.append(
            {k: (None if v is None else str(v)) for k, v in base.items()}
        )
    return pd.DataFrame(out)


def kinds(df, delivered=None):
    days, fl = flags.run(df, delivered)
    return {f.kind: f for f in fl}, days


def test_tillamook_order_capacity_then_floor_correction():
    # three photos in the same minute, given out of order: system first, then
    # your fixes
    df = snaps(
        {
            "screen": "info",
            "time": "21:00",
            "fit": 8,
            "on_floor": 8,
            "on_hand": 8,
            "in_back": 2,
        },
        {
            "screen": "info",
            "time": "21:00",
            "fit": 8,
            "on_floor": 0,
            "on_hand": 8,
            "in_back": 2,
        },
        {
            "screen": "info",
            "time": "21:00",
            "fit": 7,
            "on_floor": 0,
            "on_hand": 8,
            "in_back": 2,
        },
        {
            "screen": "info",
            "time": "16:49",
            "fit": 7,
            "on_floor": 0,
            "on_hand": 8,
            "in_back": 0,
        },
    )
    k, days = kinds(df, delivered=True)
    d = days[0]
    assert [c[:3] for c in d.corrections] == [
        ("capacity", 7, 8),
        ("on floor", 0, 8),
    ]
    assert d.backstocked == 2
    assert k["system on hand too low"].units == 2  # 8 set + 2 back - 8 on hand
    assert k["backstocked with room on shelf"].units == 2
    assert (
        k["capacity was wrong"].evidence == "fit changed 7 -> 8 the same day"
    )
    assert k["possible premature scan-in"].units == 8


def test_single_photo_counts_that_dont_add_up():
    k, _ = kinds(
        snaps(
            {
                "screen": "info",
                "time": "21:07",
                "fit": 20,
                "on_floor": 20,
                "on_hand": 24,
                "in_back": 6,
            }
        )
    )
    assert k["system on hand too low"].units == 2


def test_breakout_salesfloor_is_the_real_floor_and_backroom_counts_as_back():
    df = snaps(
        {
            "screen": "info",
            "time": "20:58",
            "fit": 60,
            "on_floor": 29,
            "on_hand": 35,
            "in_back": 2,
        },
        {
            "screen": "breakout",
            "time": "20:59",
            "fit": 48,
            "on_hand": 35,
            "salesfloor": 48,
            "backroom": 2,
        },
    )
    k, d = kinds(df)
    assert k["system on hand too low"].units == 15
    assert (
        k["capacity was wrong"].evidence == "fit changed 60 -> 48 the same day"
    )


def test_typed_count_above_capacity_suggests_a_minimum():
    df = snaps(
        {"screen": "count", "fit": 14, "counted": 20},
        {
            "screen": "info",
            "time": "21:08",
            "fit": 14,
            "on_floor": 5,
            "on_hand": 18,
            "in_back": 3,
        },
    )
    k, _ = kinds(df)
    assert (
        k["more fits than capacity"].action
        == "Raise capacity to at least 20 (that many physically fit)"
    )
    assert k["system on hand too low"].units == 5


def test_backstock_is_a_work_log_not_an_error():
    df = snaps(
        {
            "screen": "info",
            "time": "16:29",
            "fit": 16,
            "on_floor": 9,
            "on_hand": 19,
            "in_back": 0,
        },
        {
            "screen": "info",
            "time": "20:56",
            "fit": 16,
            "on_floor": 9,
            "on_hand": 19,
            "in_back": 4,
        },
    )
    k, days = kinds(df)
    assert days[0].backstocked == 4 and days[0].back_times == (
        "16:29",
        "20:56",
    )
    assert "backstocked with room on shelf" in k
    assert "fill" not in k  # the "room" is not real


def test_fill_only_when_there_is_no_contradiction():
    k, _ = kinds(
        snaps(
            {
                "screen": "info",
                "time": "16:00",
                "fit": 10,
                "on_floor": 4,
                "on_hand": 12,
                "in_back": 8,
            }
        )
    )
    assert k["fill"].units == 6 and "system on hand too low" not in k


def test_excess_and_impossible_counts():
    k, _ = kinds(
        snaps(
            {
                "screen": "info",
                "time": "21:05",
                "fit": 8,
                "on_floor": 0,
                "on_hand": 6,
                "in_back": 9,
            }
        )
    )
    assert "excess backstock" in k and "in back exceeds on hand" in k


def test_premature_scan_in_needs_delivery_and_can_be_confirmed():
    row = {
        "screen": "info",
        "time": "16:43",
        "fit": 6,
        "on_floor": 0,
        "on_hand": 11,
        "in_back": 0,
    }
    assert (
        "possible premature scan-in" not in kinds(snaps(row))[0]
    )  # delivery unknown
    hist = {"screen": "history", "audit_days": 12, "delivery_date": "05-01"}
    k, _ = kinds(snaps(row, hist))
    assert k["possible premature scan-in"].units == 11
    k, _ = kinds(snaps({**row, "can_scan": "no"}, hist))
    assert k["possible premature scan-in"].action.startswith("Confirmed")


def test_stale_audit_levels_and_priority_order():
    df = pd.concat(
        [
            snaps(
                {
                    "screen": "history",
                    "audit_days": 148,
                    "delivery_date": "05-01",
                }
            ),
            snaps(
                {"dpci": "284-11-0002", "screen": "history", "audit_days": 45}
            ),
        ]
    )
    days, fl = flags.run(df)
    sev = {f.dpci: f.severity for f in fl}
    assert sev == {"284-11-0001": "high", "284-11-0002": "medium"}
    assert fl[0].dpci == "284-11-0001"


def test_repeats_and_blank_dpcis_are_ignored():
    df = snaps(
        {
            "screen": "info",
            "time": "1",
            "fit": 5,
            "on_floor": 0,
            "on_hand": 7,
            "in_back": 0,
            "skip": "repeat",
        },
        {"screen": "shelf", "dpci": None},
    )
    days, fl = flags.run(df)
    assert days == [] and fl == []


def test_report_builds_and_summary_is_grounded():
    df = snaps(
        {
            "screen": "info",
            "time": "20:58",
            "fit": 60,
            "on_floor": 29,
            "on_hand": 35,
            "in_back": 2,
        },
        {
            "screen": "breakout",
            "time": "20:59",
            "fit": 48,
            "on_hand": 35,
            "salesfloor": 48,
            "backroom": 2,
        },
    )

    class Liar:
        def complete(self, *a, **k):
            return "The system is missing 999 units."

    class Honest:
        def complete(self, *a, **k):
            return "The system is short 15 units on 1 item. Adjust on hand."

    page, _, _, t = report.build(df, "05-01", llm=Liar())
    assert (
        "(template)" in page
        and "999" not in page
        and t["units_missing_from_on_hand"] == 15
    )
    page, _, _, _ = report.build(df, "05-01", llm=Honest())
    assert "(ai)" in page and "short 15 units" in page


@pytest.mark.parametrize(
    "text,dpci,tcin",
    [
        ("284 00 1234 • 10000001", "284-00-1234", "10000001"),
        ("284 00 1234 © 10000001", "284-00-1234", "10000001"),
        ("210 00 9999", "210-00-9999", None),
    ],
)
def test_id_line_pattern(text, dpci, tcin):
    m = dpci_reader.ID_LINE.search(text)
    assert "-".join(m.groups()[:3]) == dpci and m.group(4) == tcin


def test_vote_and_department_rule():
    assert dpci_reader._vote(["a", "a", "b"]) == ("a", 2)
    assert dpci_reader._vote(["a", "b"])[0] is None  # a tie is not agreement
    assert (
        "598" not in dpci_reader.KNOWN_DEPTS
        and {"210", "216", "284"} <= dpci_reader.KNOWN_DEPTS
    )


def test_recovery_needs_a_clean_pair_and_no_conflict():
    rows = [
        {"dpci": "284-11-0937", "tcin": "10000003", "dpci_source": "read"},
        {
            "dpci": None,
            "tcin": "10000003",
            "dpci_source": None,
            "review": "reads disagree",
        },
        {"dpci": None, "tcin": "99999999", "dpci_source": None},
        {"dpci": "284-10-0278", "tcin": "11111111", "dpci_source": "read"},
        {"dpci": "284-10-0279", "tcin": "11111111", "dpci_source": "read"},
        {"dpci": None, "tcin": "11111111", "dpci_source": None},
    ]
    out = dpci_reader.recover_from_batch(rows)
    assert (
        out[1]["dpci"] == "284-11-0937"
        and out[1]["dpci_source"] == "tcin_match"
    )
    assert (
        out[2]["dpci"] is None and out[5]["dpci"] is None
    )  # unknown TCIN / conflicting pair


def test_history_row_pattern():
    m = dpci_reader.HIST_ROW.search("Audit Jan 21 9:38 AM 100")
    assert (
        m.group(1) == "Audit"
        and m.group(2) == "Jan"
        and m.group(3) == "21"
        and m.group(4) == "100"
    )
    assert (
        dpci_reader.screen_type("Item Inventory On the Way Inventory History")
        == "history"
    )
    assert dpci_reader.screen_type("Item Info Fill or Take") == "info"
