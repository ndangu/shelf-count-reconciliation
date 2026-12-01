"""Regression checks for the synthetic inventory demonstration.

- data/demo_snapshots.csv is made up (demo items, 000-00- numbers).
- Building the report from it -> 7 items, 6 flagged, and the flags the
  walkthrough shows (premature scan-in, on hand too low, excess backstock).
"""

import pandas as pd

from shelfcount import report


def test_demo_report_builds():
    df = pd.read_csv("data/demo_snapshots.csv", dtype=str)
    page, days, flags, totals = report.build(df, "05-01", None, None, None)
    assert totals["items"] == 7
    assert totals["items_flagged"] == 6
    kinds = {f.kind for f in flags}
    assert {
        "possible premature scan-in",
        "system on hand too low",
        "excess backstock",
        "backstocked with room on shelf",
    } <= kinds
    assert "demo oat milk 64 oz" in page


def test_demo_data_has_no_real_item_numbers():
    df = pd.read_csv("data/demo_snapshots.csv", dtype=str)
    assert df["dpci"].str.startswith("000-00-").all()
    assert df["item"].str.startswith("demo ").all()
