"""Photo-to-snapshot conversion and CSV export.

    python -m shelfcount.snapshots photos_new --date 05-01 > snapshots.csv

- DPCI, TCIN, screen type, history rows: dpci_reader on any screen, then
  recover_from_batch across the folder.
- fit, on floor, on hand, in back: extract.py, Item Info screens only;
  its unread or suspect fields are added to the review column.
- Not read yet, so a person types them: breakout "Salesfloor N", typed
  counts, backroom quantities.
- time is the reader's guess with time_checked=no: photos carry no
  capture time and the status-bar clock is not read reliably. Check it,
  since flags.py orders the day by it.
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from shelfcount import dpci_reader, extract


COLS = [
    "file",
    "screen",
    "date",
    "time",
    "time_checked",
    "item",
    "dpci",
    "tcin",
    "dpci_source",
    "fit",
    "fit2",
    "on_floor",
    "on_hand",
    "in_back",
    "salesfloor",
    "backroom",
    "counted",
    "audit_date",
    "audit_days",
    "delivery_date",
    "can_scan",
    "skip",
    "review",
]


def one(path: Path) -> dict:
    """Read one photo into a snapshot row."""
    row = dpci_reader.read_photo(path)
    row["file"] = path.name
    row["time_checked"] = "no"
    if row.get("screen") == "info":
        v = extract.extract_one(path)
        for k in ("fit", "on_floor", "on_hand", "in_back"):
            row[k] = v.get(k)
        row["item"] = v.get("item")
        if v.get("missing") or v.get("suspect"):
            row["review"] = "; ".join(
                filter(
                    None,
                    [
                        row.get("review"),
                        v.get("missing") and f"unread: {v['missing']}",
                        v.get("suspect") and f"check: {v['suspect']}",
                    ],
                )
            )
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--date", required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    files = sorted(Path(a.folder).glob("*.jpg"))
    with Pool(a.workers) as pool:
        rows = dpci_reader.recover_from_batch(pool.map(one, files))
    df = pd.DataFrame(rows).reindex(columns=COLS)
    df["date"] = a.date
    df.to_csv(sys.stdout, index=False)
