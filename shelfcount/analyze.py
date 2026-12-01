"""OCR accuracy and audit analysis against verified labels.

- Accuracy: each field of extracted.csv against ground_truth.csv.
- The audit runs on the labels, not on OCR output. Normally on_hand =
  on_floor + in_back.
- backroom_over_onhand: in_back > on_hand -> impossible, so a count
  error (such as a premature scan-in).
- excess_backstock: in_back > fit -> more in back than the shelf holds.
- missed_fill: on_floor == 0 < in_back -> empty shelf, stock in back.
- capacity_changed: same DPCI, different fit across photos -> a
  capacity correction.
- Writes audit_report.csv and prints excess units beyond capacity.

Run: python -m shelfcount.analyze  (reads extracted.csv and ground_truth.csv)
"""

import pandas as pd


FIELDS = ["dpci", "fit", "on_floor", "on_hand", "in_back"]


def ocr_accuracy(ocr, truth):
    """Return each field's accuracy: OCR values against the labels."""
    m = truth.merge(ocr, on="file", suffixes=("", "_ocr"))
    per_field = {}
    for f in FIELDS:
        a, b = (
            m[f].astype(str),
            m[f + "_ocr"].astype(str).str.replace(r"\.0$", "", regex=True),
        )
        per_field[f] = (a == b).mean()
    return pd.Series(per_field), len(m)


def audit(df):
    """Add one column per audit rule, True where the item breaks it."""
    df = df.copy()
    df["excess_backstock"] = df["in_back"] > df["fit"]
    df["backroom_over_onhand"] = df["in_back"] > df["on_hand"]
    df["missed_fill"] = (df["on_floor"] == 0) & (df["in_back"] > 0)
    df["capacity_changed"] = df.groupby("dpci")["fit"].transform("nunique") > 1
    df["back_to_fit"] = (df["in_back"] / df["fit"]).round(2)
    return df


if __name__ == "__main__":
    truth = pd.read_csv("ground_truth.csv", dtype={"dpci": str})
    ocr = pd.read_csv("extracted.csv", dtype={"dpci": str})

    acc, n = ocr_accuracy(ocr, truth)
    print(f"OCR field accuracy on {n} item photos:")
    print(
        (acc * 100).round(0).astype(int).astype(str).add("%").to_string(), "\n"
    )

    report = audit(truth)
    flags = [
        "backroom_over_onhand",
        "excess_backstock",
        "missed_fill",
        "capacity_changed",
    ]
    report.to_csv("audit_report.csv", index=False)
    for f in flags:
        hits = report[report[f]]
        print(f"{f}: {len(hits)} items")
        for _, r in hits.iterrows():
            print(
                f"   {r['item']}: fit {r['fit']}, floor {r['on_floor']}, "
                f"on hand {r['on_hand']}, in back {r['in_back']}"
            )
    excess = report[report["excess_backstock"]]
    print(
        "\nExcess units in back beyond shelf capacity: "
        f"{int((excess['in_back'] - excess['fit']).sum())}"
    )
