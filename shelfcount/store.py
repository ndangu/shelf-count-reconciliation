"""DuckDB inventory storage with field provenance and review status.

    python -m shelfcount.store ingest extracted.csv      # idempotent per photo
    python -m shelfcount.store queue                     # what needs a check
    python -m shelfcount.store correct FILE FIELD VALUE  # record a correction
    python -m shelfcount.store accept FILE FIELD         # confirm a suggestion
    python -m shelfcount.store report                    # audit_report.md
    python -m shelfcount.store trust ground_truth.csv    # is auto data right?

Statuses:
- ok: box reader with agreeing reads, passes the plausibility checks.
- fallback: only the v1 word-box parser read it -> review.
- suspect: fails a plausibility check (unknown department) -> review.
- missing: nothing reliable was read -> review.
- verified: a person entered or confirmed it; always wins over OCR.

Design:
- readings, suggestions, corrections: separate persistence layers.
- cells: effective field values; human corrections override OCR.
- items, review_queue, flags: typed snapshots, unresolved fields, and
  audit findings. Findings are trusted only when all fields are accepted.
- Re-ingest atomically replaces readings per photo, retaining corrections.
- Suggestions have no effect until accepted as corrections.
- Field provenance links reported values to their source photo.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

import duckdb
import pandas as pd


DB = "inventory.duckdb"
VALUE_FIELDS = ("dpci", "fit", "on_floor", "on_hand", "in_back")
INT_FIELDS = ("fit", "on_floor", "on_hand", "in_back")

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    file VARCHAR, item VARCHAR, field VARCHAR, value VARCHAR,
    source VARCHAR, status VARCHAR, ingested_at TIMESTAMP,
    PRIMARY KEY (file, field));
CREATE TABLE IF NOT EXISTS suggestions (     -- AI second reader: never \
auto-accepted
    file VARCHAR, field VARCHAR, value VARCHAR, model VARCHAR, created_at \
TIMESTAMP,
    PRIMARY KEY (file, field));
CREATE TABLE IF NOT EXISTS corrections (
    file VARCHAR, field VARCHAR, value VARCHAR, reviewer VARCHAR, \
corrected_at \
TIMESTAMP,
    PRIMARY KEY (file, field));

-- one row per (photo, field): a human correction always beats OCR
CREATE OR REPLACE VIEW cells AS
SELECT r.file, r.item, r.field,
       COALESCE(c.value, r.value)                       AS value,
       CASE WHEN c.file IS NULL THEN r.source ELSE 'human' END    AS source,
       CASE WHEN c.file IS NULL THEN r.status ELSE 'verified' END AS status
FROM readings r LEFT JOIN corrections c USING (file, field);

-- one row per photo, typed, with a review flag
CREATE OR REPLACE VIEW items AS
SELECT file, any_value(item) AS item,
       max(value) FILTER (WHERE field = 'dpci')                       AS dpci,
       TRY_CAST(max(value) FILTER (WHERE field = 'fit') AS INTEGER)      AS \
fit,
       TRY_CAST(max(value) FILTER (WHERE field = 'on_floor') AS INTEGER) AS \
on_floor,
       TRY_CAST(max(value) FILTER (WHERE field = 'on_hand') AS INTEGER)  AS \
on_hand,
       TRY_CAST(max(value) FILTER (WHERE field = 'in_back') AS INTEGER)  AS \
in_back,
       bool_or(status NOT IN ('ok', 'verified'))                        AS \
needs_review
FROM cells GROUP BY file;

CREATE OR REPLACE VIEW review_queue AS
SELECT c.file, c.item, c.field, c.value AS ocr_value, c.source, c.status, \
s.value AS suggested
FROM cells c LEFT JOIN suggestions s USING (file, field)
WHERE c.status NOT IN ('ok', 'verified')
ORDER BY CASE status WHEN 'suspect' THEN 0 WHEN 'fallback' THEN 1 ELSE 2 \
END, file, field;

-- audit rules (see analyze.py for the reasoning behind each)
CREATE OR REPLACE VIEW flags AS
WITH cap AS (SELECT dpci, count(DISTINCT fit) AS n_fits FROM items
             WHERE dpci IS NOT NULL AND fit IS NOT NULL GROUP BY dpci)
SELECT i.*,
       i.in_back > i.on_hand                   AS backroom_over_onhand,
       i.in_back > i.fit                       AS excess_backstock,
       i.on_floor = 0 AND i.in_back > 0        AS missed_fill,
       COALESCE(cap.n_fits > 1, false)         AS capacity_changed,
       round(i.in_back / NULLIF(i.fit, 0), 2)  AS back_to_fit,
       NOT i.needs_review                      AS trusted
FROM items i LEFT JOIN cap USING (dpci);
"""


# ----------------------------------------------------------------------
# DATABASE INITIALIZATION
# ----------------------------------------------------------------------


def connect(path: str = DB, read_only: bool = False):
    """Open DuckDB and initialize the schema unless read-only."""
    con = duckdb.connect(path, read_only=read_only)
    if not read_only:
        con.execute(SCHEMA)
    return con


# ----------------------------------------------------------------------
# READING NORMALIZATION AND INGEST
# ----------------------------------------------------------------------


def _status(field, value, source, suspect):
    """Return a value's status: missing, suspect, fallback or ok."""
    if value is None:
        return "missing"
    if field in suspect:
        return "suspect"
    return "fallback" if source == "fallback" else "ok"


def _clean(v):
    """Normalize missing CSV values to None and remove a trailing .0."""
    if (
        v is None
        or (isinstance(v, float) and pd.isna(v))
        or str(v) in ("", "None", "nan")
    ):
        return None
    return str(v).removesuffix(".0")


def ingest(con, rows) -> int:
    """Replace extractor readings by photo while retaining corrections.

    Idempotent per photo: a re-run replaces that photo's readings in one
    transaction, and corrections are kept.
    """
    rows = (
        rows.to_dict("records")
        if isinstance(rows, pd.DataFrame)
        else list(rows)
    )
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    out = []
    for r in rows:
        suspect = set(
            filter(None, str(_clean(r.get("suspect")) or "").split(","))
        )
        sources = dict(
            p.split(":", 1)
            for p in str(_clean(r.get("source")) or "").split(",")
            if ":" in p
        )
        for f in VALUE_FIELDS:
            v = _clean(r.get(f))
            out.append(
                (
                    r["file"],
                    _clean(r.get("item")),
                    f,
                    v,
                    sources.get(f, "box" if v else None),
                    _status(f, v, sources.get(f), suspect),
                    now,
                )
            )
    con.execute("BEGIN")
    try:
        con.executemany(
            "DELETE FROM readings WHERE file = ?", [(r["file"],) for r in rows]
        )
        con.executemany(
            "INSERT INTO readings VALUES (?, ?, ?, ?, ?, ?, ?)", out
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return len(out)


def correct(con, file, field, value, reviewer="nhu"):
    """Record a person's value for a field; it wins over OCR.

    Raises:
        ValueError: If the field is unknown or a count is not a whole
            number.
    """
    if field not in VALUE_FIELDS:
        raise ValueError(f"field must be one of {VALUE_FIELDS}")
    if field in INT_FIELDS and not str(value).isdigit():
        raise ValueError(f"{field} must be a whole number")
    if not con.execute(
        "SELECT 1 FROM readings WHERE file = ? AND field = ?", [file, field]
    ).fetchone():
        raise KeyError(f"no reading for {file}/{field}")
    con.execute(
        "INSERT OR REPLACE INTO corrections VALUES (?, ?, ?, ?, ?)",
        [
            file,
            field,
            str(value),
            reviewer,
            datetime.now(timezone.utc).replace(tzinfo=None),
        ],
    )


def accept_suggestion(con, file, field, reviewer="nhu"):
    """Confirm the AI's suggested value; it becomes a correction."""
    row = con.execute(
        "SELECT value FROM suggestions WHERE file = ? AND field = ?",
        [file, field],
    ).fetchone()
    if row is None or row[0] is None:
        raise KeyError(f"no suggestion for {file}/{field}")
    correct(con, file, field, row[0], reviewer)


# ----------------------------------------------------------------------
# REVIEW QUEUE AND CORRECTIONS
# ----------------------------------------------------------------------


def queue(con) -> pd.DataFrame:
    """Return every value still waiting for a person to check it."""
    return con.execute("SELECT * FROM review_queue").df()


def trust(con, truth: pd.DataFrame) -> dict:
    """Score the status labels against manually verified ground truth.

    When the pipeline says "ok", how often is it right, and how much is
    left for a person to check?
    """
    t = truth.melt(
        id_vars="file",
        value_vars=list(VALUE_FIELDS),
        var_name="field",
        value_name="truth",
    )
    t["truth"] = t["truth"].map(_clean)
    c = con.execute("SELECT file, field, value, status FROM cells").df()
    m = c.merge(t, on=["file", "field"])
    auto = m[m.status.isin(["ok", "verified"])]
    review = m[~m.status.isin(["ok", "verified"])]
    return {
        "values": len(m),
        "auto_accepted": len(auto),
        "auto_accepted_correct": int((auto.value == auto.truth).sum()),
        "auto_precision": round(float((auto.value == auto.truth).mean()), 3)
        if len(auto)
        else None,
        "sent_to_review": len(review),
        "review_rate": round(len(review) / len(m), 3) if len(m) else None,
        "wrong_values_caught_by_review": int(
            ((review.value != review.truth) & review.value.notna()).sum()
        ),
        "wrong_values_auto_accepted": int((auto.value != auto.truth).sum()),
    }


# ----------------------------------------------------------------------
# AUDIT AND VERIFICATION
# ----------------------------------------------------------------------


def report(con) -> str:
    """Write the audit report as Markdown, straight from SQL."""
    f = con.execute("SELECT * FROM flags ORDER BY item").df()
    q = queue(con)
    lines = [
        f"# Inventory audit ({len(f)} items)",
        "",
        f"- Values awaiting review: **{len(q)}** "
        f"({q.status.value_counts().to_dict() if len(q) else 'none'})",
        f"- Items fully trusted: **{int(f.trusted.sum())}/{len(f)}** "
        "(flags on untrusted items are provisional until reviewed)",
        "",
    ]
    rules = [
        (
            "excess_backstock",
            "More in back than the shelf holds (replenishment over-ships)",
        ),
        (
            "backroom_over_onhand",
            "Backroom count exceeds total on hand (count error)",
        ),
        ("missed_fill", "Empty shelf while stock sits in back"),
        ("capacity_changed", "Same item shows different shelf capacities"),
    ]
    for col, desc in rules:
        hits = f[f[col].fillna(False)]
        lines += [f"## {desc}: {len(hits)}", ""]
        if len(hits):
            lines += [
                "| item | fit | floor | on hand | in back | trusted |",
                "|---|---|---|---|---|---|",
            ]
            for _, r in hits.iterrows():
                lines.append(
                    f"| {r['item'] or r['file']} | {r['fit']} | "
                    f"{r['on_floor']} | "
                    f"{r['on_hand']} | {r['in_back']} | "
                    f"{'yes' if r['trusted'] else 'review'} |"
                )
            lines.append("")
    ex = f[f.excess_backstock.fillna(False)]
    lines.append(
        "Excess units in back beyond shelf capacity: "
        f"**{int((ex.in_back - ex.fit).sum())}**"
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["report"]
    con = connect()
    if cmd == "ingest":
        print(
            ingest(
                con,
                pd.read_csv(args[0] if args else "extracted.csv", dtype=str),
            ),
            "values loaded",
        )
    elif cmd == "queue":
        print(queue(con).to_string(index=False))
    elif cmd == "correct":
        correct(con, *args[:3])
        print("saved")
    elif cmd == "accept":
        accept_suggestion(con, *args[:2])
        print("accepted")
    elif cmd == "report":
        open("audit_report.md", "w").write(report(con))
        print(report(con))
    elif cmd == "trust":
        for k, v in trust(
            con,
            pd.read_csv(args[0] if args else "ground_truth.csv", dtype=str),
        ).items():
            print(f"{k:30} {v}")
