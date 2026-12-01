"""HTML inventory audit report based on snapshot flag rules.

    python -m shelfcount.report labels_new.csv --date 05-01 --delivered-today
    python -m shelfcount.report extracted_snapshots.csv --date 05-01
    python -m shelfcount.report labels_new.csv --date 05-01 --ai  # AI summary

- Writes results/report_<date>.html (prints to PDF) and
  results/flags_<date>.csv (every flag with its photos).
- Sections: five headline numbers, a summary, top 10 actions, backstock
  log, corrections, inline SVG charts, every flag, data quality.
- AI summary: totals + top flags as JSON -> model -> shown only if every
  number in it appears in that JSON; otherwise, or on any error, a
  template written from the totals. The page says which one it shows.
- Every value is HTML-escaped, model text included.
- Data quality shows the item-ID scores from results/dpci_*.json when
  they exist.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd

from shelfcount import flags as flag_rules


CSS = """
:root {
  --ink:#1f2328;
  --muted:#5b636e;
  --line:#d8dde3;
  --bg:#fff;
  --card:#f6f8fa;
  --hi:#b42318;
  --md:#b54708;
  --ok:#2f6f5e;
  --bar:#3e6fb0;
  --bar2:#9aa8b8;
}
@media (prefers-color-scheme:dark) {
  :root {
    --ink:#e6e8eb;
    --muted:#9aa3ad;
    --line:#30363d;
    --bg:#0d1117;
    --card:#161b22;
    --bar:#6c9bd8;
    --bar2:#59636e;
  }
}
body {
  font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;
  color:var(--ink);
  background:var(--bg);
  max-width:960px;
  margin:24px auto;
  padding:0 16px;
}
h1 { font-size:22px; margin:0 0 4px; }
h2 {
  font-size:16px;
  margin:26px 0 8px;
  border-bottom:1px solid var(--line);
  padding-bottom:4px;
}
.muted { color:var(--muted); }
.kpis {
  display:grid;
  grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
  gap:10px;
  margin:14px 0;
}
.kpi {
  background:var(--card);
  border:1px solid var(--line);
  border-radius:8px;
  padding:10px 12px;
}
.kpi b { display:block; font-size:24px; }
table { border-collapse:collapse; width:100%; font-size:13px; }
th,td {
  text-align:left;
  padding:5px 6px;
  border-bottom:1px solid var(--line);
  vertical-align:top;
}
th { color:var(--muted); font-weight:600; }
.sev-high { color:var(--hi); font-weight:600; }
.sev-medium { color:var(--md); font-weight:600; }
.sev-normal { color:var(--ok); }
svg text { fill:var(--ink); font-size:11px; }
.note {
  background:var(--card);
  border-left:3px solid var(--bar);
  padding:8px 12px;
  border-radius:4px;
}
@media print {
  body { margin:0; }
  h2 { break-after:avoid; }
}
"""


def bars(rows, title, a_label, b_label=None, width=900):
    """Horizontal bar chart as inline SVG. rows = [(label, a, b|None)]."""
    if not rows:
        return ""
    top = max(max(a, b or 0) for _, a, b in rows) or 1
    bh, gap, left = (9 if b_label else 14), 8, 210
    per = (bh * (2 if b_label else 1)) + gap
    h = len(rows) * per + 34
    out = [
        f'<svg viewBox="0 0 {width} {h}" width="100%" role="img" '
        f'aria-label="{html.escape(title)}">'
    ]
    for i, (label, a, b) in enumerate(rows):
        y = 26 + i * per
        out.append(
            f'<text x="{left - 8}" y="{y + bh}" '
            f'text-anchor="end">{html.escape(label[:32])}</text>'
        )
        wa = (width - left - 60) * a / top
        out.append(
            f'<rect x="{left}" y="{y}" width="{wa:.1f}" height="{bh}" '
            f'fill="var(--bar)" rx="2"/>'
            f'<text x="{left + wa + 4:.1f}" y="{y + bh - 1}">{a:g}</text>'
        )
        if b_label:
            wb = (width - left - 60) * (b or 0) / top
            out.append(
                f'<rect x="{left}" y="{y + bh}" width="{wb:.1f}" '
                f'height="{bh}" fill="var(--bar2)" rx="2"/>'
                f'<text x="{left + wb + 4:.1f}" '
                f'y="{y + 2 * bh - 1}">{(b or 0):g}</text>'
            )
    legend = (
        f'<rect x="{left}" y="4" width="10" height="10" '
        f'fill="var(--bar)"/><text x="{left + 14}" '
        f'y="13">{html.escape(a_label)}</text>'
    )
    if b_label:
        legend += (
            f'<rect x="{left + 260}" y="4" width="10" height="10" '
            'fill="var(--bar2)"/>'
            f'<text x="{left + 274}" y="13">{html.escape(b_label)}</text>'
        )
    out.insert(1, legend)
    out.append("</svg>")
    return (
        "<h3 style='font-size:14px;margin:14px 0 "
        f"2px'>{html.escape(title)}</h3>" + "".join(out)
    )


def table(rows, cols):
    """Render rows as an HTML table, escaping every value."""
    head = "".join(f"<th>{html.escape(c)}</th>" for c, _ in cols)
    body = []
    for r in rows:
        cells = []
        for _, key in cols:
            v = r.get(key, "")
            cls = f' class="sev-{v}"' if key == "severity" else ""
            text = "" if v is None or v != v else str(v)  # v != v: naN
            cells.append(f"<td{cls}>{html.escape(text)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    rows_html = "".join(body)
    return (
        f"<table><thead><tr>{head}</tr></thead>"
        f"<tbody>{rows_html}</tbody></table>"
    )


SUMMARY_SYSTEM = (
    "You write a 3-sentence summary of a store inventory audit for a "
    "manager. Use only the "
    "numbers in the JSON. Name the biggest problem first and say what to do. "
    "No speculation."
)


def grounded(text, facts) -> bool:
    """Return whether every number in the text appears in the facts."""
    allowed = set(re.findall(r"\d+(?:\.\d+)?", json.dumps(facts)))
    return all(n in allowed for n in re.findall(r"\d+(?:\.\d+)?", text))


def template_summary(t, top):
    """Write the summary from the totals alone, with no model."""
    s = [f"{t['items_flagged']} of {t['items']} items need attention."]
    if t["units_missing_from_on_hand"]:
        s.append(
            f"The system's on hand is short by "
            f"{t['units_missing_from_on_hand']} units that are "
            f"actually on the floor or in back, so ordering and district "
            f"reports undercount stock."
        )
    if t["units_backstocked"]:
        s.append(
            f"{t['units_backstocked']} units were backstocked today; for "
            f"most of those items the system "
            f"still showed room on the shelf, which points to wrong on-floor "
            f"counts or capacities."
        )
    if top:
        s.append(f"Start with {top[0].item}: {top[0].action.lower()}.")
    return " ".join(s)


def build(df, date, delivered_today=None, llm=None, quality=None):
    """Build the report's HTML for one date.

    Args:
        df: the snapshot table.
        date: the date to report, like "05-01".
        delivered_today: whether a delivery came that day; None if unknown.
        llm: a model client for the summary, or None for the template.
        quality: OCR data-quality numbers to show, if any.
    """
    day_df = df[df.date == date] if "date" in df else df
    days, flags = flag_rules.run(day_df, delivered_today)
    t = flag_rules.totals(days, flags)
    actions = [f for f in flags if f.kind != "stale count"]
    top = actions[:10]

    summary, source = template_summary(t, top), "template"
    if llm is not None:
        facts = {"totals": t, "top_flags": [f.row() for f in top]}
        try:
            text = llm.complete(
                SUMMARY_SYSTEM, json.dumps(facts), max_tokens=220
            ).strip()
            if text and grounded(text, facts):
                summary, source = text, "ai"
        except Exception:  # nosec B110
            # any model failure -> the template summary stays
            pass

    kpis = [
        ("Items checked", t["items"]),
        ("Items flagged", t["items_flagged"]),
        ("Units missing from on hand", t["units_missing_from_on_hand"]),
        ("Units backstocked", t["units_backstocked"]),
        ("Items, audit 90+ days", t["items_audit_90_plus"]),
    ]
    back_log = [
        {
            "item": d.item,
            "dpci": d.dpci,
            "units": d.backstocked,
            "in back": f"{int(d.first_back)} → {int(d.last_back)}",
            "photos": f"{d.back_times[0] or '?'} → {d.back_times[1] or '?'}",
        }
        for d in days
        if d.backstocked > 0
    ]
    corr = [
        {
            "item": d.item,
            "what": c[0],
            "before": int(c[1]),
            "after": int(c[2]),
            "time": c[3],
            "photo": c[4],
        }
        for d in days
        for c in d.corrections
    ]
    missing = sorted(
        [
            (f.item, f.units, None)
            for f in flags
            if f.kind == "system on hand too low"
        ],
        key=lambda r: -r[1],
    )
    room = {
        f.dpci: f for f in flags if f.kind == "backstocked with room on shelf"
    }
    bvr = sorted(
        [
            (d.item, d.backstocked, int(d.system_fit - d.system_floor))
            for d in days
            if d.dpci in room
        ],
        key=lambda r: -r[1],
    )
    audit = sorted(
        [
            (d.item, int(d.audit_days), None)
            for d in days
            if d.audit_days is not None
        ],
        key=lambda r: -r[1],
    )

    n_photos = len(day_df)
    q = ""
    if quality:
        q = "".join(
            f"<li>{html.escape(k)}: {html.escape(str(v))}</li>"
            for k, v in quality.items()
        )
    parts = [
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta "
        f"name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Inventory Audit "
        f"{html.escape(date)}</title><style>{CSS}</style></head><body>",
        f"<h1>Inventory audit · {html.escape(date)}</h1>",
        f"<div class='muted'>{n_photos} photos · {t['items']} items · flags "
        f"come from fixed rules over the "
        f"handheld's own numbers; each one lists the photos behind it.</div>",
        "<div class='kpis'>"
        + "".join(
            f"<div class='kpi'><b>{v}</b>{html.escape(k)}</div>"
            for k, v in kpis
        )
        + "</div>",
        "<div class='note'><b>Summary</b> <span "
        f"class='muted'>({source})</span><br>{html.escape(summary)}</div>",
        "<h2>Top actions</h2>",
        table(
            [f.row() for f in top],
            [
                ("Item", "item"),
                ("Flag", "flag"),
                ("Severity", "severity"),
                ("Evidence", "evidence"),
                ("Action", "action"),
            ],
        ),
        "<h2>Backstock log</h2>",
        table(
            back_log,
            [
                ("Item", "item"),
                ("Units", "units"),
                ("In back", "in back"),
                ("Between", "photos"),
            ],
        )
        if back_log
        else "<p class='muted'>No backstocking seen.</p>",
        "<h2>Your corrections</h2>",
        table(
            corr,
            [
                ("Item", "item"),
                ("Changed", "what"),
                ("Before", "before"),
                ("After", "after"),
                ("Time", "time"),
                ("Photo", "photo"),
            ],
        )
        if corr
        else "<p class='muted'>None.</p>",
        "<h2>Charts</h2>",
        bars(
            missing,
            "Units the system is missing (floor + back − on hand)",
            "units",
        ),
        bars(
            bvr,
            "Backstocked vs. room the system thought was on the shelf",
            "backstocked",
            "system room (fit − on floor)",
        ),
        bars(audit, "Days since last audit", "days"),
        "<h2>Every flag</h2>",
        table(
            [f.row() for f in flags],
            [
                ("Item", "item"),
                ("DPCI", "dpci"),
                ("Flag", "flag"),
                ("Severity", "severity"),
                ("Units", "units"),
                ("Evidence", "evidence"),
                ("Photos", "photos"),
            ],
        ),
        "<h2>Data quality</h2><ul>",
        f"<li>Rows in this report: {n_photos} (repeats and non-item screens "
        "excluded).</li>",
        q,
        "</ul><p class='muted'>Rules: see flags.py. Severity order: high, "
        "medium, normal; "
        "within a severity, items with the oldest audit come "
        "first.</p></body></html>",
    ]
    return "\n".join(parts), days, flags, t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshots")
    ap.add_argument("--date", required=True)
    ap.add_argument(
        "--delivered-today",
        action="store_true",
        help="treat every item as delivered today (use when you know it)",
    )
    ap.add_argument("--ai", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(a.snapshots, dtype=str)
    quality = None
    for split in ("test", "dev"):
        p = Path(f"results/dpci_{split}.json")
        if p.exists():
            r = json.loads(p.read_text())["v3_with_tcin_recovery"]
            quality = quality or {}
            quality[f"DPCI reading, {split} photos"] = (
                f"{r['correct']}/{r['photos']} correct, "
                f"{r['blank']} left for review, {r['wrong']} wrong"
            )
    llm = None
    if a.ai:
        from shelfcount.ask import ClaudeClient

        llm = ClaudeClient()
    page, _days, fl, t = build(
        df, a.date, True if a.delivered_today else None, llm, quality
    )
    Path("results").mkdir(exist_ok=True)
    Path(f"results/report_{a.date}.html").write_text(page)
    pd.DataFrame([f.row() for f in fl]).to_csv(
        f"results/flags_{a.date}.csv", index=False
    )
    print(json.dumps(t, indent=1))
    print(f"wrote results/report_{a.date}.html and results/flags_{a.date}.csv")
