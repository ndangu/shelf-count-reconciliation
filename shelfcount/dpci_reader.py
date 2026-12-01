"""Handheld screen classification and item identifier extraction.

- Screens: Item Info, Item Inventory (history), Inventory Breakout,
  Salesfloor Quantity, Backroom Info. The v2 reader knew only Item Info.
- The DPCI is the join key for every screen and snapshot of an item ->
  a wrong one corrupts everything joined to it, so a blank beats a guess.

Flow:
1. Locate: a sparse OCR pass finds lines shaped like the ID (3-2-4
   digits, or the 8-digit TCIN), over up to 4 size and preprocessing
   attempts; the highest candidate on the screen wins.
2. Re-read only that line: 6 variants x 2 page modes, then vote. Two
   reads must agree; a tie is not agreement.
3. Department rule: the first 3 digits must be in KNOWN_DEPTS. Anything
   else is a misread -> blank plus a review reason, never a last resort.
4. recover_from_batch: a photo with no DPCI but a clean TCIN takes the
   DPCI from another photo that read both with agreement, only when no
   other DPCI conflicts -> dpci_source="tcin_match", kept visible.

- Also reads the status-bar time and, on history screens, the Audit and
  Delivery rows (date, days ago).
- Frozen after dev tuning, then scored once on held-out photos: 39% ->
  86%, 0 confidently wrong (results/dpci_test.json).
"""

from __future__ import annotations

import re
from collections import Counter

import cv2
import pytesseract

from shelfcount import extract


# departments seen in confirmed labels: food & beverage (210, 216, 284) plus
# the
# 055/231/288 items in the first photo set. configurable; misreads fall outside
# it.
KNOWN_DEPTS = {"055", "210", "216", "231", "284", "288"}

ID_LINE = re.compile(
    r"(?<!\d)(\d{3})\s?[-.]?\s?(\d{2})\s?[-.]?\s?(\d{4})(?!\d)(?:\D{0,4}?(\d{8})(?!\d))?"  # noqa: E501
)
TCIN = re.compile(r"(?<!\d)(\d{8})(?!\d)")
TIME = re.compile(r"\b(1[0-2]|0?[1-9])[:.](\d{2})\s*([AP])M\b", re.I)
MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
HIST_ROW = re.compile(
    rf"\b(Audit|Delivery|Pull|Sold)\b\D{{0,6}}({MONTHS})\.?\s*(\d{{1,2}})\b.*?(\d{{1,3}})\s*$",  # noqa: E501
    re.I,
)
SCREENS = [
    ("breakout", re.compile(r"breakout|salesfloor\b", re.I)),
    (
        "history",
        re.compile(
            r"inventory\s*history|item\s*inventory|on\s*the\s*way", re.I
        ),
    ),
    ("count", re.compile(r"how\s*many|salesfloor\s*quantity|update", re.I)),
    (
        "backroom",
        re.compile(r"backroom\s*info|item\(?s\)?\s*in\s*location", re.I),
    ),
    (
        "info",
        re.compile(r"item\s*info|fill\s*or\s*take|find\s*elsewhere", re.I),
    ),
]


def _vote(values):
    """Return the majority value and its count; a tie returns (None, 0)."""
    values = [v for v in values if v]
    if not values:
        return None, 0
    ranked = Counter(values).most_common(2)
    top, n = ranked[0]
    if len(ranked) == 2 and ranked[1][1] == n:
        return None, n  # a tie is not agreement
    return (top, n) if n >= 2 else (None, n)


def _words(img, psm=11):
    """OCR an image into words with their boxes and line numbers."""
    d = pytesseract.image_to_data(
        img, config=f"--psm {psm}", output_type=pytesseract.Output.DICT
    )
    out = []
    for i, t in enumerate(d["text"]):
        if t.strip():
            out.append(
                {
                    "t": t.strip(),
                    "x": d["left"][i],
                    "y": d["top"][i],
                    "w": d["width"][i],
                    "h": d["height"][i],
                    "line": (
                        d["block_num"][i],
                        d["par_num"][i],
                        d["line_num"][i],
                    ),
                }
            )
    return out


def _lines(words):
    """Group OCR words into lines of text, top to bottom."""
    by = {}
    for w in words:
        by.setdefault(w["line"], []).append(w)
    out = []
    for ws in by.values():
        ws.sort(key=lambda w: w["x"])
        x0, y0 = min(w["x"] for w in ws), min(w["y"] for w in ws)
        x1, y1 = (
            max(w["x"] + w["w"] for w in ws),
            max(w["y"] + w["h"] for w in ws),
        )
        out.append(
            {"text": " ".join(w["t"] for w in ws), "box": (x0, y0, x1, y1)}
        )
    return out


def _looks_like_id(text):
    """Return whether a line of text looks like the DPCI or TCIN line."""
    digits = re.sub(r"\D", "", text)
    return bool(ID_LINE.search(text) or TCIN.search(text)) or (
        len(digits) >= 9 and re.search(r"\d{3}\s+\d{2}", text)
    )


def locate(gray):
    """Find the ID line.

    Returns (box in full-res coords, page lines, scale) or (None, lines, s).
    """
    best = (None, [], 1.0)
    attempts = [
        (1800, "clahe"),
        (2600, "clahe"),
        (1800, "clamp"),
        (2600, "otsu"),
    ]
    for size, prep in attempts:
        small, s = extract._shrink(gray, size)
        if prep == "clahe":
            img = extract.CLAHE.apply(small)
        elif prep == "clamp":  # glare and cracks are lighter than the screen
            img = extract.remove_cracks(small)
        else:
            img = cv2.threshold(
                extract.CLAHE.apply(small),
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )[1]
        lines = _lines(_words(img))
        cands = [ln for ln in lines if _looks_like_id(ln["text"])]
        if not best[1]:
            best = (None, lines, s)
        if cands:
            # the ID line sits near the top of the screen: prefer the highest
            # candidate that contains a 3-2-4 pattern, else the highest with a
            # TCIN
            strong = [c for c in cands if ID_LINE.search(c["text"])] or cands
            c = min(strong, key=lambda c: c["box"][1])
            x0, y0, x1, y1 = (v / s for v in c["box"])
            return (x0, y0, x1, y1), lines, s
    return best


def read_line(gray, box):
    """Re-read only the ID line, several ways, and vote on DPCI and TCIN."""
    x0, y0, x1, y1 = box
    h = y1 - y0
    # the found words may be only the TCIN half when glare hides the DPCI:
    # reach left
    crop = extract._crop(
        gray, x0 - 6.0 * h, y0 - 0.6 * h, x1 + 3.0 * h, y1 + 0.6 * h
    )
    if crop is None:
        return {"dpcis": [], "tcins": []}, []
    crop = cv2.resize(
        crop,
        None,
        fx=60 / max(h, 1),
        fy=60 / max(h, 1),
        interpolation=cv2.INTER_CUBIC,
    )
    clamped = extract.remove_cracks(crop)  # flattens glare streaks and cracks
    crop = extract.CLAHE.apply(crop)
    blur = cv2.GaussianBlur(crop, (0, 0), 1.2)
    variants = [
        crop,
        cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
        cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
        cv2.addWeighted(crop, 1.8, blur, -0.8, 0),
        clamped,
        cv2.threshold(clamped, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
    ]
    dpcis, tcins, raw = [], [], []
    for img in variants:
        for psm in (7, 6):
            t = pytesseract.image_to_string(
                extract._pad(img), config=f"--psm {psm}"
            ).strip()
            raw.append(t)
            for m in ID_LINE.finditer(t):
                dpcis.append("-".join(m.groups()[:3]))
                if m.group(4):
                    tcins.append(m.group(4))
            if not any(m.group(4) for m in ID_LINE.finditer(t)):
                tcins += TCIN.findall(t)
    return {"dpcis": dpcis, "tcins": tcins}, raw


def screen_type(text):
    """Return which handheld screen the text came from, or None."""
    for name, rx in SCREENS:
        if rx.search(text):
            return name
    return None


def screen_time(lines):
    """Status-bar time: the topmost h:mm AM/PM on the page."""
    hits = [
        (ln["box"][1], m)
        for ln in lines
        for m in [TIME.search(ln["text"])]
        if m
    ]
    if not hits:
        return None
    _, m = min(hits, key=lambda t: t[0])
    hh = int(m.group(1)) % 12 + (12 if m.group(3).upper() == "P" else 0)
    return f"{hh:02d}:{m.group(2)}"


def history_rows(gray):
    """Read the Audit and Delivery rows from a history screen.

    Read in block mode (psm 6), so each table row stays on one line.

    Returns:
        like {"audit_days": 100, "audit_date": "01-21", ...}.
    """
    small, _ = extract._shrink(gray, 1800)
    text = pytesseract.image_to_string(
        extract.CLAHE.apply(small), config="--psm 6"
    )
    out = {}
    for line in text.splitlines():
        m = HIST_ROW.search(line)
        if not m:
            continue
        kind, mon, day, ago = (
            m.group(1).lower(),
            m.group(2).title(),
            int(m.group(3)),
            int(m.group(4)),
        )
        mm = MONTHS.split("|").index(mon) + 1
        if (
            kind in ("audit", "delivery")
            and f"{kind}_date" not in out
            and 1 <= day <= 31
        ):
            out[f"{kind}_date"] = f"{mm:02d}-{day:02d}"
            out[f"{kind}_days"] = ago
    return out


def read_photo(path, with_history=True):
    """Everything this module reads from one photo, with provenance."""
    rgb, gray = extract.load_upright(path)
    box, lines, _ = locate(gray)
    page = " ".join(ln["text"] for ln in lines)
    row = {
        "screen": screen_type(page),
        "time": screen_time(lines),
        "dpci": None,
        "tcin": None,
        "dpci_source": None,
        "review": "",
    }
    reasons = []
    if box is None:
        reasons.append("id line not found")
    else:
        got, _ = read_line(gray, box)
        known = [d for d in got["dpcis"] if d[:3] in KNOWN_DEPTS]
        unknown = [d for d in got["dpcis"] if d[:3] not in KNOWN_DEPTS]
        dpci, _ = _vote(known)
        tcin, _ = _vote(got["tcins"])
        row["tcin"] = tcin
        if dpci:
            row["dpci"], row["dpci_source"] = dpci, "read"
        elif unknown and not known:
            reasons.append(
                "department not recognized "
                f"({sorted(set(d[:3] for d in unknown))})"
            )
        else:
            reasons.append("reads disagree")
    if with_history and row["screen"] == "history":
        row.update(history_rows(gray))
    row["review"] = "; ".join(reasons)
    return row


def recover_from_batch(rows):
    """Fill a missing DPCI from another photo with the same TCIN.

    Only from a photo that read both the DPCI and the TCIN with agreement;
    conflicting pairs are never used.
    """
    pairs = {}
    for r in rows:
        if r.get("dpci_source") == "read" and r.get("tcin"):
            pairs.setdefault(r["tcin"], set()).add(r["dpci"])
    for r in rows:
        if r.get("dpci") or not r.get("tcin"):
            continue
        found = pairs.get(r["tcin"], set())
        if len(found) == 1:
            r["dpci"], r["dpci_source"] = next(iter(found)), "tcin_match"
            r["review"] = (
                r.get("review", "")
                + "; filled from a photo with the same TCIN"
            ).strip("; ")
    return rows
