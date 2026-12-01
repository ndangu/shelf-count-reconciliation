"""Original Item Info word-box reader retained for comparison.

- Flow: Tesseract orientation guess -> 3 preprocessing variants (and the
  same 3 flipped 180) -> word boxes -> fields by position and regex.
- No voting: the first variant that reads all 4 required fields wins,
  else the one that read the most.
- Unread fields -> "missing"; implausible ones (fit over 150, an unknown
  department) -> "suspect", for review.
- extract_baseline.py is the same approach with a vote per field.

Run: python -m shelfcount.extract_v1 [photos/]  -> extracted.csv
"""

import re
import sys
from pathlib import Path

import pandas as pd
import pytesseract
from PIL import Image, ImageFilter, ImageOps


FIELDS = [
    "file",
    "item",
    "dpci",
    "location",
    "fit",
    "on_floor",
    "on_hand",
    "in_back",
    "missing",
    "suspect",
]
REQUIRED = ("dpci", "fit", "on_floor", "on_hand")
KNOWN_DEPTS = {
    "055",
    "210",
    "231",
    "284",
    "288",
}  # departments seen in this audit

DPCI_RE = re.compile(r"(?<!\d)(\d{3})\s?(\d{2})\s?(\d{4})(?!\d)")
LOC_RE = re.compile(r"\b(B\d{2})\s*\((\d{1,2})\)")
BACK_RE = re.compile(r"\b(\d{1,4})\s*in\s*back", re.I)
NUM_RE = re.compile(r"^\d{1,4}$")


def fix_orientation(img):
    """Rotate with Tesseract's orientation detection (upside-down photos)."""
    try:
        angle = int(
            re.search(r"Rotate: (\d+)", pytesseract.image_to_osd(img)).group(1)
        )
        if angle:
            img = img.rotate(-angle, expand=True)
    except (pytesseract.TesseractError, AttributeError):
        pass
    return img


def variants(img):
    """Return a few preprocessing variants; glare and cracks differ."""
    g = ImageOps.exif_transpose(img).convert("L")
    if g.width < 1500:
        g = g.resize((g.width * 2, g.height * 2))
    yield ImageOps.autocontrast(g)
    yield g.filter(ImageFilter.SHARPEN)
    yield ImageOps.autocontrast(g).point(lambda p: 255 if p > 150 else 0)


def words(img):
    """OCR an image into words with their boxes."""
    d = pytesseract.image_to_data(
        img, config="--psm 11", output_type=pytesseract.Output.DICT
    )
    return [
        {
            "t": t.strip(),
            "x": d["left"][i],
            "y": d["top"][i],
            "w": d["width"][i],
            "h": d["height"][i],
        }
        for i, t in enumerate(d["text"])
        if t.strip()
    ]


def number_above(ws, label):
    """The count sits directly above its label ('7' over 'on the floor')."""
    for lab in [w for w in ws if w["t"].lower().startswith(label)]:
        # the label's box starts after 'on the', so look left of it too
        cands = [
            w
            for w in ws
            if NUM_RE.match(w["t"])
            and 0 < lab["y"] - w["y"] < 4 * lab["h"]
            and lab["x"] - 6 * lab["h"] < w["x"] < lab["x"] + lab["w"]
        ]
        if cands:
            return int(min(cands, key=lambda w: lab["y"] - w["y"])["t"])
    return None


def fit_total(ws):
    """'15 fit' per location; items stocked in several locations get summed."""
    total, found = 0, False
    for i, w in enumerate(ws):
        if (
            w["t"].lower().startswith("fit")
            and i
            and NUM_RE.match(ws[i - 1]["t"])
        ):
            prev = ws[i - 1]
            if abs(prev["y"] - w["y"]) < w["h"]:
                total += int(prev["t"])
                found = True
    return total if found else None


def parse(ws, text):
    """Pull each field out of the OCR words by position and pattern."""
    dpci = DPCI_RE.search(text)
    loc = LOC_RE.search(text)
    back = BACK_RE.search(text)
    return {
        "dpci": "-".join(dpci.groups()) if dpci else None,
        "location": f"{loc.group(1)}({loc.group(2)})" if loc else None,
        "fit": fit_total(ws),
        "on_floor": number_above(ws, "floor"),
        "on_hand": number_above(ws, "hand"),
        "in_back": int(back.group(1)) if back else None,
    }


def item_name(img):
    """Return the item's name: the first line that is not screen chrome."""
    raw = pytesseract.image_to_string(img).splitlines()
    lines = [line.strip() for line in raw]
    chrome = ("item info", "zebra", " pm", "map", "location", "$")
    keep = [
        line
        for line in lines
        if len(line) > 15
        and sum(c.isalpha() for c in line) > 10
        and not any(c in line.lower() for c in chrome)
    ]
    return keep[0] if keep else None


def validate(row):
    """Flag values OCR likely misread, for human review."""
    flags = []
    if row["fit"] is not None and row["fit"] > 150:
        flags.append("fit")  # e.g. a screen crack read as a leading digit
    if row["dpci"] and row["dpci"][:3] not in KNOWN_DEPTS:
        flags.append("dpci")
    return flags


def extract_one(path):
    """Extract the fields from one photo, trying it flipped if needed."""
    base = fix_orientation(Image.open(path))
    best, best_img = None, None
    # if orientation detection fails on a glare-heavy photo, also try it
    # flipped
    candidates = list(variants(base)) + list(
        variants(base.rotate(180, expand=True))
    )
    for img in candidates:
        ws = words(img)
        row = parse(ws, " ".join(w["t"] for w in ws))
        score = sum(row[k] is not None for k in REQUIRED)
        if best is None or score > best[0]:
            best, best_img = (score, row), img
        if score == len(REQUIRED):
            break
    row = best[1]
    row["item"] = item_name(best_img)
    row["missing"] = ",".join(k for k in REQUIRED if row[k] is None)
    row["suspect"] = ",".join(validate(row))
    return {"file": path.name, **row}


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "photos")
    df = pd.DataFrame(
        [extract_one(p) for p in sorted(folder.glob("*.jpg"))], columns=FIELDS
    )
    df.to_csv("extracted.csv", index=False)
    print(df.to_string(index=False))
