"""Baseline v1 OCR reader with word-box voting across variants.

1. Orientation from Tesseract's guess; re-read flipped 180 only when no
   variant finds 2 of the 4 required fields.
2. 3 preprocessing variants -> word boxes -> fields by position and
   regex.
3. Counts also read from a digit-only crop above their label: on_floor
   trusts the crop first, on_hand the word boxes first.
4. Majority vote per field across variants (no tie rule yet).

- Unread fields -> "missing"; implausible ones (fit over 150, an unknown
  department) -> "suspect". Left blank and flagged, never guessed.
- Frozen as the baseline: every later reader is scored against it.

Run: python -m shelfcount.extract_baseline [photos/]  -> extracted.csv
"""

import re
import sys
from collections import Counter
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


# how far left of the label word the count box starts, in label-heights:
# "on the floor" -> the count sits above "on", ~6 heights left of "floor".
BOX_LEFT = {"floor": 7, "hand": 5.5}


def read_count_box(img, ws, label):
    """Crop the region above the label and OCR it as a single line of digits.

    Reading a small crop with a digit whitelist avoids the glare, cracks and
    neighbouring text that confuse full-screen OCR.
    """
    for lab in [w for w in ws if w["t"].lower().startswith(label)]:
        h = lab["h"]
        box = (
            max(0, int(lab["x"] - BOX_LEFT[label] * h)),
            max(0, int(lab["y"] - 3.2 * h)),
            int(lab["x"] + lab["w"]),
            int(lab["y"] - 0.15 * h),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        crop = ImageOps.autocontrast(
            img.crop(box).resize(
                ((box[2] - box[0]) * 2, (box[3] - box[1]) * 2)
            )
        )
        for psm in (7, 8):
            txt = pytesseract.image_to_string(
                crop,
                config=f"--psm {psm} -c tessedit_char_whitelist=0123456789",
            ).strip()
            if NUM_RE.match(txt):
                return int(txt)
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


def first_found(*vals):
    """Return the first value that is not None."""
    return next((v for v in vals if v is not None), None)


def parse(ws, text, img=None):
    """Pull each field out of the OCR words by position and pattern."""
    dpci = DPCI_RE.search(text)
    loc = LOC_RE.search(text)
    back = BACK_RE.search(text)
    return {
        "dpci": "-".join(dpci.groups()) if dpci else None,
        "location": f"{loc.group(1)}({loc.group(2)})" if loc else None,
        "fit": fit_total(ws),
        "on_floor": first_found(
            read_count_box(img, ws, "floor") if img else None,
            number_above(ws, "floor"),
        ),
        # on-hand: the word-box read is more reliable here, so the crop is only
        # a fallback
        "on_hand": first_found(
            number_above(ws, "hand"),
            read_count_box(img, ws, "hand") if img else None,
        ),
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


def vote(rows, field):
    """Return the majority value for a field across preprocessing variants.

    A value read the same way from several differently processed images is
    far more likely to be right.
    """
    vals = [r[field] for r in rows if r[field] is not None]
    return Counter(vals).most_common(1)[0][0] if vals else None


def read_variants(img):
    """OCR every preprocessed variant and parse each one."""
    out = []
    for v in variants(img):
        ws = words(v)
        out.append((parse(ws, " ".join(w["t"] for w in ws), v), v))
    return out


def extract_one(path):
    """Extract the fields from one photo, trying it flipped if needed."""
    base = fix_orientation(Image.open(path))
    reads = read_variants(base)
    # if orientation detection failed on a glare-heavy photo, also try it
    # flipped
    if max(sum(r[k] is not None for k in REQUIRED) for r, _ in reads) < 2:
        reads += read_variants(base.rotate(180, expand=True))
    rows = [r for r, _ in reads]
    row = {f: vote(rows, f) for f in rows[0]}
    best_img = max(
        reads, key=lambda rv: sum(rv[0][k] is not None for k in REQUIRED)
    )[1]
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
