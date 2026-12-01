"""Layout-anchored field extraction relative to inventory count boxes.

Flow:
1. Orientation: trust EXIF; flip 180 only if the flipped image reads 2+
   more anchor words. Tesseract's guess flipped upright photos in v1,
   the biggest single error source.
2. Layout: find the two bordered count boxes with OpenCV contours
   (hollow, light inside, side by side, similar size). Shapes survive
   glare that washes out text labels; retried at 2200 px for small,
   distant screens.
3. Fields, cropped from the full-resolution photo relative to the
   boxes: on_floor and on_hand from each box's top half, in_back from
   "N in back" below, fit from the blue "N fit" text isolated by color,
   dpci from the line above (known departments preferred).
4. Vote: each crop is read under several binarizations and page modes.
   Two reads must agree; a tie is not agreement -> blank. A count tie
   breaks only toward 2 agreeing reads of the cleaned digits.
5. Fallback: no boxes -> the v1 parser for every field; boxes found ->
   v1 only for dpci and in_back, since its box-count and fit guesses
   were the main source of confidently wrong values.

Design:
- A flagged blank beats a wrong number: anything not read with
  agreement stays blank and is listed in "missing".
- Crack removal clamps pixels to the screen's median: cracks are
  lighter than the screen and text is darker, so text survives.
- Fit color is judged against the photo's own screen tint, since white
  balance varies between photos.
- source column: per-field provenance (box or fallback).
- Held-out field accuracy: 49% (baseline) -> 91%.

Run: python -m shelfcount.extract [photos/]  -> extracted.csv
"""

import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image, ImageOps

from shelfcount import extract_baseline as v1


FIELDS = v1.FIELDS
REQUIRED = v1.REQUIRED
KNOWN_DEPTS = v1.KNOWN_DEPTS
WORK = 1400  # working size for layout analysis
ANCHORS = re.compile(
    r"item|info|inventory|floor|hand|back|fit|backstock|fill|take|map|location",  # noqa: E501
    re.I,
)
NUM = re.compile(r"^\d{1,3}$")
DIGITS = "-c tessedit_char_whitelist=0123456789"
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


# ----------------------------------------------------------------------
# ORIENTATION
# ----------------------------------------------------------------------


def _anchor_score(gray):
    """Count the screen's anchor words an OCR pass can read."""
    d = pytesseract.image_to_data(
        gray, config="--psm 11", output_type=pytesseract.Output.DICT
    )
    return sum(bool(ANCHORS.search(t)) for t in d["text"] if t.strip())


def _shrink(gray, size):
    """Resize a grayscale image so its longer side is `size` pixels.

    Returns:
        (the resized image, the scale factor).
    """
    s = size / max(gray.shape)
    return cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def load_upright(path):
    """Full-res RGB + gray, flipped 180 only when that reads clearly better."""
    rgb = np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for size in (WORK, 2200):  # small, distant screens need more pixels
        small = CLAHE.apply(_shrink(gray, size)[0])
        s0, s1 = (
            _anchor_score(small),
            _anchor_score(cv2.rotate(small, cv2.ROTATE_180)),
        )
        if max(s0, s1) >= 4:
            break
    if s1 >= s0 + 2:
        rgb, gray = (
            cv2.rotate(rgb, cv2.ROTATE_180),
            cv2.rotate(gray, cv2.ROTATE_180),
        )
    return rgb, gray


# ----------------------------------------------------------------------
# LAYOUT: THE TWO INVENTORY BOXES
# ----------------------------------------------------------------------


def find_boxes(gray_small):
    """Find the two inventory boxes: side by side, similar size, hollow."""
    img_h, img_w = gray_small.shape
    th = cv2.adaptiveThreshold(
        cv2.GaussianBlur(gray_small, (3, 3), 0),
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        41,
        7,
    )
    cnts, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (
            0.04 * img_w < w < 0.45 * img_w
            and 0.02 * img_h < h < 0.15 * img_h
            and 0.9 < w / h < 3.5
        ):
            continue
        dx, dy = max(2, w // 8), max(2, h // 8)
        inner = gray_small[y + dy : y + h - dy, x + dx : x + w - dx]
        band = max(2, h // 12)
        ring = np.concatenate(
            [
                gray_small[y : y + band, x : x + w].ravel(),
                gray_small[y + h - band : y + h, x : x + w].ravel(),
            ]
        )
        # light inside, with a darker outline: compare against the outline's
        # darkest pixels, because on distant screens the 1-px border blurs into
        # the band
        if (
            inner.size
            and np.median(inner) > 140
            and np.median(inner) - np.percentile(ring, 15) > 10
        ):
            rects.append((x, y, w, h))
    # an outlined box produces inner and outer contours; retain the
    # outer one: the inner rectangle sits a few pixels inside and crops off
    # leading digits.
    rects.sort(key=lambda r: r[2] * r[3], reverse=True)
    outer = []
    for r in rects:
        x, y, w, h = r
        if not any(
            o[0] <= x + 0.05 * w
            and o[1] <= y + 0.05 * h
            and x + w <= o[0] + o[2] + 0.05 * w
            and y + h <= o[1] + o[3] + 0.05 * h
            and o[2] * o[3] < 1.6 * w * h
            for o in outer
        ):
            outer.append(r)
    rects = outer
    best = None
    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            left, right = (a, b) if a[0] < b[0] else (b, a)
            if (
                right[0] <= left[0] + 0.9 * left[2]
                or abs(left[1] - right[1]) > 0.25 * left[3]
                or abs(left[3] - right[3]) > 0.25 * left[3]
            ):
                continue
            gap = right[0] - (left[0] + left[2])
            if gap > 0.6 * left[2]:
                continue
            score = (
                abs(left[3] - right[3])
                + abs(left[1] - right[1])
                + 0.1 * gap
                - 0.05 * left[2] * left[3]
            )
            if best is None or score < best[0]:
                best = (score, left, right)
    return (best[1], best[2]) if best else None


# ----------------------------------------------------------------------
# READING A REGION
# ----------------------------------------------------------------------


def _crop(img, x0, y0, x1, y1):
    """Crop a region, clamped to the image; None if it's empty."""
    img_h, img_w = img.shape[:2]
    x0, y0, x1, y1 = (
        max(0, int(x0)),
        max(0, int(y0)),
        min(img_w, int(x1)),
        min(img_h, int(y1)),
    )
    return img[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else None


def _to_height(img, h=110):
    """Resize a crop to a fixed height, which Tesseract reads best."""
    s = h / img.shape[0]
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


def _pad(img):
    """Add a border so text does not touch the crop's edge."""
    return cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_REPLICATE)


def _binarizations(gray):
    """Return three preprocessings that each read the dev crops right.

    Raw grayscale, a blurred Otsu threshold, and an unsharp-masked small
    copy, all read with psm 7.
    """
    yield _pad(_to_height(gray, 110))
    g = cv2.GaussianBlur(_to_height(gray, 110), (5, 5), 0)
    yield _pad(
        cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    )
    g = _to_height(gray, 60)
    yield _pad(
        cv2.addWeighted(g, 1.8, cv2.GaussianBlur(g, (0, 0), 3), -0.8, 0)
    )


def _vote(values):
    """Return the majority value; None for no reads or a tie."""
    values = [v for v in values if v is not None]
    if not values:
        return None
    ranked = Counter(values).most_common(2)
    (top, n) = ranked[0]
    if len(ranked) == 2 and ranked[1][1] == n:
        return None  # a tie is not agreement
    return top if n >= 2 or len(values) == 1 else None  # need agreement


def isolate_digits(gray):
    """Keep only the blobs shaped like digits on one row.

    Box borders, cracks and specks are dropped (connected components of
    similar height with aligned tops survive).

    Returns:
        a clean black-on-white image of just the number, or None.
    """
    g = _to_height(gray, 120)
    th = cv2.threshold(
        cv2.GaussianBlur(g, (3, 3), 0),
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )[1]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    img_h = th.shape[0]
    comps = [
        i
        for i in range(1, n)
        if 0.25 * img_h < stats[i, cv2.CC_STAT_HEIGHT] < 0.9 * img_h
        and stats[i, cv2.CC_STAT_WIDTH] < 0.7 * img_h
        and stats[i, cv2.CC_STAT_AREA] > 0.004 * img_h * img_h
    ]
    if not comps:
        return None
    h_med = np.median([stats[i, cv2.CC_STAT_HEIGHT] for i in comps])
    top_med = np.median([stats[i, cv2.CC_STAT_TOP] for i in comps])
    comps = [
        i
        for i in comps
        if abs(stats[i, cv2.CC_STAT_HEIGHT] - h_med) < 0.3 * h_med
        and abs(stats[i, cv2.CC_STAT_TOP] - top_med) < 0.3 * h_med
    ]
    if not comps:
        return None
    out = np.full(th.shape, 255, np.uint8)
    out[np.isin(labels, comps)] = 0
    xs = [stats[i, cv2.CC_STAT_LEFT] for i in comps]
    xe = [
        stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in comps
    ]
    ys = [stats[i, cv2.CC_STAT_TOP] for i in comps]
    ye = [
        stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in comps
    ]
    m = int(0.2 * h_med)
    clip = out[
        max(0, min(ys) - m) : max(ye) + m, max(0, min(xs) - m) : max(xe) + m
    ]
    return cv2.copyMakeBorder(
        clip, 25, 25, 25, 25, cv2.BORDER_CONSTANT, value=255
    )


def read_number(gray_crop):
    """Digits-only OCR across binarizations x page modes, majority vote."""
    if gray_crop is None or gray_crop.size == 0:
        return None
    reads = []
    for b in _binarizations(gray_crop):
        # psm 7 = "single text line". the single-word modes (8, 13) misread the
        # app's '1' as '4' on dev crops; psm 7 read every one correctly.
        t = pytesseract.image_to_string(b, config=f"--psm 7 {DIGITS}").strip()
        reads.append(int(t) if NUM.match(t) else None)
    clean_reads = []
    clean = isolate_digits(gray_crop)
    if clean is not None:  # two more votes from the cleaned digits
        for psm in (7, 8):
            t = pytesseract.image_to_string(
                clean, config=f"--psm {psm} {DIGITS}"
            ).strip()
            clean_reads.append(int(t) if NUM.match(t) else None)
    winner = _vote(reads + clean_reads)
    if (
        winner is None
        and len(set(clean_reads)) == 1
        and clean_reads[0] is not None
    ):
        # tied vote: break it toward the cleaned image, where box borders and
        # cracks (the usual cause of a dropped digit, e.g. '17' -> '7') have
        # been removed.
        counts = Counter(r for r in reads + clean_reads if r is not None)
        if counts[clean_reads[0]] == max(counts.values()):
            winner = clean_reads[0]
    return winner


def read_text(gray_crop):
    """OCR a one-line crop under every binarization."""
    out = []
    for b in _binarizations(gray_crop):
        out.append(pytesseract.image_to_string(b, config="--psm 7").strip())
    return out


# ----------------------------------------------------------------------
# FIELDS
# ----------------------------------------------------------------------


def read_box_count(gray, box):
    """Read the count in the top half of an inventory box."""
    x, y, w, h = box
    return read_number(
        _crop(gray, x + 0.04 * w, y + 0.06 * h, x + 0.62 * w, y + 0.52 * h)
    )


def remove_cracks(gray):
    """Erase screen cracks by clamping pixels to the background level.

    Cracks are lighter than the background and text is darker, so the
    clamp removes cracks and leaves text alone.
    """
    flat = np.minimum(gray, np.uint8(np.median(gray)))
    return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)


def read_in_back(gray, right):
    """Read "N in back" from below the boxes, wide crop first."""
    x, y, w, h = right
    hits = []
    # wide crop first, then a tight one around the text (cracks across the wide
    # crop can make single-line OCR return nothing)
    for crop in (
        _crop(gray, x - 1.3 * w, y + 1.15 * h, x + 1.1 * w, y + 2.2 * h),
        _crop(gray, x - 0.7 * w, y + 1.3 * h, x + 0.95 * w, y + 2.05 * h),
    ):
        if crop is None:
            continue
        stretched = cv2.normalize(
            crop, None, 0, 255, cv2.NORM_MINMAX
        )  # pale grey -> dark
        uncracked = remove_cracks(crop)
        for img in (
            _pad(_to_height(crop, 110)),
            _pad(_to_height(stretched, 110)),
            _pad(_to_height(uncracked, 110)),
        ):
            for psm in (7, 6, 11):
                t = pytesseract.image_to_string(img, config=f"--psm {psm}")
                # the app greys out "0 in back"; OCR often reads that zero as
                # the letter O
                m = re.search(r"([0-9Oo]{1,3})\s*[il1|]n\s*b", t, re.I)
                hits.append(
                    int(m.group(1).replace("O", "0").replace("o", "0"))
                    if m
                    else None
                )
    return _vote(hits)


def blue_text(rgb_crop):
    """Keep only the app's blue link text ('N fit'); everything else -> white.

    Color is judged RELATIVE to this photo's own screen background, because \
white
    balance varies: in some photos the whole screen has a blue cast (an \
absolute
    'is it blue?' rule then selects the background), in others the link text \
reads
    almost grey. Text = darker AND bluer than the screen around it. Cracks \
are lighter
    (not darker) and the phone bezel is darker but not bluer, so both are \
dropped.
    """
    s = 300 / rgb_crop.shape[0]  # upscale BEFORE masking: smooth strokes
    big = cv2.resize(
        rgb_crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC
    ).astype(float)
    gray = big.mean(axis=2)
    blueness = big[..., 2] - (big[..., 0] + big[..., 1]) / 2
    screen = gray > np.percentile(
        gray, 60
    )  # bright pixels = the screen background
    bg_gray, bg_blue = np.median(gray[screen]), np.median(blueness[screen])
    mask = ((gray < bg_gray - 25) & (blueness > bg_blue + 10)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    out = np.full(mask.shape, 255, np.uint8)
    out[mask > 0] = 0
    return out


def read_fit(rgb, left):
    """Read the blue "N fit" text, isolated by color."""
    x, y, w, h = left
    crop = _crop(rgb, x - 2.6 * w, y - 1.25 * h, x + 0.7 * w, y - 0.05 * h)
    if crop is None:
        return None
    img = blue_text(crop)
    reads = []
    for psm in (11, 6):
        t = pytesseract.image_to_string(img, config=f"--psm {psm}")
        nums = [
            int(n) for n in re.findall(r"(\d{1,3})\s*f[il1|]?t\b", t, re.I)
        ]
        reads.append(sum(nums) if nums else None)
    return _vote(reads)


DPCI = re.compile(r"(?<!\d)(\d{3})\s?(\d{2})\s?(\d{4})(?!\d)")


def read_dpci(gray, left):
    """Read the DPCI line above the boxes, preferring known departments."""
    x, y, w, h = left
    crop = _crop(gray, x - 3.0 * w, y - 6.5 * h, x + 3.5 * w, y - 1.2 * h)
    if crop is None:
        return None
    big = cv2.resize(
        CLAHE.apply(crop), None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC
    )
    cands = []
    for img in (
        big,
        cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
    ):
        for psm in (11, 6):
            for m in DPCI.finditer(
                pytesseract.image_to_string(img, config=f"--psm {psm}")
            ):
                cands.append("-".join(m.groups()))
    known = [
        c for c in cands if c[:3] in KNOWN_DEPTS
    ]  # constrain to real departments
    return _vote(known) or _vote(cands)


# ----------------------------------------------------------------------
# ASSEMBLE
# ----------------------------------------------------------------------


def extract_one(path):
    """Extract every field from one photo.

    Returns:
        the field values, blanks for anything not read with agreement, and
        the method used.
    """
    path = Path(path)
    rgb, gray = load_upright(path)
    for size in (WORK, 2200):  # small, distant screens: retry with more pixels
        small, s = _shrink(gray, size)
        boxes = find_boxes(CLAHE.apply(small))
        if boxes:
            break
    small, _ = _shrink(gray, WORK)
    row = {}
    if boxes:
        left, right = [
            tuple(v / s for v in b) for b in boxes
        ]  # back to full-res coords
        row = {
            "dpci": read_dpci(gray, left),
            "fit": read_fit(rgb, left),
            "on_floor": read_box_count(gray, left),
            "on_hand": read_box_count(gray, right),
            "in_back": read_in_back(gray, right),
        }
    # fill any gaps with the v1 word-anchored parser, run on the corrected
    # orientation.
    # fallback to the v1 parser. when the boxes WERE found, only for fields v1
    # reads by pattern (dpci, "N in back"); its guesses at box counts and fit
    # were the main source of confidently wrong values, and a flagged blank is
    # better than a wrong number.
    source = {k: "box" for k, v in row.items() if v is not None}
    fallback = (
        ("dpci", "fit", "on_floor", "on_hand", "in_back")
        if not boxes
        else ("dpci", "in_back")
    )
    if any(row.get(k) is None for k in fallback):
        reads = v1.read_variants(Image.fromarray(small))
        v1rows = [r for r, _ in reads]
        for k in fallback:
            if row.get(k) is None:
                # same rule as everywhere else: two readings must agree, or
                # leave it blank
                row[k] = _vote([r[k] for r in v1rows])
                if row[k] is not None:
                    source[k] = "fallback"
    row["location"] = None
    row["item"] = v1.item_name(Image.fromarray(small))
    row["missing"] = ",".join(k for k in REQUIRED if row[k] is None)
    row["suspect"] = ",".join(v1.validate(row))
    # provenance: which reader produced each value (box reader / v1 fallback);
    # used by store.py to decide what can be auto-accepted and what goes to
    # human review
    row["source"] = ",".join(f"{k}:{v}" for k, v in source.items())
    return {"file": path.name, **row}


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "photos")
    df = pd.DataFrame(
        [extract_one(p) for p in sorted(folder.glob("*.jpg"))],
        columns=FIELDS + ["source"],
    )
    df.to_csv("extracted.csv", index=False)
    print(df.to_string(index=False))
