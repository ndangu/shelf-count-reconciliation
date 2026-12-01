"""Layout reader tests on synthetic screens using Tesseract.

- Voting: disagreement and a 2-2 tie both give a blank, not a guess.
- Cleanup: box borders dropped from digit crops, cracks erased, blue
  text judged against a tinted screen.
- Detection: the two count boxes found left to right; digits read
  through a box border.
"""

import cv2
import numpy as np
import pytest

from shelfcount.extract import (
    _vote,
    blue_text,
    find_boxes,
    isolate_digits,
    read_number,
    remove_cracks,
)


def canvas(h, w, value=200):
    return np.full((h, w), value, np.uint8)


def digits(text, h=90, w=160, value=200, ink=40):
    img = canvas(h, w, value)
    cv2.putText(
        img, text, (15, 68), cv2.FONT_HERSHEY_SIMPLEX, 2.0, ink, 6, cv2.LINE_AA
    )
    return img


# ----------------------------------------------------------------------
# VOTING
# ----------------------------------------------------------------------


def test_vote_needs_agreement():
    assert _vote([17, 17, 7]) == 17
    assert (
        _vote([17, 7, None]) is None
    )  # two reads disagree -> blank, not a guess
    assert _vote([5]) == 5  # a single read is all we have
    assert _vote([None, None]) is None


def test_vote_tie_is_not_agreement():
    # the bug this guards: counter.most_common broke a 2-2 tie by insertion
    # order, so '7' beat '17' just because the raw reads came first
    assert _vote([7, 7, 17, 17]) is None


# ----------------------------------------------------------------------
# IMAGE CLEANUP
# ----------------------------------------------------------------------


def test_isolate_digits_drops_box_border():
    img = digits("17")
    cv2.line(img, (0, 3), (159, 3), 90, 3)  # box outline across the top
    cv2.line(img, (2, 0), (2, 89), 90, 3)  # ...and down the side
    clean = isolate_digits(img)
    assert clean is not None
    n, *_ = cv2.connectedComponentsWithStats(255 - clean, 8)
    assert n - 1 == 2  # exactly the two digits survive


def test_remove_cracks_erases_light_streaks_keeps_dark_text():
    img = digits("0", value=150, ink=90)
    cv2.line(img, (0, 40), (159, 30), 235, 2)  # crack: lighter than the screen
    out = remove_cracks(img)
    assert (
        out[img == 235].min() == out[img == 150].min()
    )  # crack now looks like background
    assert out[img == 90].max() < 50  # text stretched to near-black


def test_blue_text_is_relative_to_screen_tint():
    # whole screen has a blue cast; the link text is darker AND bluer than it;
    # a crack is lighter, the phone bezel is darker but grey
    rgb = np.zeros((60, 200, 3), np.uint8)
    rgb[:] = (170, 180, 215)  # bluish screen (R, G, B)
    rgb[20:40, 30:80] = (60, 80, 160)  # blue text block
    rgb[45:47, :] = (240, 245, 250)  # crack
    rgb[:, 180:] = (40, 40, 40)  # bezel
    noise = np.random.default_rng(0).integers(
        -3, 4, rgb.shape
    )  # real photos are never flat
    rgb = np.clip(rgb.astype(int) + noise, 0, 255).astype(np.uint8)
    m = blue_text(rgb)
    s = m.shape[0] / 60
    assert (
        m[int(25 * s) : int(35 * s), int(40 * s) : int(70 * s)] == 0
    ).mean() > 0.95  # text kept
    assert (
        m[int(5 * s) : int(15 * s), int(100 * s) : int(170 * s)] == 255
    ).all()  # screen dropped
    assert (m[:, int(185 * s) :] == 255).all()  # bezel dropped


# ----------------------------------------------------------------------
# DETECTION AND READING
# ----------------------------------------------------------------------


def test_find_boxes_returns_the_two_count_boxes_left_to_right():
    img = canvas(800, 600, 225)
    for x0 in (120, 330):
        cv2.rectangle(
            img, (x0, 400), (x0 + 150, 480), 120, 3
        )  # hollow, light inside
    cv2.rectangle(
        img, (40, 100), (90, 140), 30, -1
    )  # solid dark logo: not a box
    boxes = find_boxes(img)
    assert boxes is not None and len(boxes) == 2
    (lx, ly, lw, lh), (rx, *_) = boxes
    assert abs(lx - 120) < 10 and abs(ly - 400) < 10 and lx < rx


@pytest.mark.parametrize("text", ["7", "17", "32", "104"])
def test_read_number_reads_digits_inside_a_box_corner(text):
    img = digits(text, w=60 + 45 * len(text))
    cv2.line(img, (0, 2), (img.shape[1] - 1, 2), 100, 3)
    assert read_number(img) == int(text)
