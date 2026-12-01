"""Vision-assisted field suggestions for the manual review queue.

    ANTHROPIC_API_KEY=... python -m shelfcount.second_reader     # suggest
    python -m shelfcount.second_reader --score ground_truth.csv  # right?

- Only queued fields (missing, suspect, fallback) are sent -> the model
  works where OCR is weakest and cost stays small.
- Input: the photo (upright, longest side 1600 px, JPEG) and the field
  names; the reply is JSON, null for anything it cannot read.
- validate: type, range (fit 0-150, counts 0-999), DPCI format and a
  known department; anything else -> no suggestion.
- A suggestion is stored next to the OCR value, never applied: a person
  confirms it with store.py accept FILE FIELD -> a correction.
- One bad photo or reply is skipped and the batch goes on; 20 s
  timeout, 1 retry.

Cache (optional llm_cache.DiskCache):
- Key: model, prompt version, SHA-256 of the exact image sent, field.
  A re-run sends only fields with no answer yet for that image, and
  skips the call when none are left.
- Kept: values that passed validate, and the model's explicit null
  ("cannot read it"). An implausible or missing answer is asked again.
- Hits are validated again, so a rule added later still applies.
- PROMPT_VERSION hashes the prompt and field help; image settings change
  the image's bytes, which the key already hashes.
- ClaudeVision keeps call, token and time totals (llm_cache.Usage).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from shelfcount import llm_cache, store
from shelfcount.extract_baseline import KNOWN_DEPTS


FIELD_HELP = {
    "dpci": "the item id under the product name, formatted NNN-NN-NNNN",
    "fit": "the blue 'N fit' shelf capacity under the location (sum them if "
    "several)",
    "on_floor": "the number in the 'on the floor' box",
    "on_hand": "the number in the 'on hand' box",
    "in_back": "the number in 'N in back' on the Fill or Take row",
}
DPCI_RE = re.compile(r"^\d{3}-\d{2}-\d{4}$")

SYSTEM = (
    "You read numbers from a photo of a store handheld's Item Info screen. "
    "Reply with one JSON object mapping each requested field to its value, "
    "or null "
    "if you cannot read it with confidence. Never guess."
)
CACHE_FILE = ".cache_reader.jsonl"

# editing the prompt or the field help changes this, which invalidates
# cached answers. the image settings do not need to be in it: they change
# the image's bytes, and the image's hash is in the key.
PROMPT_VERSION = llm_cache.version_of(SYSTEM, FIELD_HELP)


def validate(field, value):
    """Return a clean value, or None if the model response is not plausible."""
    if value is None:
        return None
    if field == "dpci":
        v = str(value).strip()
        return v if DPCI_RE.match(v) and v[:3] in KNOWN_DEPTS else None
    try:
        n = int(str(value).strip())
    except ValueError:
        return None
    return str(n) if 0 <= n <= (150 if field == "fit" else 999) else None


def photo_b64(path: Path, max_side=1600) -> str:
    """Return a photo as base64 JPEG, upright and resized to max_side."""
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


# ----------------------------------------------------------------------
# VISION MODEL TRANSPORT
# ----------------------------------------------------------------------


class ClaudeVision:
    """A thin Anthropic client for reading fields off a photo."""

    def __init__(self, model=None, timeout=20.0):
        """Connect to the API.

        Args:
            model: model name; defaults to READER_MODEL or a capable model.
            timeout: seconds before a call gives up.
        """
        import os

        import anthropic

        self.model = model or os.environ.get(
            "READER_MODEL", "claude-sonnet-5-5"
        )
        self._c = anthropic.Anthropic(timeout=timeout, max_retries=1)
        # newer SDKs build a client with no key and fail on every call
        if not (self._c.api_key or self._c.auth_token):
            raise RuntimeError("no API key: set ANTHROPIC_API_KEY")
        self.usage = llm_cache.Usage()

    def read(self, image_b64: str, fields: list[str]) -> str:
        """Ask the model to read these fields from the photo."""
        ask = "Fields:\n" + "\n".join(
            f"- {f}: {FIELD_HELP[f]}" for f in fields
        )
        start = time.perf_counter()
        msg = self._c.messages.create(
            model=self.model,
            max_tokens=200,
            # thinking counts against max_tokens and would cut the reply off
            thinking={"type": "disabled"},
            system=SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": ask},
                    ],
                }
            ],
        )
        self.usage.add(msg, time.perf_counter() - start)
        return "".join(
            b.text for b in msg.content if getattr(b, "type", "") == "text"
        )


PHOTOS = Path("photos")  # default photo folder


def suggest(
    con, reader, photos=PHOTOS, model_name="vision", cache=None
) -> int:
    """Store the model's suggestion for every queued field.

    Args:
        con: the store's connection.
        reader: a client with `read(image_b64, fields)`.
        photos: the folder the queued files are in.
        model_name: the model's name, saved with each suggestion.
        cache: an optional `llm_cache.DiskCache` of validated answers.

    Returns:
        how many suggestions were saved.
    """
    model = getattr(reader, "model", model_name)
    q = store.queue(con)
    saved = 0
    for file, grp in q.groupby("file"):
        fields = list(grp.field)
        try:
            image = photo_b64(photos / file)
            answers = cached_answers(cache, model, image, fields)
            todo = [f for f in fields if f not in answers]
            if todo:
                raw = reader.read(image, todo)
                got = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
                answers.update(fresh_answers(cache, model, image, todo, got))
        except Exception as e:  # one bad photo never stops the batch
            print(f"skip {file}: {e}")
            continue
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        for f in fields:
            v = answers.get(f)
            con.execute(
                "INSERT OR REPLACE INTO suggestions VALUES (?, ?, ?, ?, ?)",
                [file, f, v, model_name, now],
            )
            saved += v is not None
    return saved


def answer_key(cache, model, image, field):
    """Return the cache key for one field of one exact image."""
    image_hash = hashlib.sha256(image.encode()).hexdigest()
    return cache.key(model, PROMPT_VERSION, image_hash, field)


def cached_answers(cache, model, image, fields) -> dict:
    """Return {field: value} for the fields already answered for an image.

    Each cached value is validated again, so a rule added since it was
    saved still applies.
    """
    if cache is None:
        return {}
    answers = {}
    for f in fields:
        hit = cache.get(answer_key(cache, model, image, f))
        if hit is not None:
            answers[f] = validate(f, hit["value"])
    return answers


def fresh_answers(cache, model, image, fields, got) -> dict:
    """Validate the model's new answers and cache the ones that passed.

    A value that passes is cached, and so is an explicit null (the model
    said it cannot read the field). A missing or implausible answer is
    not, so it is asked again next run.
    """
    answers = {}
    for f in fields:
        v = validate(f, got.get(f))
        answers[f] = v
        passed = v is not None or (f in got and got[f] is None)
        if cache is not None and passed:
            cache.put(answer_key(cache, model, image, f), {"value": v})
    return answers


def score(con, truth: pd.DataFrame) -> dict:
    """Return how often the stored suggestions match the ground truth."""
    t = truth.melt(
        id_vars="file",
        value_vars=list(store.VALUE_FIELDS),
        var_name="field",
        value_name="truth",
    )
    t["truth"] = t["truth"].map(store._clean)
    s = (
        con.execute("SELECT file, field, value FROM suggestions")
        .df()
        .merge(t, on=["file", "field"])
    )
    made = s[s.value.notna()]
    return {
        "queued_fields_sent": len(s),
        "suggestions_made": len(made),
        "suggestions_correct": int((made.value == made.truth).sum()),
        "abstained": int(s.value.isna().sum()),
    }


if __name__ == "__main__":
    con = store.connect()
    if "--score" in sys.argv:
        print(score(con, pd.read_csv(sys.argv[-1], dtype=str)))
    else:
        r, cache = ClaudeVision(), llm_cache.DiskCache(CACHE_FILE)
        print(
            suggest(con, r, model_name=r.model, cache=cache),
            "suggestions saved; review with: python -m shelfcount.store queue",
        )
        print(
            f"{r.usage.summary()}; cached answers used: {cache.hits}",
            file=sys.stderr,
        )
