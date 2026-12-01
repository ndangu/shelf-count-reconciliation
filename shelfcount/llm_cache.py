"""Validated model response caching and API usage accounting.

- DiskCache: JSON lines, one {"key", "value"} per line, appended. Key =
  SHA-256 of (model, prompt version, input) -> a new model or an edited
  prompt never reuses an old answer.
- Callers put only answers that passed their checks; ask.py and
  second_reader.py check every hit again before use.
- Append-only: a crash can lose only the last line, and a half-written
  line is skipped on load. drop() forgets a key in memory; the last line
  for a key wins on load.
- version_of: prompt version = hash of the prompt text -> editing a
  prompt automatically invalidates earlier entries.
- Usage: calls, input and output tokens as the API reports them, and
  seconds per call; summary() gives the median.
- Cache files (.cache_ask.jsonl, .cache_reader.jsonl) are gitignored:
  questions and suggestions can name real items.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field


def version_of(*texts) -> str:
    """Return a short hash of prompt text, used as its version.

    Hash the prompt contents so edits invalidate cached responses
    without a separate version increment.
    """
    return hashlib.sha256(
        json.dumps(texts, sort_keys=True).encode()
    ).hexdigest()[:12]


@dataclass
class Usage:
    """Running totals of API calls: count, tokens and seconds."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: list = field(default_factory=list)

    def add(self, message, seconds: float):
        """Add one call, reading the token counts the API reported."""
        usage = getattr(message, "usage", None)
        self.calls += 1
        self.input_tokens += getattr(usage, "input_tokens", 0) or 0
        self.output_tokens += getattr(usage, "output_tokens", 0) or 0
        self.seconds.append(seconds)

    def summary(self) -> str:
        """Return one line: calls, tokens in and out, and median seconds."""
        ordered = sorted(self.seconds)
        median = ordered[len(ordered) // 2] if ordered else 0.0
        return (
            f"{self.calls} model calls, {self.input_tokens} tokens in, "
            f"{self.output_tokens} out, median {median:.2f} s"
        )


class DiskCache:
    """A JSON-lines cache: one {"key", "value"} per line, appended."""

    def __init__(self, path: str | None = None):
        """Load the cache file, if there is one.

        Args:
            path: a JSON-lines file; None uses an in-memory cache only.
        """
        self.path, self.data = path, {}
        self.hits = self.misses = 0
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        self.data[row["key"]] = row["value"]
                    except (ValueError, KeyError, TypeError):
                        continue  # a half-written last line, or a blank

    @staticmethod
    def key(*parts) -> str:
        """Hash the parts of a request into a cache key."""
        return hashlib.sha256(
            json.dumps(parts, sort_keys=True).encode()
        ).hexdigest()

    def get(self, key):
        """Return the cached value for a key, or None, and count it."""
        value = self.data.get(key)
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    def put(self, key, value):
        """Cache a value and append it to the file."""
        self.data[key] = value
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": value}) + "\n")

    def drop(self, key):
        """Forget a key whose cached value turned out to be unusable.

        The file is not rewritten; the next good answer for the key is
        appended after it, and the last line for a key wins on load. If
        no good answer follows, the old line loads again next time and is
        checked again before use, so it still cannot do harm.
        """
        self.data.pop(key, None)
