"""Offline cache replay using synthetic inventory and fake models.

    python -m evals.eval_cache

- No API key, no store data: fake models count calls, inventory rows
  are generated.
- ask: the 20 questions of ask_eval.jsonl cold, warm, after new counts,
  then after a new column; counts calls and answers that changed.
- Second reader: a synthetic review queue cold, warm, then after one
  photo is retaken; counts calls and fields sent.
- Also times what a hit still costs locally (median ms).
- Not real-model numbers: a fake answers instantly, so the time a hit
  saves on a real model is not measured.
"""

import json
import random
import statistics
import tempfile
import time
from pathlib import Path

from shelfcount import ask, llm_cache, second_reader, store


def made_up_rows(n=12, seed=7):
    """Return extractor rows for n synthetic items, some needing review."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        fit = rng.randint(4, 12)
        rows.append(
            {
                "file": f"photo_{i:02d}.jpg",
                "item": f"Item {i:02d}",
                "dpci": f"{rng.choice(['284', '288'])}-00-{1000 + i}",
                "fit": str(fit),
                "on_floor": str(rng.randint(0, fit)),
                "on_hand": str(rng.randint(10, 60)),
                "in_back": None if i % 4 == 0 else str(2 * i),  # no ties
                "suspect": "dpci" if i % 5 == 0 else "",
                "source": "",
            }
        )
    return rows


class GoldSQL:
    """A fake model that answers each eval question with its gold SQL."""

    model = "fake-sql"

    def __init__(self, items):
        """Map each question to its gold SQL."""
        self.gold = {it["question"]: it["gold_sql"] for it in items}
        self.calls = 0

    def complete(self, system, user, max_tokens=400):
        """Return the gold SQL for the question and count the call."""
        self.calls += 1
        return self.gold[user.split("\n\n")[0]]


class FakeVision:
    """A fake reader that gives a plausible value for every field."""

    model = "fake-vision"

    def __init__(self):
        """Initialize the fake reader with zero recorded calls."""
        self.calls, self.fields_sent = 0, 0

    def read(self, image_b64, fields):
        """Answer every field and count the call and the fields sent."""
        self.calls += 1
        self.fields_sent += len(fields)
        return json.dumps(
            {f: "284-00-1000" if f == "dpci" else "5" for f in fields}
        )


def replay_ask(con, items, llm, cache):
    """Ask every eval question; return (model calls, rows per question)."""
    before, results = llm.calls, []
    for it in items:
        _sql, df = ask.ask(it["question"], ask.sandbox(con), llm, cache)
        results.append(sorted(map(tuple, df.astype(str).values.tolist())))
    return llm.calls - before, results


def median_ms(fn, repeat=50):
    """Return the median wall time of fn() in milliseconds."""
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def measure_ask():
    """Replay ask_eval.jsonl cold, warm, on new data, then a new schema."""
    items = [json.loads(line) for line in open("evals/data/ask_eval.jsonl")]
    con = store.connect(":memory:")
    rows = made_up_rows()
    store.ingest(con, rows)
    llm, cache = GoldSQL(items), llm_cache.DiskCache()

    cold, first = replay_ask(con, items, llm, cache)
    warm, _ = replay_ask(con, items, llm, cache)
    store.ingest(
        con, [{**r, "on_hand": "1", "in_back": "40"} for r in rows[:3]]
    )
    new_data, second = replay_ask(con, items, llm, cache)
    changed = sum(a != b for a, b in zip(first, second, strict=True))

    box = ask.sandbox(con)
    box.execute("ALTER TABLE items ADD COLUMN aisle VARCHAR")
    schema_calls = 0
    for it in items:
        before = llm.calls
        ask.ask(it["question"], box, llm, cache)
        schema_calls += llm.calls - before

    box = ask.sandbox(con)
    question = items[2]["question"]
    hit_ms = median_ms(lambda: ask.ask(question, box, llm, cache))
    key_ms = median_ms(
        lambda: cache.get(
            cache.key(
                llm.model, ask.PROMPT_VERSION, ask.schema_of(box), question
            )
        )
    )
    return {
        "questions": len(items),
        "model_calls_cold": cold,
        "model_calls_warm": warm,
        "model_calls_after_new_counts": new_data,
        "answers_changed_by_new_counts": changed,
        "model_calls_after_schema_change": schema_calls,
        "ms_per_hit_guard_and_run_median": round(hit_ms, 2),
        "ms_per_key_and_lookup_median": round(key_ms, 3),
    }


def measure_reader():
    """Run the second reader cold, warm, then after one photo is retaken."""
    from PIL import Image, ImageDraw

    con = store.connect(":memory:")
    rows = made_up_rows()
    store.ingest(con, rows)
    queued = store.queue(con)
    with tempfile.TemporaryDirectory() as tmp:
        photos = Path(tmp)
        for i, file in enumerate(sorted(set(queued.file))):
            img = Image.new("RGB", (1170, 2532), "white")  # a phone screen
            ImageDraw.Draw(img).text((100, 400 + i), file, fill="black")
            img.save(photos / file)
        reader, cache = FakeVision(), llm_cache.DiskCache()

        def run():
            calls, sent = reader.calls, reader.fields_sent
            second_reader.suggest(con, reader, photos, cache=cache)
            return reader.calls - calls, reader.fields_sent - sent

        cold = run()
        warm = run()
        retaken = sorted(set(queued.file))[0]
        Image.new("RGB", (1170, 2532), "gray").save(photos / retaken)
        after_retake = run()
        one = photos / retaken
        hit_ms = median_ms(
            lambda: second_reader.answer_key(
                cache, reader.model, second_reader.photo_b64(one), "dpci"
            ),
            repeat=20,
        )
    return {
        "photos_in_queue": queued.file.nunique(),
        "fields_in_queue": len(queued),
        "calls_and_fields_sent_cold": cold,
        "calls_and_fields_sent_warm": warm,
        "calls_and_fields_sent_after_one_retake": after_retake,
        "ms_per_photo_encode_and_hash_median": round(hit_ms, 1),
    }


if __name__ == "__main__":
    print(json.dumps({"ask": measure_ask()}, indent=1))
    print(json.dumps({"second_reader": measure_reader()}, indent=1))
