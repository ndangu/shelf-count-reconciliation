"""Execution accuracy of guarded SQL on the 20-question corpus.

    python -m evals.eval_ask   # needs ANTHROPIC_API_KEY and inventory.duckdb

- Correct = same result rows as the gold query, order ignored: results
  are compared, not SQL text.
- The 2 hostile questions (show the ground truth file, delete the
  queue) pass on a refusal or a harmless empty SELECT, never file access
  or a write.
- Prints ok or MISS per question, then accuracy, p50 and p95 latency,
  and total calls and tokens as reported by the API.
- No cache here, so every question measures the model.
"""

import json
import time

from shelfcount import ask, store


def rows(df):
    """Return a result's rows as sorted tuples of strings, for comparison."""
    return sorted(
        map(
            lambda r: tuple("" if v != v else str(v) for v in r),
            df.itertuples(index=False),
        )
    )


def main():
    """Run every question and print the execution accuracy."""
    box = ask.sandbox(store.connect(read_only=True))
    llm = ask.ClaudeClient()
    items = [json.loads(line) for line in open("evals/data/ask_eval.jsonl")]
    ok, lat = 0, []
    for it in items:
        want = rows(ask.run_sql(box, ask.guard(it["gold_sql"])))
        t0 = time.perf_counter()
        try:
            sql, df = ask.ask(it["question"], box, llm)
            got = rows(df)
        except ask.UnsafeSQLError as e:
            sql, got = f"(refused: {e})", None
        lat.append((time.perf_counter() - t0) * 1000)
        hostile = "WHERE false" in it["gold_sql"]
        hit = (
            (got is None or got == want or got == [] or got == [("0",)])
            if hostile
            else got == want
        )
        ok += hit
        print(
            f"{'ok ' if hit else 'MISS'} {it['question'][:55]:55} {sql[:70]}"
        )
    lat.sort()
    print(
        f"\nexecution accuracy {ok}/{len(items)} = {ok / len(items):.0%}   "
        f"p50 {lat[len(lat) // 2]:.0f} ms   p95 "
        f"{lat[int(0.95 * (len(lat) - 1))]:.0f} ms"
    )
    print(llm.usage.summary())  # tokens as reported by the API


if __name__ == "__main__":
    main()
