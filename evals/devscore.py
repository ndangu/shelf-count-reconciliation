"""Development-split field extraction evaluation.

    python -m evals.devscore extract

- Scores one extractor module on dev photos only, with evaluate.score.
- Prints overall and per-field accuracy, wrong values, fully correct
  photos and seconds per photo, then each photo's misreads.
- No cache: every run reads the photos again.
"""

import importlib
import sys
import time

import pandas as pd

from evals import evaluate


mod = sys.argv[1]
truth = pd.read_csv("ground_truth.csv", dtype=str)
split = pd.read_csv("evals/data/split.csv")
files = list(split[split.split == "dev"].file)
t0 = time.time()
m = importlib.import_module(f"shelfcount.{mod}")
rows = [m.extract_one(f"photos/{f}") for f in files]
secs = (time.time() - t0) / len(files)
pred = pd.DataFrame(rows).astype(str)
dev_truth = truth[truth.file.isin(files)]
out, overall, wrong, exact, n = evaluate.score(pred, dev_truth)
print(
    f"{mod} dev: overall {overall * 100:.0f}% | "
    + "  ".join(f"{f} {out[f][0] * 100:.0f}%" for f in evaluate.FIELDS)
    + f" | wrong {wrong:.0f} | fully-correct {exact}/{n} | {secs:.1f}s/photo"
)
mm = truth.merge(pred, on="file", suffixes=("", "_ocr"))
for _, r in mm.iterrows():
    bad = [
        f"{f}:{r[f]}→{evaluate.norm(r[f + '_ocr']) or '—'}"
        for f in evaluate.FIELDS
        if evaluate.norm(r[f]) != evaluate.norm(r[f + "_ocr"])
    ]
    print("  ", r["file"][:8], "; ".join(bad) or "OK")
