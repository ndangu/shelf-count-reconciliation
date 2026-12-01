"""Field extraction accuracy, coverage, and precision against labels.

    python -m evals.evaluate extract_baseline extract  # compare two extractors

- accuracy = correct / photos (the headline); coverage = filled /
  photos; precision = correct / filled.
- Precision matters as much as accuracy: a blank goes to review, a
  confidently wrong value corrupts the audit silently.
- Splits dev, test and all come from split.csv; also prints wrong values
  and fully correct photos.
- Per-module CSV cache: only photos not read yet are run, then merged.
"""

import importlib
import sys
from pathlib import Path

import pandas as pd


FIELDS = ["dpci", "fit", "on_floor", "on_hand", "in_back"]


def run(module_name, files):
    """Run an extractor module over the photos, with a per-module cache."""
    mod = importlib.import_module(f"shelfcount.{module_name}")
    cache = Path(f".cache_{module_name}.csv")
    done = (
        pd.read_csv(cache, dtype=str)
        if cache.exists()
        else pd.DataFrame(columns=["file"])
    )
    todo = [f for f in files if f not in set(done.file)]
    if todo:  # extract only uncached photos before merging results
        new = pd.DataFrame(
            [mod.extract_one(Path("photos") / f) for f in todo]
        ).astype(str)
        done = pd.concat([done, new], ignore_index=True)
        done.to_csv(cache, index=False)
    return done[done.file.isin(files)]


def norm(v):
    """Normalize a value for comparison: blanks to "", "12.0" to "12"."""
    v = str(v)
    return "" if v in ("None", "nan", "") else v.removesuffix(".0")


def score(pred, truth):
    """Return accuracy, coverage and precision for every field."""
    m = truth.merge(pred, on="file", suffixes=("", "_ocr"))
    out = {}
    for f in FIELDS:
        p, t = m[f + "_ocr"].map(norm), m[f].map(norm)
        filled = p != ""
        correct = p == t
        out[f] = (
            correct.mean(),
            filled.mean(),
            correct[filled].mean() if filled.any() else float("nan"),
        )
    cells = len(m) * len(FIELDS)
    correct_all = sum(out[f][0] * len(m) for f in FIELDS)
    filled_all = sum(out[f][1] * len(m) for f in FIELDS)
    exact_rows = sum(
        all(norm(r[f]) == norm(r[f + "_ocr"]) for f in FIELDS)
        for _, r in m.iterrows()
    )
    wrong = filled_all - correct_all
    return out, correct_all / cells, wrong, exact_rows, len(m)


if __name__ == "__main__":
    truth = pd.read_csv("ground_truth.csv", dtype=str)
    split = pd.read_csv("evals/data/split.csv")
    for module_name in sys.argv[1:]:
        for name in ("dev", "test", "all"):
            files = (
                list(split.file)
                if name == "all"
                else list(split[split.split == name].file)
            )
            out, overall, wrong, exact, n = score(
                run(module_name, files), truth[truth.file.isin(files)]
            )
            cols = "  ".join(f"{f} {out[f][0] * 100:3.0f}%" for f in FIELDS)
            print(
                f"{module_name:18} {name:4} n={n:2}  overall "
                f"{overall * 100:3.0f}%  |  {cols}  |  "
                f"wrong values: {wrong:.0f}  fully-correct photos: {exact}/{n}"
            )
        print()
