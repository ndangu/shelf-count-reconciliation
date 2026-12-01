"""Item-ID extraction accuracy by evaluation split.

    python -m evals.eval_dpci dev          # while developing, per-photo detail
    python -m evals.eval_dpci test --once  # held-out score, summary only

- Each photo is correct, blank (left for review, safe) or wrong
  (confidently wrong, the costly kind).
- Compares v2 (needs the count boxes, so Item Info only), v3 read-only,
  and v3 with TCIN recovery; also per labeled photo view.
- Writes results/dpci_<split>.json; reads are cached in .cache_dpci.json.
- Test is scored once, after the reader was frozen, so the number is not
  tuned to it.
"""

import json
import sys
from pathlib import Path

import pandas as pd

from shelfcount import dpci_reader, extract


CACHE = Path(".cache_dpci.json")


def cached(key, fn):
    """Return the cached result for a key, computing and saving it first."""
    data = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if key not in data:
        data[key] = fn()
        CACHE.write_text(json.dumps(data, indent=1))
    return data[key]


def v2(path):
    """Read the DPCI with the v2 Item Info reader, or None."""
    rgb, gray = extract.load_upright(path)
    for size in (extract.WORK, 2200):
        small, s = extract._shrink(gray, size)
        boxes = extract.find_boxes(extract.CLAHE.apply(small))
        if boxes:
            left = tuple(v / s for v in boxes[0])
            return {"dpci": extract.read_dpci(gray, left)}
    return {"dpci": None}


def _read(f):
    """Read one new photo with dpci_reader."""
    return dpci_reader.read_photo(Path("photos_new") / f)


def score(rows, truth):
    """Count correct, blank and wrong DPCIs against the truth."""
    out = {"photos": len(rows), "correct": 0, "blank": 0, "wrong": 0}
    for row, t in zip(rows, truth, strict=True):
        p = row.get("dpci")
        out["blank" if not p else "correct" if p == t else "wrong"] += 1
    out["accuracy"] = (
        round(out["correct"] / out["photos"], 3) if out["photos"] else None
    )
    return out


def main(split, once=False):
    """Score one split; --once prints only the summary."""
    labels = pd.read_csv("labels_new.csv", dtype=str)
    sp = pd.read_csv("split_new.csv")
    use = labels.merge(sp, on="file")
    use = use[(use.split == split) & use.skip.isna()].sort_values(
        "n", key=lambda s: s.astype(int)
    )
    files, truth = list(use.file), list(use.dpci)

    data = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [f for f in files if f"v3:{f}" not in data]
    if todo:  # read new photos in parallel, then cache
        from multiprocessing import Pool

        with Pool(2) as pool:
            for f, row in zip(todo, pool.map(_read, todo), strict=True):
                data[f"v3:{f}"] = row
        CACHE.write_text(json.dumps(data, indent=1))
    v2rows = [
        cached(f"v2:{f}", lambda f=f: v2(Path("photos_new") / f))
        for f in files
    ]
    v3rows = [
        cached(
            f"v3:{f}",
            lambda f=f: dpci_reader.read_photo(Path("photos_new") / f),
        )
        for f in files
    ]
    v3_alone = [dict(row) for row in v3rows]
    v3_rec = dpci_reader.recover_from_batch([dict(row) for row in v3rows])

    result = {
        "split": split,
        "v2_item_info_reader": score(v2rows, truth),
        "v3_read_only": score(v3_alone, truth),
        "v3_with_tcin_recovery": score(v3_rec, truth),
        "by_view": {},
    }
    for view in sorted(use.dpci_view.unique()):
        idx = [i for i, v in enumerate(use.dpci_view) if v == view]
        result["by_view"][view] = {
            "v2": score([v2rows[i] for i in idx], [truth[i] for i in idx]),
            "v3": score([v3_rec[i] for i in idx], [truth[i] for i in idx]),
        }
    print(json.dumps(result, indent=1))
    if not once:
        for f, t, a, b in zip(files, truth, v2rows, v3_rec, strict=True):
            flag = (
                ""
                if b.get("dpci") == t
                else "  <-- " + (b.get("review") or "wrong")
            )
            print(
                f"{f[:8]} {t}  v2={a.get('dpci')}  v3={b.get('dpci')} "
                f"({b.get('dpci_source')}) "
                f"screen={b.get('screen')} time={b.get('time')}{flag}"
            )
    Path("results").mkdir(exist_ok=True)
    Path(f"results/dpci_{split}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], once="--once" in sys.argv)
