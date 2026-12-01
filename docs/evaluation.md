# Evaluation

The OCR evaluation uses private inventory screenshots and manually labeled
fields. Source images and labels are excluded from the repository. Evaluation
scripts are in `evals/`; recorded aggregate results are in `results/`. The
public repository cannot reproduce private-image accuracy without access to
those inputs.

[README](../README.md) · [Architecture](architecture.md)

## Method

- Photos are split into dev and test **by item**, before tuning
  (`evals/data/split.csv` lists file names only).
- Development scoring is reader-specific: use `python -m evals.devscore extract`
  for field extraction and `python -m evals.eval_dpci dev` for item IDs. The
  item-ID reader is tuned on development photos only.
- The item-ID reader was frozen and scored once on the test split
  (`python -m evals.eval_dpci test --once`).

## Results

| Measurement | Result |
|---|---|
| Field accuracy, baseline → layout-anchored reader | 49% → 91% |
| Item ID, frozen held-out set (28 photos, 16 items) | 39% → 86%; confidently wrong 1 → 0 |
| Auto-accepted values that were correct (test photos / all) | 97.6% / 98.9% |
| OCR-only audit vs. the hand-verified audit | Same 4 excess-backstock items |

## Caveats

- Samples are small: 18 photos for the field reader, then 59 newly labeled
  photos for the item-ID reader.
- The 91% field result is development-influenced: baseline errors on those
  photos were observed during development. The 86% item-ID result is the
  separately held-out estimate (24 correct, four unresolved and zero
  incorrect reads across 28 photos).
- `results/frozen_reader.md5` holds the checksums of the reader as it was
  scored. A later style pass (names, docstrings, comments) changed the files'
  bytes but not their logic, so the checksums no longer match; rerun
  `eval_dpci.py` on the private test photos to verify the current revision.
  The recorded checksums describe the historical evaluated version.
- Not measured yet (needs an API key): the guarded SQL's accuracy with a real
  model (`python -m evals.eval_ask`, 20 questions including 2 hostile ones) and
  the second reader's hit rate (`python -m shelfcount.second_reader --score`).
