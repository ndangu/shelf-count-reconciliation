# Shelf Count Reconciliation Tool

[![tests](https://github.com/ndangu/shelf-count-reconciliation/actions/workflows/ci.yml/badge.svg)](https://github.com/ndangu/shelf-count-reconciliation/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An inventory reconciliation tool that identifies discrepancies in shelf and
backstock counts from handheld screenshots.

The tool extracts structured counts, compares item snapshots across a day and
produces an HTML report with supporting evidence. It tracks shelf capacity,
floor quantities, backstock and on-hand counts, retaining source information
and review status for extracted values.

**Demo report:** https://ndangu.github.io/shelf-count-reconciliation/demo/
(built from synthetic data)

![The manager report: summary, top actions with evidence, and the backstock log](docs/images/demo-report.png)

**Operational context:** findings supported a shelf-capacity change approved
by store leadership, with an estimated reduction in priority-pull items
returned directly to backstock from approximately 45% to 25%. This was an
estimate, not a measured post-change outcome. The tool was developed outside
work hours and was not deployed to staff.

**No store data is included:** no photos, labels, item numbers or counts.
Tests use synthetic screens and synthetic items.

**Contents:** [Features](#features) · [Installation](#installation) ·
[Usage](#usage) · [How it works](#how-it-works) ·
[Project structure](#project-structure) · [Testing](#testing) ·
[Dependencies](#dependencies) · [Security](#security) ·
[Scalability](#scalability) · [Contributing](#contributing) ·
[Limitations](#limitations) · [License](#license)

## Features

- **Layout-anchored OCR:** locate count boxes, read fields using multiple
  preprocessing variants, and accept values only under the reader's agreement
  and validation rules.
- **Auditable records:** retain source image, reader provenance and review
  status; manual corrections take precedence over subsequent ingestion.
- **Reconciliation:** evaluate chronological item snapshots against explicit
  rules and attach evidence and a recommended action to each flag.
- **Optional AI assistance:** guarded text-to-SQL, second-reader suggestions
  requiring confirmation, and a numerically checked report summary.
- **Current-data queries:** cache validated SQL, not query results; revalidate
  and execute cached statements against the current database.

### Evaluation results

| Measurement | Recorded result |
|---|---|
| Field accuracy, baseline to layout-anchored reader | 49% to 91% (development-influenced sample) |
| Item-ID accuracy, frozen held-out set | 39% to 86%; confidently incorrect reads reduced from 1 to 0 |
| Correct auto-accepted values, test photos | 97.6% |
| SQL injection fixtures | 10 blocked |

See [evaluation](docs/evaluation.md) for sample sizes, methodology and caveats.

## Installation

Requires Python 3.12 and [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)
(Windows: the UB Mannheim installer; macOS: `brew install tesseract`; Debian
or Ubuntu: `sudo apt-get install tesseract-ocr`).

```bash
git clone https://github.com/ndangu/shelf-count-reconciliation.git
cd shelf-count-reconciliation
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt    # development dependencies
```

## Usage

Generate the demo report from synthetic data:

```bash
python -m shelfcount.report data/demo_snapshots.csv --date 05-01   # -> results/report_05-01.html
```

To process local photos (photos, labels and the database are gitignored):

```bash
python -m shelfcount.extract photos/                     # -> extracted.csv (values + source)
python -m shelfcount.store ingest extracted.csv          # load into DuckDB (idempotent)
python -m shelfcount.store queue                         # what a person still needs to check
python -m shelfcount.store correct FILE FIELD VALUE      # record a correction
python -m shelfcount.snapshots photos/ --date 05-01 > snapshots.csv
python -m shelfcount.report snapshots.csv --date 05-01
```

Optional AI helpers:

```bash
python -m shelfcount.ask "which items are over capacity?"   # guarded text-to-SQL
python -m shelfcount.second_reader                          # suggestions for queued fields
python -m shelfcount.report snapshots.csv --date 05-01 --ai # adds a checked summary
```

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | unset | Enables the AI helpers; everything else works without it |
| `ASK_MODEL` | `claude-haiku-5-5` | Model for text-to-SQL |
| `READER_MODEL` | `claude-sonnet-5-5` | Vision model for the second reader |

## How it works

```text
screenshots → layout-anchored OCR → values and provenance → DuckDB
                                 → review and correction
item snapshots → reconciliation rules → evidence and action → HTML report
```

1. Locate screen count boxes, derive field regions, and apply multiple OCR
   reads. Reject ambiguous results rather than infer missing values.
2. Ingest records into DuckDB with provenance and field-level review status.
   Preserve verified corrections on re-ingestion.
3. Review uncertain fields manually, optionally using validated second-reader
   suggestions.
4. Evaluate each item's chronological snapshots and produce evidence-backed
   reconciliation flags.
5. Render a printable HTML report, optionally with a numerically checked summary.

See [architecture](docs/architecture.md) for reader logic, SQL restrictions,
review semantics and caching; see [evaluation](docs/evaluation.md) for accuracy
and reproducibility limits.

## Project structure

```
shelf-count-reconciliation/
├── shelfcount/          readers, DuckDB store, flag rules, report, AI helpers
├── data/                synthetic demo snapshots
├── evals/               accuracy, cache and text-to-SQL evals
│   └── data/            eval questions and the dev/test split (file names only)
├── results/             recorded evaluation results
├── tests/               pytest suite on synthetic images
├── docs/                architecture, evaluation, demo report (GitHub Pages)
├── requirements.txt     runtime dependencies
└── requirements-dev.txt test and lint tools
```

## Testing

```bash
python -m pytest         # synthetic images, no store photos
flake8
python -m evals.eval_cache   # cache replay with model test doubles, no API key
```

The recorded passing run reports `82 passed`. Tests cover voting ("a tie is not
agreement"), box detection, reading digits through a box border, crack
removal, the DuckDB layer (statuses, idempotent re-ingest, corrections win),
the SQL guard and sandbox, every flag rule, the second reader's
confirm-before-apply flow, and the cache. Accuracy evals run on private photos;
see [docs/evaluation.md](docs/evaluation.md). GitHub Actions installs
Tesseract and runs flake8 and the tests on every push and pull request.

## Dependencies

| Package | Version | Used for |
|---|---|---|
| [OpenCV](https://pypi.org/project/opencv-python-headless/) (headless) | ≥ 4.9 | Finding the count boxes, image cleanup |
| [pytesseract](https://pypi.org/project/pytesseract/) + Tesseract | ≥ 0.3.10 | OCR |
| [Pillow](https://python-pillow.org/), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/) | ≥ 10, ≥ 1.26, ≥ 2.0 | Images and tables |
| [DuckDB](https://duckdb.org/) | ≥ 1.0 | Local database |
| [sqlglot](https://github.com/tobymao/sqlglot) | ≥ 25 | Parsing model-written SQL for the guard |
| [anthropic](https://github.com/anthropics/anthropic-sdk-python) | ≥ 0.40 | Optional AI helpers |

Development dependencies are listed in [requirements-dev.txt](requirements-dev.txt).

## Security

- **Private data stays out of git:** photos, labels, extracted values, the
  database, caches and reports are gitignored. The eval split lists file names
  only.
- **Model-written SQL** is parsed and must be exactly one SELECT over three
  views, with no file or system functions and a row limit. It runs in a
  sandbox DuckDB (copies of the views, file access off, 3 s limit). Ten
  injection queries are blocked in tests.
- **Model output never changes data on its own:** second-reader suggestions are
  validated (type, range, item-ID format) and a person confirms each one; the
  summary checks recognized numeric references against report data.
- **Least data to the model:** text-to-SQL sends the schema and the question,
  never rows.

Report vulnerabilities privately through **Security → Report a vulnerability**
on GitHub. Do not include sensitive details in public issues.

## Scalability

- The tool runs locally on one store's photos: the intended workload is tens to a few
  hundred screenshots per audit. Large-scale throughput has not been measured.
- OCR is the slow step and each photo is independent, so extraction could run
  in parallel per photo.
- DuckDB is a single-file database with one writer at a time; several stores
  writing at once would need a server database.
- The readers are tuned for one handheld's screen layouts; new layouts would
  need new region definitions and their own evaluation.

## Contributing

Use synthetic screenshots, item identifiers and inventory counts in tests and
contributions. Add regression tests for reader, flag, review or SQL guard changes.
Run `flake8` and `python -m pytest` before opening a pull request. Document
changes to reader assumptions, flag semantics or evaluation splits alongside
the implementation.

Follow the repository's [.flake8](.flake8) configuration (79-character line
limit, subject to configured exemptions) and Google-style docstrings.

## Limitations

- Accuracy samples are small (18 photos, then 59), and the 91% field accuracy
  is optimistic; see [docs/evaluation.md](docs/evaluation.md).
- The guarded SQL's accuracy and the second reader's hit rate with a real
  model are not measured yet (the evals need an API key).
- The readers are tuned for one handheld's screen layouts.

## Credits

- Developed outside work hours using private source images. The original evaluation inputs remain private.

## License

[MIT](LICENSE)
