# Architecture

The pipeline extracts inventory fields from handheld screenshots and
reconciles chronological item records into a printable report. Field-level
provenance and review status make ambiguous reads explicit; manual
corrections take precedence over automated values.

```
photos -> OCR (box-anchored, voted) -> values with provenance -> DuckDB
       -> review queue (a person checks anything unsure)
       -> flags with evidence and one action each -> report
```

[README](../README.md) · [Evaluation](evaluation.md)

## Pipeline

1. **Read** (`extract.py`, `dpci_reader.py`): find the screen's two bordered
   count boxes with OpenCV contours, then read every field from a region
   relative to them, at full resolution. Each region is read several ways
   (raw, Otsu, unsharp) and the answer is a vote: at least two reads must agree; ties remain unresolved.
2. **Store** (`store.py`): load into DuckDB with each value's provenance
   (which reader produced it) and a status: ok, suspect, fallback, missing, or
   verified (a manually confirmed value that takes precedence).
3. **Review:** uncertain fields enter a review queue. An optional AI second reader
   (`second_reader.py`) suggests values for queued fields only, and a person
   confirms each one.
4. **Flag** (`flags.py`): per item and day, put the snapshots in time order
   and apply rules like "backstocked while the system showed room on the
   shelf." Every flag carries its evidence (values, photo, time) and exactly
   one next action.
5. **Report** (`report.py`): generate printable HTML and optionally accept a
   model summary after its numeric references pass the grounding check.
6. **Ask** (`ask.py`): plain-English questions over the data, through guarded
   SQL.

| Decision | Why |
|---|---|
| Prefer unresolved values to unsupported reads | An incorrect join key can contaminate subsequent reconciliation; a missing key requires review |
| An item ID's first 3 digits must be a known department | Turned the one confidently wrong read into a flagged blank |
| Clamp pixels lighter than the screen background | Glare and cracks are lighter than the screen and text is darker, so they vanish while digits stay |
| Fill a glare-hidden ID from another photo of the same item | Only when that photo read both IDs cleanly and nothing conflicts; marked so it stays visible |
| Every value keeps its source | Retain an audit trail from derived evidence to the source records |
| Distinguish recorded backstock activity from reconciliation flags | Flag the discrepancy between recorded backstock activity and reported shelf capacity, not backstock activity alone |

## AI helpers

Three optional model-assisted workflows operate on bounded inputs. None
commits a correction without explicit human confirmation.

```
ask.py      question -> model writes SQL -> guard (parse, one SELECT, 3 views,
            no file or system functions, LIMIT 200) -> sandbox DuckDB (copies
            of the 3 views, file access off, 3 s) -> rows
            rejected or failed: the error goes back once, then a refusal
second_     queued field -> resized photo + field names -> vision model -> JSON
reader.py   -> validate (type, range, item-ID format and department)
            -> suggestion -> a person accepts it -> correction
report.py   totals + top 10 flags as JSON -> model -> summary, shown only if
            every number in it is in the JSON; otherwise a template
```

| Decision | Why |
|---|---|
| Model-written SQL is parsed, allow-listed and sandboxed | Defense in depth: one SELECT, three views, no file readers, file access off, a 3 s limit |
| `ask.py` sends the schema and the question, never rows | The model only needs names to write SQL; the numbers come from DuckDB |
| One repair round, then refuse | The error names the problem, which gives the model something to fix; two calls cap the cost of a question |
| 10 s timeout and no retries for questions; 20 s and 1 retry for the reader | A person is waiting on a question, so fail fast; the reader runs as a batch |

## Caching

```
ask:     (model, prompt version, schema, question)    -> SQL that passed the guard
reader:  (model, prompt version, image SHA-256, field) -> answer
```

| Decision | Why |
|---|---|
| Cache the SQL, never the rows | Counts change with every ingest. A hit is guarded again and re-run on current data, so results reflect the database at execution time |
| The schema is part of the SQL key | A query written for other columns could fail or mean something else |
| The prompt version is a hash of the prompt text | Derive cache invalidation directly from prompt changes |
| Reader answers are keyed per field, on the exact image sent | Correcting one field keeps the others; a retaken photo is a new key |
| Only answers that passed are cached | Refusals and implausible values are asked again; the model's explicit "can't read it" (null) is kept |
| No cache for the report summary | One call per report, and its input changes whenever the data does |

Cache files are `.cache_ask.jsonl` and `.cache_reader.jsonl` (gitignored).
Every real call records input tokens, output tokens and seconds
(`llm_cache.Usage`).

Replay with model test doubles with call counters, on synthetic data
(`python -m evals.eval_cache`, same counts on every run):

| Replay | Model calls |
|---|---|
| `ask.py`, the 20 questions in `ask_eval.jsonl`: first run / again | 20 / 0 |
| Again after new counts were loaded | 0, and 8 of 20 answers changed (re-run on new data) |
| Again after a column was added | 20 (new schema, new key) |
| Second reader, 5 photos with 6 queued fields: first run / again | 5 calls, 6 fields / 0 |
| Again after one photo was retaken | 1 call, 2 fields |

Median cache-hit processing times over five runs on one machine were
3.6-4.0 ms per question (key generation, guard and DuckDB execution) and
37-39 ms per photo (re-encoding and hashing the exact model input).

The SQL guard restricts accepted query structure and execution resources;
the summary check validates numeric references, not every narrative claim.
Neither control establishes the accuracy of a real model on unseen inputs.
