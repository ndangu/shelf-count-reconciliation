"""Natural-language inventory queries with guarded SQL execution.

    python -m shelfcount.ask "which items are over capacity?"  # needs a key

The model's SQL is untrusted input. Checks, in order:
1. Parses with sqlglot (DuckDB dialect); checked as a tree, not by
   string matching.
2. Exactly one statement, a SELECT or set operation; no write, DDL,
   ATTACH, COPY or PRAGMA anywhere in the tree.
3. Reads only the views items, flags, review_queue; a CTE cannot name
   itself inside its own body (that would reach the real table).
4. No table functions, file readers, or system or catalog functions.
5. LIMIT added if missing, capped at 200.
6. Runs in an in-memory sandbox holding only copies of those 3 views,
   file and network access off, config locked, interrupted after 3 s.

Design:
- Defense in depth: parse, allow-list, then sandbox, so no single check
  has to be perfect.
- A rejection or a failed run goes back to the model once, then a
  refusal (UnsafeSQLError). The error gives the model something to fix.
- The model gets the schema and the question, never rows.
- ClaudeClient: 10 s timeout, no retries, since a person is waiting.

Cache (optional llm_cache.DiskCache):
- Key: model, prompt version, schema, question (spacing normalized) ->
  SQL that passed the guard and ran. Never the rows.
- A hit is guarded again (the cache file is outside the guard) and
  re-run against current data -> an answer is never stale.
- A hit that fails now is dropped and the model is asked instead.
- Refusals are never cached. PROMPT_VERSION hashes both prompts ->
  editing one invalidates old SQL.
- ClaudeClient keeps call, token and time totals (llm_cache.Usage).
"""

from __future__ import annotations

import re
import sys
import threading
import time

import sqlglot
from sqlglot import exp

from shelfcount import llm_cache


ALLOWED_TABLES = {"items", "flags", "review_queue"}
BLOCKED_FUNCS = re.compile(
    r"^(read_|glob|scan_|sniff_|parquet_|duckdb_|pragma_|current_setting|"
    r"getenv|load|install|query|query_table|iceberg_|delta_)",
    re.I,
)
MAX_ROWS = 200
TIMEOUT_S = 3.0
CACHE_FILE = ".cache_ask.jsonl"

SCHEMA_DOC = """DuckDB views you may query (read-only):
items(file, item, dpci, fit INT, on_floor INT, on_hand INT, in_back INT, \
needs_review \
BOOL)
  fit = shelf capacity; on_floor = units on the shelf; on_hand = total units \
in store;
  in_back = units in the backroom; dpci = item id like '284-00-5678'
flags(... all items columns ..., backroom_over_onhand BOOL, excess_backstock \
BOOL,
      missed_fill BOOL, capacity_changed BOOL, back_to_fit DOUBLE, trusted \
BOOL)
review_queue(file, item, field, ocr_value, source, status)"""

# the model's instructions (text, never executed as sql)
SYSTEM = f"""\
You write ONE DuckDB SELECT statement answering a question about \
store inventory.
{SCHEMA_DOC}
Reply with SQL only, no explanation, no code fences. Use only these views \
and columns.
Example: Q: items with more in back than fits on the shelf
SELECT item, fit, in_back, in_back - fit AS excess FROM flags WHERE \
excess_backstock ORDER BY excess \
DESC"""  # nosec B608

REPAIR = "{question}\n\nYour SQL was rejected: {err}\nReply with corrected \
SQL only."

# editing either prompt changes this, which invalidates cached SQL
PROMPT_VERSION = llm_cache.version_of(SYSTEM, REPAIR)


# ----------------------------------------------------------------------
# QUERY VALIDATION
# ----------------------------------------------------------------------


class UnsafeSQLError(ValueError):
    """The model's SQL breaks a rule, so it never runs."""

    pass


def guard(sql: str) -> str:
    """Validate model-written SQL and return a safe version with a LIMIT.

    Raises:
        UnsafeSQLError: If the SQL breaks any rule.
    """
    sql = sql.strip().strip("`").removeprefix("sql").strip().rstrip(";")
    try:
        stmts = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQLError(
            f"SQL did not parse: {str(e).splitlines()[0]}"
        ) from e
    if len(stmts) != 1:
        raise UnsafeSQLError("exactly one statement is allowed")
    tree = stmts[0]
    if not isinstance(
        tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)
    ):
        raise UnsafeSQLError(
            f"only SELECT is allowed, got {type(tree).__name__}"
        )
    for node in tree.walk():
        if isinstance(
            node,
            (
                exp.Insert,
                exp.Update,
                exp.Delete,
                exp.Drop,
                exp.Create,
                exp.Alter,
                exp.Command,
                exp.Copy,
                exp.Attach,
                exp.Pragma,
            ),
        ):
            raise UnsafeSQLError(f"{type(node).__name__} is not allowed")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for c in tree.find_all(exp.CTE):
        # inside its own definition a CTE name refers to the REAL table of that
        # name
        if any(
            t.name.lower() == c.alias_or_name.lower()
            for t in c.this.find_all(exp.Table)
        ):
            raise UnsafeSQLError("a CTE may not reference its own name")
    for t in tree.find_all(exp.Table):
        if isinstance(t.this, exp.Func) or not t.name:
            raise UnsafeSQLError("table functions are not allowed")
        name = t.name.lower()
        if t.db or name not in ALLOWED_TABLES | ctes:
            raise UnsafeSQLError(
                f"table {t.sql()!r} is not allowed; use "
                f"{sorted(ALLOWED_TABLES)}"
            )
    for f in tree.find_all(exp.Func):
        fname = (
            f.name if isinstance(f, exp.Anonymous) else f.sql_name()
        ).lower()
        if BLOCKED_FUNCS.match(fname) or isinstance(f, (exp.ReadCSV,)):
            raise UnsafeSQLError(f"function {fname!r} is not allowed")
    limit = tree.args.get("limit")
    if limit is None:
        tree = tree.limit(MAX_ROWS)
    else:
        try:
            n = int(limit.expression.this)
        except (AttributeError, ValueError, TypeError) as e:
            raise UnsafeSQLError("LIMIT must be a number") from e
        if n > MAX_ROWS:
            tree = tree.limit(MAX_ROWS)
    return tree.sql(dialect="duckdb")


def sandbox(con):
    """Copy only the allow-listed views into a fresh in-memory database.

    Then file and network access are switched off. Even if a query slipped
    past `guard`, there is nothing else in this database to read and no way
    to reach files.
    """
    box = __import__("duckdb").connect(":memory:")
    for name in sorted(ALLOWED_TABLES):
        # names come from the ALLOWED_TABLES constant, never from the model
        df = con.execute(f"SELECT * FROM {name}").df()  # nosec B608
        box.register("_src", df)
        box.execute(f"CREATE TABLE {name} AS SELECT * FROM _src")  # nosec
        box.unregister("_src")
    box.execute("SET enable_external_access = false")
    box.execute("SET lock_configuration = true")
    return box


def run_sql(con, sql: str):
    """Run guarded SQL under a time limit.

    DuckDB has no statement timeout, so a timer interrupts the connection.
    """
    timer = threading.Timer(TIMEOUT_S, con.interrupt)
    timer.start()
    try:
        return con.execute(sql).df()
    finally:
        timer.cancel()


def schema_of(con) -> list:
    """Return the sandbox's table and column names, in order.

    Cached SQL is only valid for the schema it was written against, so
    this is part of the cache key. Names only: types follow the views.
    """
    return con.execute(
        "SELECT table_name, column_name FROM information_schema.columns "
        "ORDER BY table_name, ordinal_position"
    ).fetchall()


# ----------------------------------------------------------------------
# QUERY ORCHESTRATION AND CACHE
# ----------------------------------------------------------------------


def ask(question: str, con, llm, cache=None):
    """Answer a question with guarded SQL; one repair round on bad SQL.

    Args:
        question: the question in plain English.
        con: a sandbox connection from `sandbox`.
        llm: a client with `complete(system, user)`.
        cache: an optional `llm_cache.DiskCache` of SQL that passed.

    Returns:
        (sql, DataFrame), the rows always from running on `con` now.

    Raises:
        UnsafeSQLError: If both attempts fail the guard or fail to run.
    """
    key = None
    if cache is not None:
        key = cache.key(
            getattr(llm, "model", "unknown"),
            PROMPT_VERSION,
            schema_of(con),
            " ".join(question.split()),  # spacing only; case can matter
        )
        cached_sql = cache.get(key)
        if cached_sql is not None:
            try:  # guarded again: the cache file is outside the guard
                sql = guard(cached_sql)
                return sql, run_sql(con, sql)
            except Exception:
                cache.drop(key)  # unusable now, so ask the model instead
    prompt = question
    for attempt in (1, 2):
        raw = llm.complete(SYSTEM, prompt)
        try:
            sql = guard(raw)
            df = run_sql(con, sql)
        except UnsafeSQLError as e:
            err = str(e)
        except Exception as e:  # duckdb binder errors (bad column), interrupts
            err = f"query failed: {str(e).splitlines()[0]}"
        else:
            if key is not None:  # only SQL that passed and ran
                cache.put(key, sql)
            return sql, df
        if attempt == 2:
            raise UnsafeSQLError(err)
        prompt = REPAIR.format(question=question, err=err)


# ----------------------------------------------------------------------
# MODEL TRANSPORT
# ----------------------------------------------------------------------


class ClaudeClient:
    """A thin Anthropic client with a short timeout and usage totals."""

    def __init__(self, model=None, timeout=10.0):
        """Connect to the API.

        Args:
            model: model name; defaults to ASK_MODEL or a small model.
            timeout: seconds before a call gives up.
        """
        import os

        import anthropic

        self.model = model or os.environ.get("ASK_MODEL", "claude-haiku-5-5")
        self._c = anthropic.Anthropic(timeout=timeout, max_retries=0)
        # newer SDKs build a client with no key and fail on every call
        if not (self._c.api_key or self._c.auth_token):
            raise RuntimeError("no API key: set ANTHROPIC_API_KEY")
        self.usage = llm_cache.Usage()

    def complete(self, system, user, max_tokens=400):
        """Send one prompt and return the reply's text."""
        start = time.perf_counter()
        msg = self._c.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            # thinking counts against max_tokens and would cut the sql off
            thinking={"type": "disabled"},
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        self.usage.add(msg, time.perf_counter() - start)
        return "".join(
            b.text for b in msg.content if getattr(b, "type", "") == "text"
        )


if __name__ == "__main__":
    from shelfcount import store

    con = sandbox(store.connect(read_only=True))
    llm, cache = ClaudeClient(), llm_cache.DiskCache(CACHE_FILE)
    sql, df = ask(" ".join(sys.argv[1:]), con, llm, cache)
    print(sql, "\n")
    print(df.to_string(index=False))
    print(
        f"\n{llm.usage.summary()}; cached SQL used: {cache.hits}",
        file=sys.stderr,
    )
