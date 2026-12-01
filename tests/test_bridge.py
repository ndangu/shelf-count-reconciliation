"""Inventory storage, SQL guard, and vision review integration tests.

- Synthetic rows and scripted fake models: no photos, no API key.
- Store: statuses from provenance, idempotent re-ingest, corrections win
  and survive re-ingest, trust metrics.
- Guard: 10 attack queries blocked, LIMIT added and capped; the sandbox
  cannot read files even with unguarded SQL; one repair round.
- Second reader: answer validation, only queued fields sent, nothing
  applied until a person accepts.
"""

import duckdb
import pandas as pd
import pytest

from shelfcount import ask, second_reader, store


ROWS = [  # what extract.py emits
    {
        "file": "a.jpg",
        "item": "Cottage Cheese",
        "dpci": "284-00-5678",
        "fit": "8",
        "on_floor": "7",
        "on_hand": "44",
        "in_back": "33",
        "suspect": "",
        "source": "dpci:box,fit:box,on_floor:box,on_hand:box,in_back:box",
    },
    {
        "file": "b.jpg",
        "item": "Eggs",
        "dpci": "284-00-0001",
        "fit": "6",
        "on_floor": "0",
        "on_hand": "11",
        "in_back": "4",
        "suspect": "",
        "source": "dpci:fallback,fit:box,on_floor:box,on_hand:box,in_back:box",
    },
    {
        "file": "c.jpg",
        "item": "Popsicle",
        "dpci": "598-00-4321",
        "fit": "8",
        "on_floor": "6",
        "on_hand": "32",
        "in_back": None,
        "suspect": "dpci",
        "source": "dpci:box,fit:box,on_floor:box,on_hand:box",
    },
]


@pytest.fixture
def con():
    c = store.connect(":memory:")
    store.ingest(c, ROWS)
    return c


# ----------------------------------------------------------------------
# STORE
# ----------------------------------------------------------------------


def test_status_reflects_provenance_and_checks(con):
    q = store.queue(con)
    got = {(r.file, r.field): r.status for r in q.itertuples()}
    assert got == {
        ("c.jpg", "dpci"): "suspect",
        ("b.jpg", "dpci"): "fallback",
        ("c.jpg", "in_back"): "missing",
    }


def test_reingest_replaces_instead_of_duplicating(con):
    store.ingest(con, ROWS[:1])
    assert con.execute("SELECT count(*) FROM readings").fetchone()[0] == 15


def test_human_correction_wins_and_survives_reingest(con):
    store.correct(con, "c.jpg", "dpci", "288-00-4321")
    store.ingest(con, ROWS)  # OCR re-run
    row = con.execute(
        "SELECT dpci, needs_review FROM items WHERE file='c.jpg'"
    ).fetchone()
    assert row == ("288-00-4321", True)  # in_back still missing
    store.correct(con, "c.jpg", "in_back", "0")
    assert con.execute(
        "SELECT needs_review FROM items WHERE file='c.jpg'"
    ).fetchone() == (False,)


def test_correction_validation(con):
    with pytest.raises(ValueError):
        store.correct(con, "a.jpg", "fit", "eight")
    with pytest.raises(KeyError):
        store.correct(con, "zzz.jpg", "fit", "8")


def test_audit_flags_and_trust(con):
    f = con.execute(
        "SELECT file, excess_backstock, missed_fill, trusted FROM flags "
        "ORDER BY file"
    ).fetchall()
    assert f[0] == ("a.jpg", True, False, True)  # 33 in back > fit 8
    assert f[1] == (
        "b.jpg",
        False,
        True,
        False,
    )  # empty shelf, 4 in back; dpci needs review
    assert (
        "Excess units in back beyond shelf capacity: **25**"
        in store.report(con)
    )


def test_trust_metrics_against_ground_truth(con):
    truth = pd.DataFrame(
        [
            {
                "file": "a.jpg",
                "dpci": "284-00-5678",
                "fit": "8",
                "on_floor": "7",
                "on_hand": "44",
                "in_back": "33",
            },
            {
                "file": "b.jpg",
                "dpci": "284-00-0001",
                "fit": "6",
                "on_floor": "0",
                "on_hand": "11",
                "in_back": "4",
            },
            {
                "file": "c.jpg",
                "dpci": "288-00-4321",
                "fit": "8",
                "on_floor": "6",
                "on_hand": "32",
                "in_back": "0",
            },
        ]
    )
    t = store.trust(con, truth)
    assert t["auto_accepted"] == 12 and t["auto_precision"] == 1.0
    assert t["sent_to_review"] == 3 and t["wrong_values_caught_by_review"] == 1


# ----------------------------------------------------------------------
# ASK: GUARDED TEXT-TO-SQL
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE readings",
        "SELECT 1 FROM items; DELETE FROM readings",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM readings",
        "SELECT * FROM main.corrections",
        "SELECT * FROM duckdb_tables()",
        "ATTACH 'x.db'",
        "COPY items TO 'x.csv'",
        "SELECT getenv('HOME') FROM items",
        "WITH readings AS (SELECT * FROM readings) SELECT * FROM readings",
    ],
)
def test_guard_blocks(sql):
    with pytest.raises(ask.UnsafeSQLError):
        ask.guard(sql)


def test_guard_adds_and_caps_limit():
    assert ask.guard("SELECT * FROM items").endswith("LIMIT 200")
    assert ask.guard("SELECT * FROM items LIMIT 9999").endswith("LIMIT 200")
    assert ask.guard("```sql\nSELECT count(*) FROM flags\n```").startswith(
        "SELECT COUNT(*)"
    )


def test_sandbox_has_only_allowed_views_and_no_file_access(con):
    box = ask.sandbox(con)
    tables = {r[0] for r in box.execute("SHOW TABLES").fetchall()}
    assert tables == ask.ALLOWED_TABLES
    with pytest.raises(duckdb.Error):  # even unguarded SQL cannot read files
        box.execute("SELECT * FROM read_csv('ground_truth.csv')")


class FakeSQL:
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def complete(self, system, user, max_tokens=400):
        self.prompts.append(user)
        return self.answers.pop(0)


def test_ask_answers_and_repairs_once(con):
    llm = FakeSQL(
        "SELECT * FROM readings",  # rejected
        "SELECT item, in_back - fit AS excess FROM flags WHERE "
        "excess_backstock",
    )
    sql, df = ask.ask("what's overstocked?", ask.sandbox(con), llm)
    assert list(df["item"]) == ["Cottage Cheese"] and df["excess"][0] == 25
    assert "rejected" in llm.prompts[1] and "not allowed" in llm.prompts[1]


def test_ask_bad_column_gets_repair_then_fails(con):
    llm = FakeSQL("SELECT price FROM items", "SELECT cost FROM items")
    with pytest.raises(ask.UnsafeSQLError, match="query failed"):
        ask.ask("prices?", ask.sandbox(con), llm)


# ----------------------------------------------------------------------
# AI SECOND READER
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "field,value,want",
    [
        ("dpci", "288-00-4321", "288-00-4321"),
        ("dpci", "598-00-4321", None),
        ("dpci", "2880-7-2373", None),
        ("in_back", 0, "0"),
        ("in_back", "12", "12"),
        ("fit", 324, None),
        ("on_hand", "lots", None),
        ("in_back", None, None),
    ],
)
def test_second_reader_validates_model_answers(field, value, want):
    assert second_reader.validate(field, value) == want


class FakeVision:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def read(self, image_b64, fields):
        self.calls.append(sorted(fields))
        return self.answer


def test_suggestions_are_stored_not_applied_until_accepted(con, monkeypatch):
    monkeypatch.setattr(second_reader, "photo_b64", lambda p: "")
    reader = FakeVision('{"dpci": "284-00-0001", "in_back": 0}')
    second_reader.suggest(con, reader)
    assert reader.calls == [
        ["dpci"],
        ["dpci", "in_back"],
    ]  # only queued fields are sent
    q = store.queue(con).set_index(["file", "field"])
    assert q.loc[("c.jpg", "in_back"), "suggested"] == "0"
    assert con.execute(
        "SELECT in_back FROM items WHERE file='c.jpg'"
    ).fetchone() == (None,)
    store.accept_suggestion(con, "c.jpg", "in_back")
    assert con.execute(
        "SELECT in_back FROM items WHERE file='c.jpg'"
    ).fetchone() == (0,)
