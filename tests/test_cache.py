"""Guarded SQL and vision suggestion cache tests.

- Scripted fake models count their calls: no photos, no API key.
- DiskCache survives a restart and a half-written line; every key part
  matters; Usage reads token counts from the reply.
- ask: a repeat question skips the model but re-runs on new data; a new
  schema or model misses; refusals and rejected SQL are not cached; a
  tampered entry is guarded again.
- Second reader: a value and an explicit null are kept, implausible
  answers are asked again, a retaken photo or a new model misses.
"""

from types import SimpleNamespace

import pytest
from test_bridge import ROWS

from shelfcount import ask, llm_cache, second_reader, store


@pytest.fixture
def con():
    c = store.connect(":memory:")
    store.ingest(c, ROWS)
    return c


class CountingSQL:
    """Answers every prompt with the next scripted SQL and counts calls."""

    def __init__(self, *answers, model="fake-sql"):
        self.answers, self.calls, self.model = list(answers), 0, model

    def complete(self, system, user, max_tokens=400):
        self.calls += 1
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


EXCESS = "SELECT item, in_back - fit AS excess FROM flags WHERE excess_backstock"


# ----------------------------------------------------------------------
# DISK CACHE AND USAGE
# ----------------------------------------------------------------------


def test_disk_cache_survives_a_restart_and_a_half_written_line(tmp_path):
    path = tmp_path / "c.jsonl"
    cache = llm_cache.DiskCache(str(path))
    cache.put("k", "SELECT 1")
    with open(path, "a") as f:
        f.write('{"key": "k2", "val')  # a crash mid-write
    again = llm_cache.DiskCache(str(path))
    assert again.get("k") == "SELECT 1" and again.get("k2") is None
    assert (again.hits, again.misses) == (1, 1)


def test_every_part_of_the_key_matters():
    key = llm_cache.DiskCache.key
    base = key("model-a", "v1", "question")
    assert base == key("model-a", "v1", "question")
    assert base != key("model-b", "v1", "question")
    assert base != key("model-a", "v2", "question")
    assert base != key("model-a", "v1", "question?")


def test_usage_reads_token_counts_from_the_reply():
    usage = llm_cache.Usage()
    reply = SimpleNamespace(
        usage=SimpleNamespace(input_tokens=120, output_tokens=30)
    )
    usage.add(reply, 0.8)
    usage.add(reply, 0.4)
    assert (usage.calls, usage.input_tokens, usage.output_tokens) == (2, 240, 60)
    assert usage.summary().endswith("median 0.80 s")


# ----------------------------------------------------------------------
# ASK: CACHED SQL, FRESH ROWS
# ----------------------------------------------------------------------


def test_repeat_question_skips_the_model_but_reruns_on_new_data(con):
    cache, llm = llm_cache.DiskCache(), CountingSQL(EXCESS)
    sql, df = ask.ask("what's overstocked?", ask.sandbox(con), llm, cache)
    assert llm.calls == 1 and df["excess"][0] == 25
    # new counts, same schema: the cached SQL runs against current data
    store.ingest(con, [{**ROWS[0], "in_back": "40"}])
    sql2, df2 = ask.ask("what's  overstocked? ", ask.sandbox(con), llm, cache)
    assert llm.calls == 1 and sql2 == sql and df2["excess"][0] == 32
    assert cache.hits == 1


def test_schema_or_model_change_misses(con):
    cache, llm = llm_cache.DiskCache(), CountingSQL(EXCESS)
    ask.ask("what's overstocked?", ask.sandbox(con), llm, cache)
    box = ask.sandbox(con)
    box.execute("ALTER TABLE items ADD COLUMN aisle VARCHAR")
    ask.ask("what's overstocked?", box, llm, cache)
    assert llm.calls == 2
    other = CountingSQL(EXCESS, model="fake-sql-2")
    ask.ask("what's overstocked?", ask.sandbox(con), other, cache)
    assert other.calls == 1


def test_only_repaired_sql_is_cached_never_the_rejected_one(con):
    cache = llm_cache.DiskCache()
    llm = CountingSQL("SELECT * FROM readings", EXCESS)
    ask.ask("what's overstocked?", ask.sandbox(con), llm, cache)
    assert llm.calls == 2 and list(cache.data.values()) == [ask.guard(EXCESS)]
    ask.ask("what's overstocked?", ask.sandbox(con), llm, cache)
    assert llm.calls == 2


def test_a_refusal_is_not_cached(con):
    cache = llm_cache.DiskCache()
    llm = CountingSQL("DELETE FROM readings")
    for _ in range(2):
        with pytest.raises(ask.UnsafeSQLError):
            ask.ask("delete the queue", ask.sandbox(con), llm, cache)
    assert llm.calls == 4 and cache.data == {}


def test_a_tampered_cache_entry_is_guarded_again(con, tmp_path):
    path = str(tmp_path / "ask.jsonl")
    llm = CountingSQL(EXCESS)
    ask.ask("what's overstocked?", ask.sandbox(con), llm, llm_cache.DiskCache(path))
    lines = open(path).read().replace(ask.guard(EXCESS), "DROP TABLE items")
    open(path, "w").write(lines)
    sql, df = ask.ask(
        "what's overstocked?", ask.sandbox(con), llm, llm_cache.DiskCache(path)
    )
    assert llm.calls == 2 and sql == ask.guard(EXCESS)


# ----------------------------------------------------------------------
# SECOND READER: ONE ANSWER PER (IMAGE, FIELD)
# ----------------------------------------------------------------------


class CountingVision:
    def __init__(self, answer, model="fake-vision"):
        self.answer, self.calls, self.model = answer, [], model

    def read(self, image_b64, fields):
        self.calls.append(sorted(fields))
        return self.answer


@pytest.fixture
def images(monkeypatch):
    """Each photo's "image" is its name plus a version you can bump."""
    version = {}
    monkeypatch.setattr(
        second_reader,
        "photo_b64",
        lambda p: f"{p.name}:{version.get(p.name, 1)}",
    )
    return version


def test_rerun_pays_nothing_for_answers_it_has(con, images):
    cache = llm_cache.DiskCache()
    reader = CountingVision('{"dpci": "284-00-0001", "in_back": null}')
    second_reader.suggest(con, reader, cache=cache)
    assert reader.calls == [["dpci"], ["dpci", "in_back"]]
    second_reader.suggest(con, reader, cache=cache)
    assert len(reader.calls) == 2  # a value and an explicit null are both kept
    q = store.queue(con).set_index(["file", "field"])
    assert q.loc[("b.jpg", "dpci"), "suggested"] == "284-00-0001"


def test_implausible_answers_are_asked_again(con, images):
    cache = llm_cache.DiskCache()
    reader = CountingVision('{"dpci": "284-00-0001", "in_back": "lots"}')
    second_reader.suggest(con, reader, cache=cache)
    second_reader.suggest(con, reader, cache=cache)
    assert reader.calls[2:] == [["in_back"]]  # only the field that failed


def test_new_image_or_new_model_misses(con, images):
    cache = llm_cache.DiskCache()
    reader = CountingVision('{"dpci": "284-00-0001", "in_back": "3"}')
    second_reader.suggest(con, reader, cache=cache)
    images["c.jpg"] = 2  # the photo was retaken
    second_reader.suggest(con, reader, cache=cache)
    assert reader.calls[2:] == [["dpci", "in_back"]]
    other = CountingVision(reader.answer, model="fake-vision-2")
    second_reader.suggest(con, other, cache=cache)
    assert len(other.calls) == 2


@pytest.mark.parametrize(
    "make", [ask.ClaudeClient, second_reader.ClaudeVision]
)
def test_clients_without_a_key_are_refused_up_front(monkeypatch, make):
    # newer SDKs build a keyless client and fail on every call instead
    pytest.importorskip("anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="API key"):
        make()


class _FakeMessages:
    """Records the keyword arguments of messages.create."""

    def __init__(self):
        self.sent = {}

    def create(self, **kwargs):
        self.sent = kwargs
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"ok": 1}')],
            usage=SimpleNamespace(input_tokens=3, output_tokens=2),
        )


def test_requests_turn_thinking_off_and_send_no_sampling_settings():
    # thinking counts against max_tokens; current models reject temperature
    for make, call in (
        (ask.ClaudeClient, lambda c: c.complete("s", "u")),
        (second_reader.ClaudeVision, lambda c: c.read("aGk=", ["dpci"])),
    ):
        client = make.__new__(make)
        fake = _FakeMessages()
        client._c = SimpleNamespace(messages=fake)
        client.model, client.usage = "m", llm_cache.Usage()
        call(client)
        sent = fake.sent
        assert sent["thinking"] == {"type": "disabled"}
        assert not {"temperature", "top_p", "top_k"} & set(sent)
