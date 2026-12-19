"""
test_ui_stream.py
==================
Tests for the SSE protocol adapter.

I built the chunk shapes here from memory of the AI SDK protocol - no web
access in this environment to confirm against current docs. These tests
lock down THIS project's contract (every chunk parses as JSON, has a
`type`, status/sql/result appear in the right order) so a protocol version
bump shows up as a specific, readable diff rather than a silent frontend
failure. They cannot verify the shapes match whatever AI SDK version you
actually install - only a real `useChat` run against this endpoint does
that.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import InMemorySaver

from nl2sql.api_stream.ui_stream import sse, stream_answer
from nl2sql.config import EmbeddingSettings, FewShotSettings, LLMSettings, Settings
from nl2sql.embeddings.base import HashingEmbedder
from nl2sql.generate.llm import ScriptedLLM
from nl2sql.graph.build import build_graph
from nl2sql.graph.deps import build_deps
from nl2sql.models import ExecutionResult
from nl2sql.schema.dictionary import DataDictionary
from nl2sql.schema.documents import DocumentBuilder
from nl2sql.vectorstore.memory import MemoryStore

GOOD = ("```sql\nSELECT c.id, c.in_first_name FROM candidates c "
        "WHERE c.deleted_at IS NULL\n```")
BAD_COLUMN = "```sql\nSELECT c.first_name FROM candidates c\n```"
DELETE = "```sql\nDELETE FROM candidates\n```"


class FakeExecutor:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def execute(self, sql, params=None, row_limit=None):
        self.calls.append(sql)
        return self.results[min(len(self.calls) - 1, len(self.results) - 1)]


def ok_result(rows):
    return ExecutionResult(ok=True, rows=rows,
                           columns=list(rows[0]) if rows else ["id"],
                           row_count=len(rows))


@pytest.fixture(scope="module")
def settings():
    return Settings(
        embedding=EmbeddingSettings(backend="hashing", query_instruction=""),
        fewshot=FewShotSettings(threshold=0.01),
        llm=LLMSettings(max_repairs=1),
    )


@pytest.fixture(scope="module")
def store(settings):
    dictionary = DataDictionary.load(settings.dictionary_glob)
    memory = MemoryStore(HashingEmbedder(settings.embedding))
    memory.upsert_documents(DocumentBuilder(dictionary).build_all())
    return memory


def make_app(settings, store, responses, executor=None):
    llm = ScriptedLLM(responses)
    deps = build_deps(settings, store=store, llm=llm, executor=executor)
    return build_graph(deps, checkpointer=InMemorySaver()), llm


async def _collect(agen):
    return [chunk async for chunk in agen]


def _parse(events: list[str]) -> list[dict]:
    """Extract the JSON payload from each `data: ...` line.

    Skips the trailing `[DONE]` sentinel, which the reference SDK's own
    stream writer emits after `finish` and which is not JSON - a real
    client's SSE parser does the same, switching on chunk `type` and
    treating `[DONE]` as an end-of-stream marker rather than a chunk.
    """
    payloads = []
    for event in events:
        if not event.startswith("data:"):
            continue
        raw = event[len("data:"):].strip()
        if raw == "[DONE]":
            continue
        payloads.append(json.loads(raw))
    return payloads


def run(coro):
    return asyncio.run(coro)


# --- protocol shape ----------------------------------------------------

def test_every_event_is_a_well_formed_sse_data_line():
    chunk = sse({"type": "start"})
    assert chunk.startswith("data: ") and chunk.endswith("\n\n")
    json.loads(chunk[len("data: "):].strip())  # must not raise


def test_stream_starts_and_finishes(settings, store):
    app, llm = make_app(settings, store, [GOOD], FakeExecutor([ok_result([{"id": 1}])]))
    events = _parse(run(_collect(
        stream_answer(app, "candidates", "t1", llm, execute=True))))
    assert events[0]["type"] == "start"
    assert events[-1]["type"] == "finish"


def test_status_updates_appear_for_graph_nodes(settings, store):
    app, llm = make_app(settings, store, [GOOD], FakeExecutor([ok_result([{"id": 1}])]))
    events = _parse(run(_collect(
        stream_answer(app, "candidates", "t2", llm, execute=True))))
    statuses = [e for e in events if e["type"] == "data-status"]
    assert statuses, "no progress was shown during the 40-65s generation wait"
    labels = {s["data"]["label"] for s in statuses}
    assert any("SQL" in l or "schema" in l for l in labels)


def test_sql_part_emitted_once_sql_exists(settings, store):
    app, llm = make_app(settings, store, [GOOD], FakeExecutor([ok_result([{"id": 1}])]))
    events = _parse(run(_collect(
        stream_answer(app, "candidates", "t3", llm, execute=True))))
    sql_parts = [e for e in events if e["type"] == "data-sql"]
    assert len(sql_parts) == 1
    assert "SELECT" in sql_parts[0]["data"]["sql"]


def test_sql_result_part_carries_rows_and_columns(settings, store):
    rows = [{"id": 1, "in_first_name": "Priya"}]
    app, llm = make_app(settings, store, [GOOD], FakeExecutor([ok_result(rows)]))
    events = _parse(run(_collect(
        stream_answer(app, "candidates", "t4", llm, execute=True))))
    result = next(e for e in events if e["type"] == "data-sql-result")
    assert result["data"]["row_count"] == 1
    assert result["data"]["rows"] == rows
    assert result["data"]["columns"] == ["id", "in_first_name"]


# --- ordering ------------------------------------------------------------

def test_sql_result_comes_before_the_summary_text(settings, store):
    """Table first, then the sentence about it - matches how a person
    reads a query result."""
    app, llm = make_app(settings, store, [GOOD, "the summary text"],
                        FakeExecutor([ok_result([{"id": 1}])]))
    events = _parse(run(_collect(
        stream_answer(app, "candidates", "t5", llm, execute=True))))
    result_index = next(i for i, e in enumerate(events)
                        if e["type"] == "data-sql-result")
    text_start_index = next(i for i, e in enumerate(events)
                            if e["type"] == "text-start")
    assert result_index < text_start_index


def test_summary_streams_as_multiple_text_deltas(settings, store):
    """The whole point: the frontend should see the summary arrive in
    pieces, not as one blob."""
    app, llm = make_app(settings, store, [GOOD, "a genuinely multi word summary"],
                        FakeExecutor([ok_result([{"id": 1}])]))
    events = _parse(run(_collect(
        stream_answer(app, "candidates", "t6", llm, execute=True))))
    deltas = [e for e in events if e["type"] == "text-delta"]
    assert len(deltas) > 1
    assert "".join(d["delta"] for d in deltas) == "a genuinely multi word summary"


def test_text_start_and_end_bracket_the_deltas_with_matching_id(settings, store):
    app, llm = make_app(settings, store, [GOOD, "hi"],
                        FakeExecutor([ok_result([{"id": 1}])]))
    events = _parse(run(_collect(
        stream_answer(app, "candidates", "t7", llm, execute=True))))
    start = next(e for e in events if e["type"] == "text-start")
    end = next(e for e in events if e["type"] == "text-end")
    assert start["id"] == end["id"]


# --- failure paths ---------------------------------------------------------

def test_fatal_validation_ends_the_stream_without_a_summary(settings, store):
    """A DELETE never reaches execution, so there is nothing to
    summarise - the stream should end right after the failure status."""
    app, llm = make_app(settings, store, [DELETE], FakeExecutor([ok_result([])]))
    events = _parse(run(_collect(
        stream_answer(app, "delete stuff", "t8", llm, execute=True))))
    assert not [e for e in events if e["type"] == "text-delta"]
    failed = next(e for e in events
                 if e["type"] == "data-status" and e["data"].get("node") == "failed")
    assert failed["data"]["failure_kind"] == "fatal_validation"
    assert events[-1]["type"] == "finish"


def test_empty_result_still_gets_a_summary(settings, store):
    """Zero rows is success, not failure - the summary phase must still
    run and say so, per the fallback/prompt rules in summarize.py."""
    app, llm = make_app(settings, store, [GOOD, "No records matched."],
                        FakeExecutor([ok_result([])]))
    events = _parse(run(_collect(
        stream_answer(app, "candidates with 40 years rust", "t9", llm,
                     execute=True))))
    result = next(e for e in events if e["type"] == "data-sql-result")
    assert result["data"]["empty"] is True
    assert [e for e in events if e["type"] == "text-delta"]


def test_dry_run_has_no_result_part_and_no_summary(settings, store):
    app, llm = make_app(settings, store, [GOOD])
    events = _parse(run(_collect(
        stream_answer(app, "candidates", "t10", llm, execute=False))))
    assert not [e for e in events if e["type"] == "data-sql-result"]
    assert not [e for e in events if e["type"] == "text-delta"]
    assert events[-1]["type"] == "finish"
    # SQL should still be shown even though nothing executed.
    assert [e for e in events if e["type"] == "data-sql"]


def test_repair_shows_only_the_final_valid_sql(settings, store):
    """Streaming the bad first attempt's SQL then silently replacing it
    with the fix would be confusing - nothing in the UI explains why the
    query changed. Exactly one data-sql part, and it must be the version
    that actually validated."""
    app, llm = make_app(settings, store, [BAD_COLUMN, GOOD],
                        FakeExecutor([ok_result([{"id": 1}])]))
    events = _parse(run(_collect(
        stream_answer(app, "first names", "t11", llm, execute=True))))
    sql_parts = [e for e in events if e["type"] == "data-sql"]
    assert len(sql_parts) == 1
    assert sql_parts[0]["data"]["sql"] == GOOD.split("```sql\n")[1].split("\n```")[0]