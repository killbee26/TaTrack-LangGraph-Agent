"""
test_graph.py
=============
End-to-end tests for the assembled graph, all offline: a scripted model, an
in-memory store, and a fake executor.

Most of these drive the graph into a specific failure and assert on how it
routes - or correctly refuses to. The routing rules are the part that used
to be a tangle of breaks and returns inside one function, and they are the
part most likely to be broken by a well-meaning change.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import pytest
from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.config import (EmbeddingSettings, FewShotSettings, LLMSettings,
                           Settings)
from nl2sql.embeddings.base import HashingEmbedder
from nl2sql.generate.llm import ScriptedLLM, TruncatedCompletion
from nl2sql.graph.build import build_graph, describe, run
from nl2sql.graph.deps import build_deps
from nl2sql.graph.state import PipelineState
from nl2sql.models import ExecutionResult, FailureKind
from nl2sql.schema.dictionary import DataDictionary
from nl2sql.schema.documents import DocumentBuilder
from nl2sql.vectorstore.memory import MemoryStore

GOOD = ("```sql\nSELECT c.id, c.in_first_name FROM candidates c "
        "WHERE c.deleted_at IS NULL\n```")
BAD_COLUMN = "```sql\nSELECT c.first_name FROM candidates c\n```"
DELETE = "```sql\nDELETE FROM candidates\n```"


class FakeExecutor:
    """Returns scripted ExecutionResults in order."""

    def __init__(self, results: list[ExecutionResult]):
        self.results = results
        self.calls: list[str] = []

    def execute(self, sql: str, params: Optional[dict] = None,
                row_limit: Optional[int] = None) -> ExecutionResult:
        self.calls.append(sql)
        return self.results[min(len(self.calls) - 1, len(self.results) - 1)]


def ok_result(rows: list[dict]) -> ExecutionResult:
    return ExecutionResult(ok=True, rows=rows,
                           columns=list(rows[0]) if rows else ["id"],
                           row_count=len(rows))


def fail_result(message: str, code: int) -> ExecutionResult:
    return ExecutionResult(ok=False, error=message, error_code=code,
                           terminal=code in (1045, 2006, 3024))


@pytest.fixture(scope="module")
def settings():
    return Settings(
        embedding=EmbeddingSettings(backend="hashing", query_instruction=""),
        fewshot=FewShotSettings(threshold=0.02),
        llm=LLMSettings(max_repairs=2),
    )


@pytest.fixture(scope="module")
def store(settings):
    dictionary = DataDictionary.load(settings.dictionary_glob)
    memory = MemoryStore(HashingEmbedder(settings.embedding))
    memory.upsert_documents(DocumentBuilder(dictionary).build_all())
    return memory


def make_app(settings, store, responses, executor=None, raises=None):
    deps = build_deps(settings, store=store,
                      llm=ScriptedLLM(responses, raises=raises),
                      executor=executor)
    return build_graph(deps, checkpointer=InMemorySaver()), deps


# --- happy paths -----------------------------------------------------------

def test_dry_run_succeeds_without_executing(settings, store):
    """A validated-but-unexecuted query is a success. Reporting it as
    failure conflates 'not run' with 'found nothing'."""
    executor = FakeExecutor([ok_result([{"id": 1}])])
    app, _ = make_app(settings, store, [GOOD], executor)
    out = run(app, "candidates", thread_id="dry", execute_sql=False)
    assert out.ok and out.attempts == 1
    assert executor.calls == []


def test_executes_and_returns_rows(settings, store):
    executor = FakeExecutor([ok_result([{"id": 1, "in_first_name": "Priya"}])])
    app, _ = make_app(settings, store, [GOOD], executor)
    out = run(app, "candidates", thread_id="rows")
    assert out.ok and out.row_count == 1 and not out.empty


def test_records_tables_and_examples(settings, store):
    app, _ = make_app(settings, store, [GOOD])
    out = run(app, "candidates with python", thread_id="meta",
              execute_sql=False)
    assert out.tables and out.example_ids


# --- repair ----------------------------------------------------------------

def test_repairs_hallucinated_column_before_touching_the_database(settings, store):
    executor = FakeExecutor([ok_result([{"id": 1}])])
    app, _ = make_app(settings, store, [BAD_COLUMN, GOOD], executor)
    out = run(app, "first names", thread_id="repair")
    assert out.ok and out.attempts == 2
    # The invalid SQL never reached the executor.
    assert len(executor.calls) == 1


def test_repair_prompt_carries_the_suggestion(settings, store):
    app, deps = make_app(settings, store, [BAD_COLUMN, GOOD])
    run(app, "first names", thread_id="suggest", execute_sql=False)
    assert "in_first_name" in deps.llm.calls[1][1]


def test_repairs_execution_error(settings, store):
    executor = FakeExecutor([fail_result("(1054, \"Unknown column\")", 1054),
                             ok_result([{"id": 7}])])
    app, _ = make_app(settings, store, [GOOD, GOOD], executor)
    out = run(app, "candidates", thread_id="exec-repair")
    assert out.ok and out.attempts == 2


def test_recovers_when_the_model_returns_prose(settings, store):
    app, _ = make_app(settings, store, ["I cannot help with that.", GOOD])
    out = run(app, "something vague", thread_id="prose", execute_sql=False)
    assert out.ok and out.attempts == 2


def test_respects_the_repair_budget(settings, store):
    app, _ = make_app(settings, store, [BAD_COLUMN] * 8)
    out = run(app, "first names", thread_id="budget", execute_sql=False)
    assert not out.ok
    assert out.attempts == 3, "1 initial + max_repairs"
    assert "Gave up" in out.error


# --- refusals --------------------------------------------------------------

def test_zero_rows_is_success_and_is_never_retried(settings, store):
    """The rule that matters most. Retrying on empty teaches the model to
    loosen filters until something returns."""
    executor = FakeExecutor([ok_result([])])
    app, deps = make_app(settings, store, [GOOD, GOOD], executor)
    out = run(app, "candidates with 40 years of rust", thread_id="empty")
    assert out.ok and out.empty and out.row_count == 0
    assert out.attempts == 1
    assert len(deps.llm.calls) == 1


def test_delete_is_fatal_and_never_reaches_the_executor(settings, store):
    executor = FakeExecutor([ok_result([])])
    app, _ = make_app(settings, store, [DELETE] * 3, executor)
    out = run(app, "remove all candidates", thread_id="delete")
    assert not out.ok
    assert out.attempts == 1, "a fatal failure must not burn the budget"
    assert executor.calls == []
    assert out.failure_kind is FailureKind.FATAL_VALIDATION


def test_terminal_execution_error_stops_immediately(settings, store):
    executor = FakeExecutor([fail_result("(1045, 'Access denied')", 1045)])
    app, _ = make_app(settings, store, [GOOD] * 3, executor)
    out = run(app, "candidates", thread_id="denied")
    assert not out.ok and out.attempts == 1
    assert "Access denied" in out.error


def test_truncation_does_not_retry(settings, store):
    """A truncated response truncates identically next time; the budget is
    the constraint, not the prompt."""
    app, _ = make_app(settings, store, [GOOD],
                      raises=[TruncatedCompletion("context full",
                                                  context_exhausted=True)])
    out = run(app, "candidates", thread_id="trunc", execute_sql=False)
    assert not out.ok and out.attempts == 1
    assert out.failure_kind is FailureKind.TRUNCATED


def test_llm_unreachable_is_reported_not_retried(settings, store):
    app, _ = make_app(settings, store, [GOOD],
                      raises=[RuntimeError("connection refused")])
    out = run(app, "candidates", thread_id="down", execute_sql=False)
    assert not out.ok and out.attempts == 1
    assert "connection refused" in out.error


# --- warnings & state ------------------------------------------------------

def test_advisory_warnings_reach_the_output(settings, store):
    app, _ = make_app(settings, store, [
        "```sql\nSELECT * FROM candidates WHERE deleted_at IS NULL\n```"])
    out = run(app, "everything", thread_id="warn", execute_sql=False)
    assert out.ok and any("SELECT *" in w for w in out.warnings)


def test_attempts_accumulate_in_state(settings, store):
    app, _ = make_app(settings, store, [BAD_COLUMN, GOOD])
    config = {"configurable": {"thread_id": "acc"}}
    app.invoke(PipelineState(question="q", execute=False), config)
    state = app.get_state(config).values
    assert [a["number"] if isinstance(a, dict) else a.number
            for a in state["attempts"]] == [1, 2]


# --- checkpointing ---------------------------------------------------------

def test_history_accumulates_across_turns(settings, store):
    app, _ = make_app(settings, store, [GOOD])
    for question in ("first question", "second question"):
        run(app, question, thread_id="convo", execute_sql=False)
    state = app.get_state({"configurable": {"thread_id": "convo"}}).values
    assert len(state["history"]) == 2


def test_follow_up_pins_the_previous_answers_tables():
    """"Break that down by client" names no jobs table; retrieving on it
    alone dropped `projects` and the answer came from the sales pipeline."""
    from nl2sql.graph.nodes import _pinned_tables
    from nl2sql.graph.state import ConversationTurn

    history = [ConversationTurn(question="how many active jobs are there",
                                tables=["projects", "project_statuses"])]
    follow_up = PipelineState(question="break that down by client",
                              history=history)
    assert _pinned_tables(follow_up) == ["projects", "project_statuses"]

    standalone = PipelineState(question="how many clients are in Mumbai",
                               history=history)
    assert _pinned_tables(standalone) == []


def test_turn_records_the_tables_the_sql_used():
    from nl2sql.models import Attempt, LinkedSchema, ValidationResult

    state = PipelineState(
        question="q",
        linked=LinkedSchema(question="q",
                            tables=["projects", "clients", "pipeline"]),
        attempts=[Attempt(number=1, validation=ValidationResult(
            ok=True, tables_used=["projects"]))])
    assert state.as_turn().tables == ["projects"]


def test_threads_are_isolated(settings, store):
    app, _ = make_app(settings, store, [GOOD])
    run(app, "alpha", thread_id="a", execute_sql=False)
    run(app, "beta", thread_id="b", execute_sql=False)
    a = app.get_state({"configurable": {"thread_id": "a"}}).values
    b = app.get_state({"configurable": {"thread_id": "b"}}).values
    assert a["question"] == "alpha" and b["question"] == "beta"
    assert len(a["history"]) == 1 and len(b["history"]) == 1


def test_rows_are_capped_before_checkpointing(settings, store):
    """Without a cap, a few hundred wide rows per turn turn conversation
    history into a data warehouse."""
    from nl2sql.graph.state import MAX_CHECKPOINTED_ROWS
    many = [{"id": i} for i in range(MAX_CHECKPOINTED_ROWS + 40)]
    executor = FakeExecutor([ok_result(many)])
    app, _ = make_app(settings, store, [GOOD], executor)
    run(app, "everyone", thread_id="big")
    state = app.get_state({"configurable": {"thread_id": "big"}}).values
    assert len(state["rows"]) == MAX_CHECKPOINTED_ROWS


def test_checkpoint_round_trips_without_serialisation_warnings(settings, store,
                                                               recwarn):
    app, _ = make_app(settings, store, [GOOD])
    run(app, "candidates", thread_id="serde", execute_sql=False)
    app.get_state({"configurable": {"thread_id": "serde"}})
    assert not [w for w in recwarn if "unregistered type" in str(w.message)]


# --- topology --------------------------------------------------------------

def test_graph_renders(settings, store):
    app, _ = make_app(settings, store, [GOOD])
    mermaid = describe(app)
    for name in ("normalize", "link_schema", "retrieve_examples", "generate",
                 "validate", "execute", "finalize"):
        assert name in mermaid


def test_no_edge_from_execute_back_to_execute(settings, store):
    """There must be no path that retries execution without regenerating -
    that would re-run identical SQL and expect a different answer."""
    app, _ = make_app(settings, store, [GOOD])
    mermaid = describe(app)
    assert "execute -.-> generate;" in mermaid
    assert "execute -.-> execute" not in mermaid