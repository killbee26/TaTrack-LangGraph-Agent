"""
test_state.py
=============
Tests for the graph state contract. These guard two properties that are
easy to break and hard to notice:

  * `attempts` APPENDS across repair iterations. With default replace
    semantics the pipeline still returns the right answer while quietly
    discarding every attempt but the last, so nothing fails - you just
    lose the ability to debug a repair loop.

  * An undeclared state write RAISES. LangGraph discards unknown keys
    before validation, which is the original silent-state-loss bug. The
    @node decorator is the only thing standing between us and its return.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.graph.node import (UndeclaredStateField,
                               build_checkpoint_serde, node)
from nl2sql.graph.state import (GraphOutput, PipelineState,
                                MAX_CHECKPOINTED_ROWS, record_attempt)
from nl2sql.models import Attempt, FailureKind


@node(PipelineState)
def _generate(state: PipelineState) -> dict:
    n = state.attempt_number + 1
    return {"attempt_number": n, "sql": f"SELECT {n}",
            # Explicit list-building, matching the real nodes. `attempts`
            # has replace semantics so a reducer cannot silently clear it
            # between questions.
            "attempts": record_attempt(state.attempts,
                                       Attempt(number=n, sql=f"SELECT {n}"))}


@node(PipelineState)
def _check(state: PipelineState) -> dict:
    if state.attempt_number < 3:
        return {"failure_kind": FailureKind.VALIDATION, "failure": "bad column"}
    return {"ok": True, "failure_kind": FailureKind.NONE, "row_count": 7}


def _loop_app(checkpointer=None):
    graph = StateGraph(PipelineState)
    graph.add_node("generate", _generate)
    graph.add_node("check", _check)
    graph.add_edge(START, "generate")
    graph.add_edge("generate", "check")
    graph.add_conditional_edges(
        "check",
        lambda s: "generate" if s.failure_kind.repairable else END,
        {"generate": "generate", END: END},
    )
    return graph.compile(checkpointer=checkpointer)


def test_attempts_accumulate_across_repairs():
    final = _loop_app().invoke(PipelineState(question="q"))
    state = PipelineState.model_validate(final)
    assert [a.number for a in state.attempts] == [1, 2, 3]


def test_loop_terminates_on_non_repairable():
    final = _loop_app().invoke(PipelineState(question="q"))
    assert PipelineState.model_validate(final).ok


def test_undeclared_field_raises():
    @node(PipelineState)
    def bad(state: PipelineState) -> dict:
        return {"linkedd_schema": "oops"}

    with pytest.raises(UndeclaredStateField, match="does not declare"):
        bad(PipelineState(question="q"))


def test_undeclared_field_suggests_correction():
    @node(PipelineState)
    def bad(state: PipelineState) -> dict:
        return {"row_counts": 5}

    with pytest.raises(UndeclaredStateField, match="did you mean 'row_count'"):
        bad(PipelineState(question="q"))


def test_node_rejects_non_dict_return():
    @node(PipelineState)
    def bad(state: PipelineState):
        return ["not", "a", "dict"]

    with pytest.raises(TypeError, match="expected a dict"):
        bad(PipelineState(question="q"))


def test_node_allows_empty_return():
    @node(PipelineState)
    def noop(state: PipelineState) -> dict:
        return {}

    assert noop(PipelineState(question="q")) == {}


def test_checkpoint_round_trip_preserves_attempts():
    app = _loop_app(InMemorySaver())
    config = {"configurable": {"thread_id": "t-round-trip"}}
    app.invoke(PipelineState(question="q"), config)
    snapshot = app.get_state(config)
    assert len(snapshot.values["attempts"]) == 3
    assert snapshot.next == ()


def test_separate_threads_do_not_share_state():
    app = _loop_app(InMemorySaver())
    app.invoke(PipelineState(question="first"), {"configurable": {"thread_id": "a"}})
    app.invoke(PipelineState(question="second"), {"configurable": {"thread_id": "b"}})
    a = app.get_state({"configurable": {"thread_id": "a"}}).values
    b = app.get_state({"configurable": {"thread_id": "b"}}).values
    assert a["question"] == "first"
    assert b["question"] == "second"


def test_cap_rows_bounds_checkpoint_size():
    state = PipelineState(
        question="q",
        rows=[{"id": i} for i in range(MAX_CHECKPOINTED_ROWS + 25)],
    )
    assert len(state.cap_rows().rows) == MAX_CHECKPOINTED_ROWS


def test_empty_is_distinct_from_failure():
    """Zero rows is a correct answer, not an error. Conflating them is how a
    pipeline learns to loosen filters until something comes back."""
    state = PipelineState(question="q", ok=True, executed=True,
                          empty=True, row_count=0)
    assert state.ok and state.empty
    assert "no records match" in state.summary()


def test_dry_run_is_not_reported_as_zero_rows():
    """A validated-but-unexecuted run has row_count 0 too. Saying "0 rows"
    reads as "found nothing" when the database was never queried."""
    state = PipelineState(question="q", ok=True, executed=False, sql="SELECT 1")
    assert "not executed" in state.summary()
    assert "0 rows" not in state.summary()


def test_graph_output_narrows_state():
    state = PipelineState(question="q", ok=True, sql="SELECT 1", row_count=3)
    output = GraphOutput.from_state(state)
    assert output.row_count == 3 and output.attempts == 0
    assert "params" not in output.model_dump()


# --- checkpoint serialisation ----------------------------------------------

def test_serde_allowlist_is_explicit_not_permissive():
    """The default msgpack allowlist is `True` - "allow everything, but
    warn" - and merging an explicit list into it is a no-op. That is why
    the documented `checkpointer.with_allowlist(...)` route silently did
    nothing; it returns the checkpointer unchanged. The serializer has to
    be constructed with the allowlist instead."""
    serde = build_checkpoint_serde(PipelineState)
    assert serde is not None
    assert serde._allowed_msgpack_modules is not True, (
        "a permissive allowlist means the warnings can never be suppressed")


def test_serde_allowlist_covers_state_types():
    serde = build_checkpoint_serde(PipelineState)
    names = {entry[-1] for entry in serde._allowed_msgpack_modules
             if isinstance(entry, tuple)}
    for expected in ("PipelineState", "ConversationTurn", "Attempt",
                     "LinkedSchema", "FewShotBlock", "NormalizedQuery",
                     "ExecutionResult", "FailureKind"):
        assert expected in names, f"{expected} missing from the allow-list"


def test_no_unregistered_type_messages_across_turns(caplog):
    """These arrive on the LOG channel, not as Python warnings.

    An earlier version of this test used pytest's `recwarn` and passed
    while seven messages were being emitted every run - it was watching a
    channel nothing wrote to. Checking the wrong stream is worse than not
    checking: it reads as coverage.
    """
    app = _loop_app(InMemorySaver())
    config = {"configurable": {"thread_id": "serde-log"}}
    with caplog.at_level("WARNING"):
        app.invoke(PipelineState(question="first"), config)
        app.invoke(PipelineState(question="second"), config)
    offenders = [r.getMessage() for r in caplog.records
                 if "unregistered type" in r.getMessage()]
    assert not offenders, offenders


# --- attempt merging -------------------------------------------------------

def test_record_attempt_amends_rather_than_duplicating():
    """`generate` records an Attempt before validation runs, so validate and
    execute must be able to fill in the outcome. A plain operator.add
    reducer appended a second record instead, and --debug then showed every
    attempt as successful even when the validator rejected it.
    """
    from nl2sql.models import ValidationResult

    created = [Attempt(number=1, sql="SELECT bad FROM candidates", llm_ms=900)]
    outcome = Attempt(number=1, sql="SELECT bad FROM candidates",
                      failure_kind=FailureKind.VALIDATION,
                      failure="Column `bad` does not exist",
                      validation=ValidationResult(ok=False,
                                                  errors=["Column `bad`"]))
    merged = record_attempt(created, outcome)
    assert len(merged) == 1
    assert merged[0].failure_kind is FailureKind.VALIDATION
    # The amendment must not erase what generate recorded.
    assert merged[0].llm_ms == 900


def test_a_new_attempt_number_appends():
    merged = record_attempt([Attempt(number=1, sql="a")],
                            Attempt(number=2, sql="b"))
    assert [a.number for a in merged] == [1, 2]


def test_merge_preserves_nested_model_types():
    """model_dump would flatten ValidationResult into a dict and pydantic
    would warn on serialisation instead of failing outright."""
    from nl2sql.models import ValidationResult

    merged = record_attempt(
        [Attempt(number=1, sql="x")],
        Attempt(number=1, validation=ValidationResult(ok=False,
                                                      errors=["e"])))
    assert isinstance(merged[0].validation, ValidationResult)


# --- per-question isolation ------------------------------------------------

def test_new_question_does_not_inherit_the_previous_attempts():
    """The bug that cost the most time today.

    `attempts` used a reducer, and a reducer channel cannot be cleared by
    passing a new value - LangGraph feeds the input through the reducer, so
    `attempts=[]` merges rather than replaces. On a checkpointed thread
    every question inherited the previous ones, and asking four questions
    in sequence reported "Attempts: 4" on the fourth, each entry being the
    SQL for a DIFFERENT question. It read exactly like a repair loop that
    had taken four tries, and was diagnosed as one for several rounds.
    """
    from nl2sql.graph.state import fresh_question_state

    app = _loop_app(InMemorySaver())
    config = {"configurable": {"thread_id": "isolate"}}
    app.invoke(fresh_question_state("first"), config)
    first = app.get_state(config).values
    app.invoke(fresh_question_state("second"), config)
    second = app.get_state(config).values

    assert len(first["attempts"]) == 3, "the repair loop still runs"
    assert len(second["attempts"]) == 3, "and does not accumulate the prior turn"
    assert second["question"] == "second"


def test_history_is_not_in_the_per_question_reset():
    """The whole point of a thread. `history` must survive a new question
    while every per-question field is cleared.

    Asserted on the field list rather than by running the graph, because
    the minimal test graph here has no `finalize` node and so never writes
    history - `test_history_accumulates_across_turns` in test_graph.py
    covers the end-to-end behaviour.
    """
    from nl2sql.graph.state import PER_QUESTION_FIELDS, fresh_question_state

    assert "history" not in PER_QUESTION_FIELDS
    assert "attempts" in PER_QUESTION_FIELDS
    assert "sql" in PER_QUESTION_FIELDS

    update = fresh_question_state("q")
    assert "history" not in update
    assert update["attempts"] == [] and update["sql"] == ""