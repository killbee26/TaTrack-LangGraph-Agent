"""
nodes.py
========
One function per pipeline stage. Each takes `(state, deps)` and returns a
partial state update.

Every node is wrapped with `@node(PipelineState)`. That is not decoration -
LangGraph discards returned keys the state model does not declare, silently,
and the decorator is the only thing that turns that into an error. See
`node.py` for why a Pydantic state model does not do it by itself.

Nodes never raise for expected failures
---------------------------------------
A model returning prose, a hallucinated column, MySQL rejecting a query:
these are normal outcomes of asking a language model for SQL. They are
recorded in `failure_kind` and routed by the edges. An exception would
abandon the checkpoint mid-run and lose the attempt history that makes the
failure diagnosable.

Genuine bugs - a missing dependency, an unserialisable value - still raise.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from ..generate.executor import is_repairable
from ..generate.llm import TruncatedCompletion, extract_sql
from ..generate.prompt import (
    build_generation_prompt,
    build_repair_prompt,
    looks_like_follow_up,
)
from ..models import Attempt, FailureKind
from .deps import Deps
from .node import node
from .state import PipelineState, record_attempt

logger = logging.getLogger(__name__)


@node(PipelineState)
def normalize(state: PipelineState, deps: Deps) -> dict[str, Any]:
    """Mask user literals so example retrieval matches on structure."""
    return {"normalized": deps.normalizer.normalize(state.question)}


@node(PipelineState)
def link_schema(state: PipelineState, deps: Deps) -> dict[str, Any]:
    """Retrieve and prune the schema into a mini-DDL."""
    linked = deps.linker.link(
        state.question,
        instruction=deps.settings.embedding.query_instruction or None,
        pinned=_pinned_tables(state),
    )
    logger.info("Linked %d tables (~%d tokens): %s",
                len(linked.tables), linked.estimated_tokens(),
                ", ".join(linked.tables))
    return {"linked": linked}


def _pinned_tables(state: PipelineState) -> list[str]:
    """Tables a follow-up must keep from the previous answer.

    A follow-up rarely names the tables its answer needs. "Break that down
    by client" after "how many active jobs are there" mentions clients and
    nothing else, so retrieving on it alone dropped `projects` and
    `project_statuses` - the model then had no jobs table and answered from
    the sales pipeline. Prefixing the previous question to the search text
    was tried first and added noise instead ("active ... client" pulled in
    `client_statuses`); pinning the tables the previous SQL used is exact.
    """
    if state.history and looks_like_follow_up(state.question):
        return list(state.history[-1].tables)
    return []


@node(PipelineState)
def retrieve_examples(state: PipelineState, deps: Deps) -> dict[str, Any]:
    """Find similar authored Question -> Thought -> SQL pairs."""
    if deps.few_shot is None:
        return {}
    linked_tables = state.linked.tables if state.linked else None
    block = deps.few_shot.build_block(state.question,
                                      linked_tables=linked_tables)
    return {"few_shot": block}


@node(PipelineState)
def generate(state: PipelineState, deps: Deps) -> dict[str, Any]:
    """Ask the model for SQL.

    Builds the initial prompt on the first pass and a repair prompt after a
    failure. Which one is decided by `failure_kind` rather than by a
    separate node, so the loop stays a single cycle in the graph.
    """
    schema_context = state.linked.to_prompt_context() if state.linked else ""
    attempt_number = state.attempt_number + 1

    if state.failure_kind is FailureKind.NONE:
        few_shot_block = state.few_shot.prompt_block if state.few_shot else ""
        prompt = build_generation_prompt(
            state.question, schema_context, few_shot_block,
            history_context=_history_context(
                state, deps.settings.api.history_turns_in_prompt))
    else:
        prompt = build_repair_prompt(state.question, schema_context,
                                     state.sql or state.raw_completion[:500],
                                     state.failure, attempt_number - 1)

    started = time.time()
    try:
        completion = deps.llm.complete(prompt.system, prompt.user)
    except TruncatedCompletion as exc:
        # Not repairable by re-prompting: the budget is the constraint, and
        # another attempt truncates identically.
        return {
            "attempt_number": attempt_number,
            "raw_completion": exc.partial,
            "failure_kind": FailureKind.TRUNCATED,
            "failure": str(exc),
            "error": str(exc),
            "attempts": record_attempt(state.attempts, Attempt(number=attempt_number,
                                 raw_completion=exc.partial,
                                 failure_kind=FailureKind.TRUNCATED,
                                 failure=str(exc),
                                 llm_ms=int((time.time() - started) * 1000))),
        }
    except Exception as exc:
        message = f"LLM call failed: {exc}"
        return {
            "attempt_number": attempt_number,
            "failure_kind": FailureKind.LLM_ERROR,
            "failure": message,
            "error": message,
            "attempts": record_attempt(state.attempts, Attempt(number=attempt_number,
                                 failure_kind=FailureKind.LLM_ERROR,
                                 failure=message,
                                 llm_ms=int((time.time() - started) * 1000))),
        }

    llm_ms = int((time.time() - started) * 1000)
    sql = extract_sql(completion)

    if not sql:
        # Quote what the model DID say. "No SQL found" alone sends you
        # debugging the prompt when the answer is often in the first line.
        preview = " ".join(completion.split())[:200] or "(empty response)"
        message = (f'No SELECT found in the response. The model returned: '
                   f'"{preview}" - respond with ONLY a ```sql block.')
        return {
            "attempt_number": attempt_number,
            "raw_completion": completion,
            "failure_kind": FailureKind.NO_SQL,
            "failure": message,
            "attempts": record_attempt(state.attempts, Attempt(number=attempt_number,
                                 raw_completion=completion,
                                 failure_kind=FailureKind.NO_SQL,
                                 failure=message, llm_ms=llm_ms)),
        }

    return {
        "attempt_number": attempt_number,
        "sql": sql,
        "raw_completion": completion,
        "failure_kind": FailureKind.NONE,
        "failure": "",
        "attempts": record_attempt(state.attempts, Attempt(number=attempt_number, sql=sql,
                             raw_completion=completion, llm_ms=llm_ms)),
    }


def _history_context(state: PipelineState, turns: int) -> str:
    """Render recent turns so follow-ups resolve.

    "Now filter that to Bengaluru" is meaningless without knowing what
    "that" was. Only the question and the SQL are included - not the rows.
    The rows are what the previous answer WAS; the SQL is what the model
    needs to modify, and it is two orders of magnitude smaller.

    Empty when there is no history, so a standalone question pays nothing.
    """
    if not state.history or turns <= 0:
        return ""
    recent = state.history[-turns:]
    lines = ["Earlier in this conversation:"]
    for turn in recent:
        lines.append(f"  Q: {turn.question}")
        if turn.sql:
            compact = " ".join(turn.sql.split())
            lines.append(f"  SQL: {compact}")
            lines.append(f"  -> {turn.row_count} rows")
    # No hedge here. The closing instruction decides whether to build on
    # this, based on whether the question carries a follow-up cue - putting
    # "ignore this if independent" in the block itself gave the model an
    # easy out it took even when the question plainly was a follow-up.
    return "\n".join(lines)


@node(PipelineState)
def validate(state: PipelineState, deps: Deps) -> dict[str, Any]:
    """Check the SQL against the dictionary before any execution."""
    if not state.sql:
        return {}

    result = deps.validator.validate(state.sql)
    if result.ok:
        return {"failure_kind": FailureKind.NONE, "failure": "",
                "warnings": result.warnings}

    kind = (FailureKind.FATAL_VALIDATION if result.fatal
            else FailureKind.VALIDATION)
    return {
        "failure_kind": kind,
        "failure": result.error_text(),
        # A fatal failure ends the run, so surface it as the error now.
        "error": result.error_text() if result.fatal else "",
        "warnings": result.warnings,
        # Amend the attempt `generate` created - see merge_attempts. Without
        # this the debug log shows every attempt as successful even when the
        # validator rejected it.
        "attempts": record_attempt(state.attempts, Attempt(number=state.attempt_number, sql=state.sql,
                             validation=result, failure_kind=kind,
                             failure=result.error_text())),
    }


@node(PipelineState)
def execute(state: PipelineState, deps: Deps) -> dict[str, Any]:
    """Run the query.

    A zero-row result is SUCCESS. Retrying on empty would teach the model,
    within a single question, to loosen filters until something came back -
    turning "no candidates with 30 years of Rust" into a confident, well
    formatted, wrong list.
    """
    if deps.executor is None or not state.execute:
        return {"ok": True, "executed": False}

    result = deps.executor.execute(state.sql, params=state.params)

    if result.ok:
        # Cap what gets checkpointed. The full set is in `execution`.
        cap = deps.settings.api.max_checkpointed_rows
        return {
            "ok": True,
            "executed": True,
            "execution": result,
            "rows": result.rows[:cap],
            "columns": result.columns,
            "row_count": result.row_count,
            "truncated": result.truncated,
            "empty": result.empty,
            "failure_kind": FailureKind.NONE,
        }

    terminal = result.terminal or not is_repairable(result.error_code)
    kind = (FailureKind.TERMINAL_EXECUTION if terminal
            else FailureKind.EXECUTION)
    return {
        "executed": True,
        "execution": result,
        "failure_kind": kind,
        "failure": result.error,
        "error": result.error if terminal else "",
        "attempts": record_attempt(state.attempts, Attempt(number=state.attempt_number, sql=state.sql,
                             execution=result, failure_kind=kind,
                             failure=result.error)),
    }


@node(PipelineState)
def finalize(state: PipelineState, deps: Deps) -> dict[str, Any]:
    """Record the turn and settle the final error message.

    A separate node rather than logic inside `execute`, because every
    terminating path passes through here - success, fatal validation, and
    exhausted budget alike - so the history is written exactly once.
    """
    update: dict[str, Any] = {}

    # A dry run skips the execute node, which was the only place `ok` got
    # set - so a perfectly valid unexecuted query reported failure. Every
    # terminating path passes through here, so settling it here covers all
    # of them.
    succeeded = (state.ok
                 or (bool(state.sql)
                     and state.failure_kind is FailureKind.NONE
                     and not state.error))
    if succeeded and not state.ok:
        update["ok"] = True

    if not succeeded and not state.error:
        budget = deps.settings.llm.max_repairs + 1
        if len(state.attempts) >= budget:
            update["error"] = (
                f"Gave up after {len(state.attempts)} attempts. Last failure: "
                f"{state.failure}")
        else:
            update["error"] = state.failure or "Unknown failure"

    turn = state.as_turn()
    turn.ok = succeeded and not update.get("error")
    update["history"] = [turn]
    return update