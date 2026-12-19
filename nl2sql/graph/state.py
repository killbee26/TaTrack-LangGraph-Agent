"""
state.py
========
The LangGraph state: every value that flows between nodes.

Why this file is the important one
----------------------------------
In the original agent, one of the six root-cause bugs was state silently
vanishing. A node returned a field that had not been declared as a channel,
LangGraph dropped it, and the next node read a default instead. No
exception, no warning - just an agent that behaved as though a step had
never run.

A Pydantic state model does NOT close that hole on its own. This was worth
checking rather than assuming, and the assumption turned out to be wrong:
LangGraph filters a node's returned dict against the known channels BEFORE
the state schema sees it, so unknown keys are discarded upstream of
validation and `extra="forbid"` never fires. Verified directly - a node
returning `{"typo_field": ...}` runs cleanly and the value is gone.

What Pydantic DOES buy here is typed, self-documenting state and validation
of the values that do get through. The undeclared-field problem is solved
separately by the `@node` decorator in `node.py`, which compares each
node's returned keys against this model's fields and raises on a mismatch.
Every node in this graph is wrapped with it; that is not optional.

Any new value a node needs to pass along MUST be added here first.

Reducers
--------
By default a node's return value REPLACES a channel. That is right for most
fields - the second `LinkedSchema` supersedes the first. It is wrong for
`attempts`, where each repair round should append rather than overwrite, so
that field carries an `add` reducer and the retry history survives.

Getting that backwards is subtle: with replace semantics the loop still
"works", the final answer is still correct, and you simply lose the record
of what was tried. That is invisible until you need to debug a repair that
went in circles.

Checkpointing
-------------
State is persisted per `thread_id`, which is what makes follow-up questions
possible ("now filter that to Bengaluru"). Two consequences shape the design:

  1. Everything here must be JSON-serialisable. Pydantic models are; live
     database connections, compiled regexes, and loaded embedding models are
     not. Those live in `deps.py` and are injected at graph construction,
     never stored in state.

  2. Rows fetched from MySQL are persisted too. A question returning 500
     candidate records writes 500 records into the checkpoint table. The
     `rows` field is capped for that reason - see `MAX_CHECKPOINTED_ROWS`.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from ..models import (
    Attempt,
    ExecutionResult,
    FailureKind,
    FewShotBlock,
    LinkedSchema,
    NormalizedQuery,
)

#: Rows kept in checkpointed state. The full result set still reaches the
#: caller in the node's return value; this bounds only what gets written to
#: the checkpoint table. Without a cap, a few hundred wide candidate rows
#: per turn turns conversation history into a data warehouse.
MAX_CHECKPOINTED_ROWS = 50


#: Fields belonging to ONE question rather than to the conversation.
#: Everything here is cleared when a new question starts on an existing
#: thread; `history` and `question` are deliberately absent.
PER_QUESTION_FIELDS = (
    "attempts", "normalized", "linked", "few_shot", "attempt_number", "sql",
    "raw_completion", "failure_kind", "failure", "ok", "executed",
    "execution", "rows", "columns", "row_count", "empty", "truncated",
    "error", "warnings",
)


def fresh_question_state(question: str, params: Optional[dict] = None,
                         execute: bool = True) -> dict[str, Any]:
    """The state update that starts a question cleanly.

    Passed as the input to `invoke`, so a checkpointed thread does not
    carry the previous question's SQL, attempts, rows, or failure into the
    next one. Only `history` survives, which is the point of the thread.
    """
    defaults = PipelineState(question=question)
    update: dict[str, Any] = {
        "question": question,
        "params": params or {},
        "execute": execute,
    }
    for field in PER_QUESTION_FIELDS:
        update[field] = getattr(defaults, field)
    return update


def record_attempt(existing: Sequence["Attempt"],
                   attempt: "Attempt") -> list["Attempt"]:
    """Append an attempt, or AMEND the one with the same number.

    A plain `operator.add` reducer looked right and lost information. The
    `generate` node appends an Attempt as soon as it has SQL, before
    validation runs - so an attempt rejected by the validator was recorded
    with `failure_kind: none` and no failure text, and `--debug` showed a
    repair loop where every attempt looked successful.

    Matching on `number` lets `validate` and `execute` fill in the outcome
    of the attempt `generate` created, while a genuinely new attempt still
    appends. Fields are only overwritten when the incoming value is set,
    so amending cannot erase the SQL or timing generate already recorded.
    """
    merged = list(existing)
    by_number = {a.number: i for i, a in enumerate(merged)}

    index = by_number.get(attempt.number)
    if index is None:
        merged.append(attempt)
    else:
        current = merged[index]
        # getattr, not model_dump: model_dump converts nested models to
        # dicts, and model_copy(update=...) then writes a raw dict where a
        # ValidationResult belongs. Pydantic tolerates it and warns on
        # serialisation, which is a confusing way to learn about a type
        # error the checkpoint round-trip would surface later anyway.
        update = {}
        for field in type(attempt).model_fields:
            value = getattr(attempt, field, None)
            if value in (None, "", 0) or value == [] or value == {}:
                continue
            update[field] = value
        merged[index] = current.model_copy(update=update)
    return merged


class ConversationTurn(BaseModel):
    """One completed question, kept for follow-up resolution.

    Deliberately small: the question, the SQL, and how many rows came back.
    Storing the rows themselves would balloon the checkpoint, and a
    follow-up needs to know WHAT was asked and HOW it was answered, not the
    full answer.
    """

    model_config = ConfigDict(extra="forbid")

    question: str
    sql: str = ""
    row_count: int = 0
    tables: list[str] = Field(default_factory=list)
    ok: bool = True


class PipelineState(BaseModel):
    """State for one run of the NL2SQL graph.

    Field groups, in the order they are populated:

        input      what the caller asked
        retrieval  what schema linking and few-shot found
        attempt    the current generate/validate/execute cycle
        output     the answer, or the reason there isn't one
        history    prior turns on this thread, for follow-ups
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=False)

    # --- input ---------------------------------------------------------
    question: str
    #: Bind parameters the caller supplies - notably `user_id`, which "my
    #: open tasks" needs and which the schema cannot supply.
    params: dict[str, Any] = Field(default_factory=dict)
    #: When false the graph stops after validation. Useful for reviewing
    #: generated SQL without touching the database.
    execute: bool = True

    # --- retrieval -----------------------------------------------------
    normalized: Optional[NormalizedQuery] = None
    linked: Optional[LinkedSchema] = None
    few_shot: Optional[FewShotBlock] = None

    # --- current attempt -----------------------------------------------
    attempt_number: int = 0
    sql: str = ""
    raw_completion: str = ""
    failure_kind: FailureKind = FailureKind.NONE
    failure: str = ""

    #: REPLACE semantics, deliberately - no reducer.
    #:
    #: A reducer looked like the obvious choice, and it caused a subtle and
    #: expensive bug. `attempts` is PER-QUESTION state, but a reducer
    #: channel cannot be cleared by passing a new value: LangGraph feeds
    #: the incoming value through the reducer, so `attempts=[]` merges with
    #: what is already there rather than replacing it.
    #:
    #: On a checkpointed thread that meant every question inherited the
    #: previous questions' attempts. Four questions asked in sequence
    #: reported "Attempts: 4" on the fourth - each entry being the SQL for a
    #: DIFFERENT question - and it read exactly like a repair loop that had
    #: taken four tries. Hours were spent diagnosing repairs that never
    #: happened.
    #:
    #: Nodes now build the whole list with `record_attempt`, which appends
    #: or amends explicitly. Safe here because the graph is linear; a graph
    #: with parallel branches writing this channel would need a reducer and
    #: a different reset mechanism.
    attempts: list[Attempt] = Field(default_factory=list)

    # --- output --------------------------------------------------------
    ok: bool = False
    #: Whether the query actually ran. Distinct from `ok` and from
    #: `row_count == 0`, because "validated but not executed" and "executed,
    #: matched nothing" are different answers that both have zero rows.
    #: Reporting a dry run as "0 rows" reads as "found nothing" and sent me
    #: debugging a query that was never sent.
    executed: bool = False
    execution: Optional[ExecutionResult] = None
    rows: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    row_count: int = 0
    #: Zero rows from a SUCCESSFUL query. Carried separately from `ok`
    #: because the pipeline must never treat it as failure: retrying on
    #: empty results teaches the model to loosen filters until something
    #: comes back, which manufactures confident wrong answers.
    empty: bool = False
    truncated: bool = False
    error: str = ""
    warnings: list[str] = Field(default_factory=list)

    # --- history -------------------------------------------------------
    history: Annotated[list[ConversationTurn], operator.add] = Field(
        default_factory=list
    )

    # ------------------------------------------------------------------

    def cap_rows(self) -> "PipelineState":
        """Trim `rows` to what is safe to checkpoint. Call before returning
        from the execute node."""
        if len(self.rows) > MAX_CHECKPOINTED_ROWS:
            object.__setattr__(self, "rows", self.rows[:MAX_CHECKPOINTED_ROWS])
        return self

    def as_turn(self) -> ConversationTurn:
        return ConversationTurn(
            question=self.question,
            sql=self.sql,
            row_count=self.row_count,
            tables=self._answer_tables(),
            ok=self.ok,
        )

    def _answer_tables(self) -> list[str]:
        """Tables the final SQL used, falling back to what was linked.

        A follow-up pins these, so they should be what the answer was BUILT
        from - not the wider set retrieval offered, which would spend the
        next turn's table budget on tables the model ignored.
        """
        for attempt in reversed(self.attempts):
            if attempt.validation and attempt.validation.tables_used:
                return list(attempt.validation.tables_used)
        return list(self.linked.tables) if self.linked else []

    def summary(self) -> str:
        lines = [f"Q: {self.question}"]
        if self.linked:
            lines.append(f"Tables: {', '.join(self.linked.tables)} "
                         f"(~{self.linked.estimated_tokens()} tokens)")
        if self.few_shot and self.few_shot.example_ids:
            lines.append(f"Examples: {', '.join(self.few_shot.example_ids)}")
        lines.append(f"Attempts: {len(self.attempts)}")
        if self.ok and not self.executed:
            lines.append("Validated OK, not executed")
        elif self.ok:
            state = ("0 rows (no records match)" if self.empty
                     else f"{self.row_count} rows"
                          + (" (truncated)" if self.truncated else ""))
            lines.append(f"Result: {state}")
        else:
            lines.append(f"FAILED [{self.failure_kind.value}]: {self.error}")
        for warning in self.warnings:
            lines.append(f"  warn: {warning}")
        if self.sql:
            lines += ["", self.sql]
        return "\n".join(lines)


class GraphOutput(BaseModel):
    """What the API returns. A narrowed view of the final state, so callers
    do not depend on internals that may change."""

    model_config = ConfigDict(extra="forbid")

    question: str
    ok: bool
    sql: str = ""
    rows: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    row_count: int = 0
    empty: bool = False
    truncated: bool = False
    error: str = ""
    failure_kind: FailureKind = FailureKind.NONE
    warnings: list[str] = Field(default_factory=list)
    tables: list[str] = Field(default_factory=list)
    example_ids: list[str] = Field(default_factory=list)
    attempts: int = 0

    @classmethod
    def from_state(cls, state: PipelineState) -> "GraphOutput":
        return cls(
            question=state.question,
            ok=state.ok,
            sql=state.sql,
            rows=state.rows,
            columns=state.columns,
            row_count=state.row_count,
            empty=state.empty,
            truncated=state.truncated,
            error=state.error,
            failure_kind=state.failure_kind,
            warnings=state.warnings,
            tables=list(state.linked.tables) if state.linked else [],
            example_ids=state.few_shot.example_ids if state.few_shot else [],
            attempts=len(state.attempts),
        )