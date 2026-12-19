"""
summarize.py
============
Turns SQL result rows into a natural-language answer, streamed token by
token as it's generated.

This is Step 5 of the original plan, deferred all the way back when
generation was built ("Step 4 without it returns SQL + rows; with it,
returns a sentence"). It has a home now because the frontend needs
something to stream while the user waits.

Why this is a plain function and not a LangGraph node
-------------------------------------------------------
Every other stage of this pipeline is a node: normalize, link_schema,
generate, validate, execute. Summarization deliberately is not, for a
reason specific to what streaming requires.

A LangGraph node returns one dict, merged into checkpointed state in one
atomic step. That is the right shape for "here is the SQL" or "here are
247 rows" - discrete facts that either exist or don't. It is the wrong
shape for "here is the next word", which arrives as a sequence of partial
updates that never make sense as a single checkpoint write. Forcing token
streaming through the node model means either buffering the whole
response and replaying it in fake chunks - which defeats the actual
purpose of streaming, since the point is to cut perceived latency on a
call the user is watching - or fighting the checkpointer to accept
non-atomic writes it was not designed for.

So: the graph runs to completion exactly as it always has, all the way to
validated, executed rows. THEN this module's `stream_summary` is called
directly by the API layer, outside the graph, and its output is attached
to the conversation turn afterward rather than during.

Grounding, and its limits
--------------------------
The prompt includes up to `MAX_ROWS_IN_PROMPT` actual result rows so the
summary can cite real values ("mostly based in Bengaluru and Pune") rather
than staying at "here are your 47 results." Row values are the same data
the user already asked for and can already see in the table the frontend
renders alongside this text - summarizing what is already being shown is
not a new disclosure.

Above the row cap, only the count and column names are shown, and the
prompt says so explicitly rather than silently truncating - a model asked
to characterise 2,000 rows from a sample of 40 needs to know it is
sampling, or it states a sample fact as if it holds for the whole set.

Failure handling
-----------------
An LLM error here must never turn a successful query into a failed
response - the SQL ran, the rows exist, that answer is already good
without a sentence on top of it. `stream_summary` therefore catches
generation failures and yields one fallback line built from the row count
alone, rather than propagating.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional, Sequence

from .. import observability as obs
from ..models import FailureKind
from .llm import LLM
from .prompt import Prompt

logger = logging.getLogger(__name__)

#: Real rows included in the prompt so the summary can cite actual values.
#: Kept small: this is prose grounding, not a data export, and the table
#: already shown to the user carries the full (capped) result set.
MAX_ROWS_IN_PROMPT = 40

SUMMARY_SYSTEM_PROMPT = """\
You summarise SQL query results for a recruiter in one short paragraph.

Rules:
1. Plain English, no SQL, no code, no markdown tables - the rows are \
already shown in a table next to your answer, so do not repeat them.
2. Lead with the number that answers the question, if the question asked \
for a count.
3. If the row sample shows a genuine pattern (a location, a skill, a \
status showing up repeatedly), you may mention it. Never invent a pattern \
that is not visible in the sample you were given.
4. If you were shown a SAMPLE rather than the full result set, do not \
state sample-only observations as if they held for every row.
5. Zero rows is a valid, complete answer: say plainly that nothing \
matched, in one sentence. Do not apologise or suggest the query is wrong.
6. Two to four sentences. No preamble like "Based on the results" - just \
answer.
"""


@dataclass
class SummaryResult:
    text: str
    truncated_input: bool = False
    fallback: bool = False
    error: str = ""


def build_summary_prompt(question: str, sql: str, columns: Sequence[str],
                         rows: Sequence[dict[str, Any]],
                         row_count: int, empty: bool) -> Prompt:
    """Assemble the prompt for the summarisation call."""
    if empty:
        body = (f"=== QUESTION ===\n{question.strip()}\n\n"
                f"The query ran successfully and matched ZERO rows.\n\n"
                f"Say so in one plain sentence.")
        return Prompt(system=SUMMARY_SYSTEM_PROMPT, user=body)

    sample = rows[:MAX_ROWS_IN_PROMPT]
    truncated = row_count > len(sample)

    lines = [
        "=== QUESTION ===", question.strip(), "",
        "=== RESULT ===",
        f"{row_count} row(s), columns: {', '.join(columns)}", "",
    ]
    if truncated:
        lines.append(f"Showing a SAMPLE of the first {len(sample)} of "
                     f"{row_count} rows - do not generalise sample-only "
                     f"patterns to the full result.")
    else:
        lines.append("All rows are shown below.")
    lines.append("")
    for row in sample:
        lines.append(str({k: row.get(k) for k in columns}))

    lines += ["", "Write the summary."]
    return Prompt(system=SUMMARY_SYSTEM_PROMPT, user="\n".join(lines))


def stream_summary(llm: LLM, question: str, sql: str, columns: Sequence[str],
                   rows: Sequence[dict[str, Any]], row_count: int,
                   empty: bool) -> Iterator[str]:
    """Yield the summary text incrementally.

    Never raises. An LLM failure here yields ONE fallback line derived
    purely from the row count - a query that succeeded must not be turned
    into a failed response because the sentence on top of it could not be
    generated.
    """
    prompt = build_summary_prompt(question, sql, columns, rows, row_count,
                                  empty)
    with obs.span("summarize", row_count=row_count, empty=empty) as sp:
        chars = 0
        try:
            for chunk in llm.stream(prompt.system, prompt.user):
                chars += len(chunk)
                yield chunk
            obs.set_attributes(sp, ok=True, chars=chars)
            return
        except Exception as exc:
            logger.warning("Summarisation failed (%s); falling back to a "
                           "row-count sentence.", exc)
            obs.set_attributes(sp, ok=False, error=str(exc)[:300])

    yield _fallback_summary(row_count, empty)


def _fallback_summary(row_count: int, empty: bool) -> str:
    if empty:
        return "No records matched this query."
    noun = "record" if row_count == 1 else "records"
    return f"Found {row_count} matching {noun}."


def summary_text(llm: LLM, question: str, sql: str, columns: Sequence[str],
                 rows: Sequence[dict[str, Any]], row_count: int,
                 empty: bool) -> SummaryResult:
    """Non-streaming convenience wrapper - collects the full stream.

    For callers that do not need incremental output: the CLI's `ask.py`,
    and tests that only care about the final text.
    """
    fallback_text = _fallback_summary(row_count, empty)
    pieces: list[str] = []
    for chunk in stream_summary(llm, question, sql, columns, rows,
                                row_count, empty):
        pieces.append(chunk)
    text = "".join(pieces)
    return SummaryResult(text=text, fallback=(text.strip() == fallback_text))