"""
ui_stream.py
============
Emits Server-Sent Events in the Vercel AI SDK's UI Message Stream Protocol,
so `useChat` on the frontend can point directly at this backend with no
Next.js API route in between.

VERIFIED against the real package: `ai@7.0.93` and `@ai-sdk/react@4.0.96`,
installed and read directly from `node_modules/ai/dist/index.d.ts` and
`index.js` while building this - not recalled from training data. The
chunk shapes, the `data-<name>` wrapper, the exact header name and value,
and the trailing `[DONE]` sentinel below are all copied from the shipped
SDK's own `UIMessageChunk` type and its `createUIMessageStreamResponse`
helper, not reconstructed from memory.

That said: npm packages update, and this project pins nothing against a
specific `ai` version. If a future `npm install` pulls a newer major and
`useChat` starts failing, the protocol may have moved - open the Network
tab, find the SSE response, and diff the chunk `type` fields against
`node_modules/ai/dist/index.d.ts`'s `UIMessageChunk` in the frontend repo.
Everything the protocol touches lives in this one file for that reason - a
version drift is a one-file fix here, not a hunt through the codebase.

Chunk shapes implemented
-------------------------
    {"type": "start"}
    {"type": "text-start", "id": "..."}
    {"type": "text-delta", "id": "...", "delta": "..."}
    {"type": "text-end", "id": "..."}
    {"type": "data-<name>", "id": "...", "data": {...}}
    {"type": "finish"}
    {"type": "error", "errorText": "..."}

Each is JSON on one line, framed as `data: <json>\\n\\n` per the SSE spec,
and the response carries the header `x-vercel-ai-ui-message-stream: v1` -
without it, `DefaultChatTransport` may not recognise the response as a UI
message stream and will try to read it as plain text instead.

Why streaming isn't wired into SQL generation
-----------------------------------------------
Generation output is unusable until the whole SQL statement exists - the
validator cannot check half a WHERE clause - so there is nothing useful to
show token-by-token during that phase. What the frontend gets instead is
STATUS: a `data-status` part per graph node ("Linking schema...",
"Generating SQL...", "Validating...") so the 40-65 second wait has visible
progress, followed by the SQL as one `data-sql` part once it exists, then
the summary as genuine token-by-token `text-delta` parts once rows are in
hand and there is finally something worth streaming.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any, AsyncIterator, Optional

from ..generate.llm import LLM
from ..generate.summarize import stream_summary
from ..graph.state import PipelineState
from ..models import FailureKind

logger = logging.getLogger(__name__)

#: Sent as a response header so the frontend's transport recognises this as
#: a UI message stream rather than a plain-text completion.
STREAM_PROTOCOL_HEADER = ("x-vercel-ai-ui-message-stream", "v1")


def sse(chunk: dict[str, Any]) -> str:
    """Frame one protocol chunk as an SSE `data:` line."""
    return f"data: {json.dumps(chunk)}\n\n"


def part_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------
# Chunk builders - one function per part type, so the shapes are all in one
# place and a protocol version bump touches only this section.
# ---------------------------------------------------------------------------

def start() -> dict:
    return {"type": "start"}


def finish() -> dict:
    return {"type": "finish"}


#: The reference implementation's stream writer appends this after
#: `finish`, as a courtesy - confirmed it is NOT required by reading the
#: client's `processUIMessageStream`, which switches on `chunk.type` and
#: relies on stream closure rather than this sentinel. Emitted anyway
#: because it costs one line and matches `createUIMessageStreamResponse`
#: exactly, which is one less difference to debug if the protocol drifts.
DONE_SENTINEL = "data: [DONE]\n\n"


def error(message: str) -> dict:
    return {"type": "error", "errorText": message}


def text_start(text_id: str) -> dict:
    return {"type": "text-start", "id": text_id}


def text_delta(text_id: str, delta: str) -> dict:
    return {"type": "text-delta", "id": text_id, "delta": delta}


def text_end(text_id: str) -> dict:
    return {"type": "text-end", "id": text_id}


def data_part(name: str, data: dict, data_id: Optional[str] = None) -> dict:
    """A custom, app-defined part - `data-status`, `data-sql`,
    `data-sql-result`. The frontend registers a renderer per `name`."""
    return {"type": f"data-{name}", "id": data_id or part_id(name), "data": data}


# ---------------------------------------------------------------------------
# Status labels shown while the graph runs
# ---------------------------------------------------------------------------

#: One line per node, kept short enough to sit next to a spinner. Deliberately
#: not exposing internal node names to the frontend - this is the only
#: vocabulary a UI needs, and it can change independently of the graph.
_STATUS_LABELS = {
    "normalize": "Reading the question...",
    "link_schema": "Looking at the schema...",
    "retrieve_examples": "Checking similar past queries...",
    "generate": "Writing SQL...",
    "validate": "Checking the query...",
    "execute": "Running against the database...",
}


def status_for_node(node_name: str) -> Optional[str]:
    return _STATUS_LABELS.get(node_name)


# ---------------------------------------------------------------------------
# The full response, assembled around one question
# ---------------------------------------------------------------------------

async def stream_answer(app, question: str, thread_id: str,
                        llm: LLM, params: Optional[dict] = None,
                        execute: bool = True) -> AsyncIterator[str]:
    """Run the graph, then summarise, emitting protocol chunks throughout.

    Two phases, visibly different in the stream:

    1. GRAPH PHASE - `data-status` parts as each node completes, sourced
       from `app.astream(..., stream_mode="updates")` so the frontend gets
       real progress rather than a single opaque wait. Ends with a
       `data-sql` part (once SQL exists) and a `data-sql-result` part
       (columns, rows, row_count - once execution finishes).

    2. SUMMARY PHASE - only reached if the query executed, successfully or
       with zero rows (never on a validation/execution failure - there is
       nothing to summarise). Real `text-delta` chunks from
       `stream_summary`, which is where the user actually sees streaming
       in the traditional chat sense.

    A pipeline failure (hallucinated column never repaired, fatal
    validation, terminal execution error) ends the stream with a
    `data-status` describing the failure and a `finish` - never a bare
    `error` chunk, because the graph already produced a specific, useful
    message and a generic transport-level error would discard it.
    """
    from ..graph.state import fresh_question_state

    yield sse(start())

    config = {"configurable": {"thread_id": thread_id}}
    input_state = fresh_question_state(question, params, execute)

    final_state: Optional[PipelineState] = None

    try:
        async for event in app.astream(input_state, config,
                                       stream_mode="updates"):
            for node_name, update in event.items():
                label = status_for_node(node_name)
                if label:
                    yield sse(data_part("status", {"label": label,
                                                   "node": node_name}))

                # SQL is deliberately NOT emitted here, even though
                # `generate` writes it on every attempt including failed
                # ones. Streaming it per-attempt would show the user a
                # hallucinated column, then silently replace it with the
                # fix - confusing rather than informative, since nothing in
                # the UI would explain why the query changed underneath
                # them. The final, validated SQL is emitted once below,
                # after the graph has finished and only the winning
                # attempt's SQL survives in `final_state.sql`.

        snapshot = await app.aget_state(config)
        final_state = PipelineState.model_validate(snapshot.values)
        if final_state.sql:
            yield sse(data_part("sql", {"sql": final_state.sql}))
    except Exception as exc:  # a genuine bug, not an expected pipeline failure
        logger.exception("Graph execution raised during streaming")
        yield sse(data_part("status", {"label": f"Error: {exc}",
                                       "node": "error"}))
        yield sse(finish())
        yield DONE_SENTINEL
        return

    if final_state is None:
        yield sse(data_part("status", {"label": "No response produced.",
                                       "node": "error"}))
        yield sse(finish())
        yield DONE_SENTINEL
        return

    if not final_state.ok:
        # A specific, actionable message already exists on the state - a
        # hallucinated column with a suggestion, a refused DELETE, a
        # truncated response. Surfacing it as status text (not as a
        # protocol-level `error` chunk) keeps it visible in the same
        # place the status updates were, rather than in a differently
        # styled error UI the frontend may not have built yet.
        yield sse(data_part("status", {
            "label": final_state.error or "The query could not be answered.",
            "node": "failed",
            "failure_kind": final_state.failure_kind.value,
        }))
        yield sse(finish())
        yield DONE_SENTINEL
        return

    if not final_state.executed:
        # Dry run (execute=False). SQL was already emitted above; there is
        # nothing to summarise because nothing ran.
        yield sse(finish())
        yield DONE_SENTINEL
        return

    yield sse(data_part("sql-result", {
        "columns": final_state.columns,
        "rows": final_state.rows,
        "row_count": final_state.row_count,
        "empty": final_state.empty,
        "truncated": final_state.truncated,
    }))

    # --- summary phase: real token streaming -----------------------------
    text_id = part_id("summary")
    yield sse(text_start(text_id))
    try:
        for chunk in stream_summary(llm, question, final_state.sql,
                                    final_state.columns, final_state.rows,
                                    final_state.row_count, final_state.empty):
            yield sse(text_delta(text_id, chunk))
    finally:
        yield sse(text_end(text_id))

    yield sse(finish())
    yield DONE_SENTINEL