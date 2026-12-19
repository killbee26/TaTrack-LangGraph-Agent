"""
api.py
======
HTTP service over the graph.

    uvicorn nl2sql.api:app --host 0.0.0.0 --port 8000

Endpoints
---------
    POST /ask              ask a question; `thread_id` continues a conversation
    POST /api/chat         streaming endpoint for the AI SDK frontend
    GET  /threads/{id}     the turns so far
    DELETE /threads/{id}   forget a conversation
    GET  /health           readiness, including what is degraded
    GET  /schema/link      what retrieval would return, without generating
    GET  /graph            Mermaid source for the compiled graph

Startup cost is paid once
-------------------------
`build_deps` loads the dictionary, the embedding model, and the corpus -
seconds warm, minutes cold. It runs in the lifespan handler so the first
request does not wear it, and everything it holds is read-only afterwards,
so sharing across requests is safe.

Threads
-------
`thread_id` selects a conversation. Same id means shared history and
follow-ups that resolve; different ids are fully isolated. Callers that want
one-shot behaviour send a fresh id each time, which costs nothing.

A caller-supplied thread id is a namespace, not a secret. Anyone who guesses
another user's id can read their history, so a multi-tenant deployment must
derive the id from an authenticated session rather than trusting the body.
That is deliberately left to the surrounding application - this service has
no notion of identity.

Dry run is the default for a reason
-----------------------------------
`execute` defaults to true here because the API is meant for real answers,
but `POST /ask` with `"execute": false` returns validated SQL without
touching the database. That is the right first call against any new class of
question.
"""

from __future__ import annotations
#
# # ---------------------------------------------------------------------------
# # Windows asyncio compatibility
# # ---------------------------------------------------------------------------
# #
# # psycopg's async implementation does not support Windows' default
# # ProactorEventLoop. Uvicorn can otherwise start the application using that
# # loop, causing AsyncPostgresSaver to fail during startup.
# #
# # This MUST be configured before Uvicorn creates/runs the application loop.
# # ---------------------------------------------------------------------------
# import asyncio
# import sys
#
# if sys.platform == "win32":
#     asyncio.set_event_loop_policy(
#         asyncio.WindowsSelectorEventLoopPolicy()
#     )
# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------

import logging
from contextlib import asynccontextmanager
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------

from . import observability as obs
from .api_stream.ui_stream import STREAM_PROTOCOL_HEADER, stream_answer
from .config import Settings, load_settings
from .graph.build import (
    build_graph,
    build_postgres_checkpointer,
    describe,
    run,
)
from .graph.deps import build_deps
from .graph.state import PipelineState
from .models import FailureKind


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Wire types
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """The shape `useChat` POSTs by default.

    AI SDK sends the full message history, not just the latest turn - we
    only need the latest user message, since conversation continuity is
    handled by our own `thread_id`/checkpointer rather than by replaying
    the client's message list. `id` doubles as the thread id: one chat
    session in the UI, one thread on the backend.
    """

    model_config = ConfigDict(extra="ignore")

    id: str = Field(default="default", max_length=128)
    messages: list[dict[str, Any]] = Field(default_factory=list)

    def latest_user_text(self) -> str:
        for message in reversed(self.messages):
            if message.get("role") != "user":
                continue

            parts = message.get("parts") or []

            text = "".join(
                p.get("text", "")
                for p in parts
                if p.get("type") == "text"
            )

            if text:
                return text

            # Fallback for a simpler { role, content } shape.
            content = message.get("content")

            if isinstance(content, str):
                return content

        return ""


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    thread_id: str = Field(default="default", max_length=128)

    #: Bind parameters. `user_id` is the one that matters - "my open tasks"
    #: needs it and the schema cannot supply it.
    params: dict[str, Any] = Field(default_factory=dict)

    execute: bool = True


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    ok: bool
    sql: str = ""
    rows: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    row_count: int = 0

    #: Zero rows from a query that RAN. Distinct from `ok=false`, and worth
    #: surfacing separately so a UI can say "no records match" rather than
    #: "something went wrong".
    empty: bool = False

    truncated: bool = False
    error: str = ""
    failure_kind: str = FailureKind.NONE.value
    warnings: list[str] = Field(default_factory=list)
    tables: list[str] = Field(default_factory=list)
    example_ids: list[str] = Field(default_factory=list)
    attempts: int = 0
    thread_id: str = "default"


class TurnView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    sql: str = ""
    row_count: int = 0
    tables: list[str] = Field(default_factory=list)
    ok: bool = True


class ThreadResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: str
    turns: list[TurnView] = Field(default_factory=list)


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    documents: int = 0
    tables: int = 0
    examples: int = 0
    embedder: str = ""
    can_execute: bool = False
    checkpointing: bool = False

    #: Things that work but are not fully configured. A degraded service is
    #: useful; pretending it is healthy is not.
    degraded: list[str] = Field(default_factory=list)


class LinkResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    tables: list[str]
    columns: dict[str, list[str]]
    join_hints: list[str]
    estimated_tokens: int
    ddl: str


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------


class _Runtime:
    """Holds what the lifespan handler builds."""

    def __init__(self) -> None:
        self.settings: Optional[Settings] = None
        self.deps = None
        self.app = None
        self.checkpointer_cm = None
        self.checkpointing = False


_runtime = _Runtime()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Settings must be loaded before the FastAPI application starts because
# middleware cannot be added after the application has started.
settings = load_settings()
_runtime.settings = settings


def _configure_cors(
    fastapi_app: FastAPI,
    settings: Settings,
) -> None:
    """
    Configure CORS before the application starts.

    Starlette does not allow add_middleware() after the middleware stack
    has already been initialized by the running application.
    """

    origins = settings.api.cors_origins

    if not origins:
        return

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=[
            "GET",
            "POST",
            "DELETE",
            "OPTIONS",
        ],
        allow_headers=["*"],
    )


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(_: FastAPI):
    """
    Build all expensive application dependencies once and keep the
    checkpointer alive for the entire lifetime of the graph.
    """

    obs.configure(settings)

    with obs.span("startup.build_deps"):
        deps = build_deps(settings)

    _runtime.deps = deps

    # -----------------------------------------------------------------------
    # Persistent async Postgres checkpointer
    # -----------------------------------------------------------------------
    #
    # `/api/chat` calls app.astream(), so the graph needs an async
    # checkpointer. AsyncPostgresSaver also owns an async psycopg connection,
    # which must stay alive while the graph is serving requests.
    # -----------------------------------------------------------------------

    if settings.vector.dsn:
        async with build_postgres_checkpointer(
                settings.vector.dsn
        ) as checkpointer:

            # Creates LangGraph checkpoint tables if they don't exist yet.
            await checkpointer.setup()

            _runtime.app = build_graph(
                deps,
                checkpointer=checkpointer,
            )

            _runtime.checkpointing = True

            logger.info(
                "LangGraph initialized with async PostgreSQL checkpointing"
            )

            yield

    else:
        # No database URL means no persistent checkpointing.
        #
        # The graph can still be used for schema/validation-only operation,
        # but thread history will not be persisted.
        _runtime.app = build_graph(deps)
        _runtime.checkpointing = False

        logger.warning(
            "PostgreSQL checkpointing disabled: no database URL configured"
        )

        yield

    # -----------------------------------------------------------------------
    # Shutdown
    # -----------------------------------------------------------------------

    _runtime.app = None
    _runtime.deps = None
    _runtime.checkpointing = False

    logger.info("Application shutdown complete")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="NL2SQL",
    description="Natural-language questions against the recruitment database.",
    version="2.0.0",
    lifespan=lifespan,
)


# IMPORTANT:
# These application-level configurations must happen BEFORE Uvicorn starts
# the application. They must not be placed inside lifespan().
_configure_cors(app, settings)
obs.instrument_fastapi(app)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_ready():
    if _runtime.app is None:
        raise HTTPException(
            status_code=503,
            detail="Service is still starting up.",
        )

    return _runtime.app


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer one question.

    Returns 200 even when the pipeline fails. A hallucinated column or an
    unanswerable question is a normal outcome carrying a diagnosis in
    `error` and `failure_kind`, not a transport-level fault - a 500 would
    lose that detail and read as an outage.
    """

    graph = _require_ready()

    try:
        result = run(
            graph,
            request.question,
            thread_id=request.thread_id,
            params=request.params,
            execute_sql=request.execute,
        )

    except Exception as exc:
        # Genuine bug, not an expected pipeline failure.
        obs.exception(
            "Pipeline raised",
            question_chars=len(request.question),
        )

        logger.exception("Pipeline raised")

        raise HTTPException(
            status_code=500,
            detail=f"Pipeline error: {exc}",
        ) from exc

    return AskResponse(
        question=result.question,
        ok=result.ok,
        sql=result.sql,
        rows=result.rows,
        columns=result.columns,
        row_count=result.row_count,
        empty=result.empty,
        truncated=result.truncated,
        error=result.error,
        failure_kind=result.failure_kind.value,
        warnings=result.warnings,
        tables=result.tables,
        example_ids=result.example_ids,
        attempts=result.attempts,
        thread_id=request.thread_id,
    )


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """The streaming endpoint `useChat` talks to directly.

    Returns the AI SDK UI Message Stream Protocol over SSE - see
    api_stream/ui_stream.py for the chunk shapes and the caveat that they
    were built from memory of the protocol, not the current docs.

    Unlike /ask, this NEVER returns an HTTP error status for a pipeline
    failure - a hallucinated column, a refused DELETE - because the
    response has already started streaming by the time the graph can even
    report success or failure, and an HTTP status only means anything
    before the first byte goes out. The failure is instead reported as a
    `data-status` chunk inside the stream; see stream_answer's docstring.
    """

    graph = _require_ready()

    question = request.latest_user_text()

    if not question.strip():
        raise HTTPException(
            status_code=422,
            detail="No user message text found in the request.",
        )

    async def generate():
        async for chunk in stream_answer(
            graph,
            question,
            request.id,
            _runtime.deps.llm,
            execute=True,
        ):
            yield chunk

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            STREAM_PROTOCOL_HEADER[0]: STREAM_PROTOCOL_HEADER[1],
            "Cache-Control": "no-cache",

            # Some proxies (nginx) buffer SSE by default and delay every
            # chunk until the connection closes, which defeats the entire
            # point of streaming. This header disables that specifically -
            # harmless if nothing in front of uvicorn buffers, essential if
            # something does.
            "X-Accel-Buffering": "no",
        },
    )


@app.get(
    "/threads/{thread_id}",
    response_model=ThreadResponse,
)
def get_thread(thread_id: str) -> ThreadResponse:
    graph = _require_ready()

    if not _runtime.checkpointing:
        raise HTTPException(
            status_code=503,
            detail="Checkpointing is disabled; no history is retained.",
        )

    snapshot = graph.get_state(
        {
            "configurable": {
                "thread_id": thread_id,
            }
        }
    )

    history = (snapshot.values or {}).get("history") or []

    turns = [
        TurnView.model_validate(
            turn if isinstance(turn, dict) else turn.model_dump()
        )
        for turn in history
    ]

    return ThreadResponse(
        thread_id=thread_id,
        turns=turns,
    )


@app.delete("/threads/{thread_id}")
def delete_thread(thread_id: str) -> dict[str, str]:
    graph = _require_ready()

    if not _runtime.checkpointing:
        raise HTTPException(
            status_code=503,
            detail="Checkpointing is disabled.",
        )

    try:
        graph.checkpointer.delete_thread(thread_id)

    except AttributeError:
        raise HTTPException(
            status_code=501,
            detail=(
                "This checkpointer version cannot delete threads. "
                "Start a new thread_id instead."
            ),
        )

    return {
        "thread_id": thread_id,
        "status": "deleted",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if _runtime.deps is None:
        return HealthResponse(status="starting")

    deps = _runtime.deps
    degraded: list[str] = []

    if not deps.can_execute:
        degraded.append(
            "no database configured - validation only"
        )

    if deps.few_shot is None:
        degraded.append(
            "no example library - schema-only prompting"
        )

    if not _runtime.checkpointing:
        degraded.append(
            "no checkpointing - follow-up questions will not "
            "resolve references"
        )

    if deps.store.stats().get("embedder") == "hashing":
        degraded.append(
            "hashing embedder in use - retrieval quality is poor"
        )

    examples = (
        len(deps.few_shot.library.examples)
        if deps.few_shot is not None
        else 0
    )

    return HealthResponse(
        status="degraded" if degraded else "ok",
        documents=deps.store.count(),
        tables=len(deps.dictionary.tables),
        examples=examples,
        embedder=deps.store.stats().get("embedder", ""),
        can_execute=deps.can_execute,
        checkpointing=_runtime.checkpointing,
        degraded=degraded,
    )


@app.get("/schema/link", response_model=LinkResponse)
def link(question: str) -> LinkResponse:
    """What retrieval would produce, without generating.

    The fastest way to diagnose a wrong answer: if the tables are wrong,
    nothing the model does afterwards can save it.
    """

    if _runtime.deps is None:
        raise HTTPException(
            status_code=503,
            detail="Still starting up.",
        )

    linked = _runtime.deps.linker.link(question)

    return LinkResponse(
        question=question,
        tables=linked.tables,
        columns=linked.columns,
        join_hints=linked.join_hints,
        estimated_tokens=linked.estimated_tokens(),
        ddl=linked.ddl,
    )


@app.get("/graph")
def graph_source() -> dict[str, str]:
    return {
        "mermaid": describe(_require_ready()),
    }