"""
api.py
======
HTTP service over the graph.

    uvicorn nl2sql.api:app --host 0.0.0.0 --port 8000

Endpoints
---------
    POST /ask              ask a question; `thread_id` continues a conversation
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

import logging
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import observability as obs
from .config import Settings, load_settings
from .graph.build import build_graph, build_postgres_checkpointer, describe, run
from .graph.deps import build_deps
from .graph.state import PipelineState
from .models import FailureKind

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Wire types
# ---------------------------------------------------------------------------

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


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = load_settings()
    _runtime.settings = settings

    # Configure tracing FIRST, so the startup work below - loading the
    # dictionary, the embedding model, and the corpus - is itself traced.
    # That is a minute of cold-start on some machines and worth seeing.
    obs.configure(settings)
    obs.instrument_fastapi(app)

    with obs.span("startup.build_deps"):
        deps = build_deps(settings)
    _runtime.deps = deps

    # Checkpointing is optional so the service still starts when Postgres is
    # unavailable - degraded, and honest about it in /health, rather than
    # refusing to boot.
    checkpointer = None
    if settings.api.enable_checkpoints:
        try:
            _runtime.checkpointer_cm = build_postgres_checkpointer(
                settings.vector.dsn)
            checkpointer = _runtime.checkpointer_cm.__enter__()
            checkpointer.setup()
            _runtime.checkpointing = True
            logger.info("Checkpointing enabled")
        except Exception as exc:
            logger.warning("Checkpointing unavailable (%s). Follow-up "
                           "questions will not resolve references to earlier "
                           "turns.", exc)
            _runtime.checkpointer_cm = None

    _runtime.app = build_graph(deps, checkpointer=checkpointer)
    obs.info("Service ready", documents=deps.store.count(),
             tables=len(deps.dictionary.tables),
             embedder=deps.store.stats().get("embedder", ""),
             can_execute=deps.can_execute,
             checkpointing=_runtime.checkpointing)
    logger.info("Ready")
    try:
        yield
    finally:
        if _runtime.checkpointer_cm is not None:
            _runtime.checkpointer_cm.__exit__(None, None, None)


app = FastAPI(
    title="NL2SQL",
    description="Natural-language questions against the recruitment database.",
    version="2.0.0",
    lifespan=lifespan,
)


def _require_ready():
    if _runtime.app is None:
        raise HTTPException(status_code=503,
                            detail="Service is still starting up.")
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
        result = run(graph, request.question, thread_id=request.thread_id,
                     params=request.params, execute_sql=request.execute)
    except Exception as exc:  # genuine bug, not an expected failure
        obs.exception("Pipeline raised", question_chars=len(request.question))
        logger.exception("Pipeline raised")
        raise HTTPException(status_code=500,
                            detail=f"Pipeline error: {exc}") from exc

    return AskResponse(
        question=result.question, ok=result.ok, sql=result.sql,
        rows=result.rows, columns=result.columns, row_count=result.row_count,
        empty=result.empty, truncated=result.truncated, error=result.error,
        failure_kind=result.failure_kind.value, warnings=result.warnings,
        tables=result.tables, example_ids=result.example_ids,
        attempts=result.attempts, thread_id=request.thread_id,
    )


@app.get("/threads/{thread_id}", response_model=ThreadResponse)
def get_thread(thread_id: str) -> ThreadResponse:
    graph = _require_ready()
    if not _runtime.checkpointing:
        raise HTTPException(status_code=503,
                            detail="Checkpointing is disabled; no history is "
                                   "retained.")
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    history = (snapshot.values or {}).get("history") or []
    turns = [TurnView.model_validate(
        turn if isinstance(turn, dict) else turn.model_dump())
        for turn in history]
    return ThreadResponse(thread_id=thread_id, turns=turns)


@app.delete("/threads/{thread_id}")
def delete_thread(thread_id: str) -> dict[str, str]:
    graph = _require_ready()
    if not _runtime.checkpointing:
        raise HTTPException(status_code=503, detail="Checkpointing is disabled.")
    try:
        graph.checkpointer.delete_thread(thread_id)
    except AttributeError:
        raise HTTPException(
            status_code=501,
            detail="This checkpointer version cannot delete threads. Start a "
                   "new thread_id instead.")
    return {"thread_id": thread_id, "status": "deleted"}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if _runtime.deps is None:
        return HealthResponse(status="starting")

    deps = _runtime.deps
    degraded: list[str] = []
    if not deps.can_execute:
        degraded.append("no database configured - validation only")
    if deps.few_shot is None:
        degraded.append("no example library - schema-only prompting")
    if not _runtime.checkpointing:
        degraded.append("no checkpointing - follow-up questions will not "
                        "resolve references")
    if deps.store.stats().get("embedder") == "hashing":
        degraded.append("hashing embedder in use - retrieval quality is poor")

    examples = (len(deps.few_shot.library.examples)
                if deps.few_shot is not None else 0)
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
        raise HTTPException(status_code=503, detail="Still starting up.")
    linked = _runtime.deps.linker.link(question)
    return LinkResponse(
        question=question, tables=linked.tables, columns=linked.columns,
        join_hints=linked.join_hints,
        estimated_tokens=linked.estimated_tokens(), ddl=linked.ddl,
    )


@app.get("/graph")
def graph_source() -> dict[str, str]:
    return {"mermaid": describe(_require_ready())}