"""
build.py
========
Assembles the graph and wires the checkpointer.

    build_graph(deps)                 -> compiled, no persistence
    build_graph(deps, checkpointer=x) -> persistence per thread_id

Checkpointing
-------------
State is saved per `thread_id`, which is what makes follow-up questions
possible - "now filter that to Bengaluru" needs to know what "that" was.
`history` accumulates a small record per turn: the question, the SQL, and
the row count, deliberately not the rows themselves.

`InMemorySaver` for tests and single-process use. `AsyncPostgresSaver` for
the FastAPI application because the API uses LangGraph's async execution
(`astream()`).

Two things bite when checkpointing custom types
-----------------------------------------------
LangGraph warns on deserialising types it does not know, and intends to
block them. `register_checkpoint_types` handles that for every model
appearing in state; it runs here so no caller has to remember.

And rows are capped before they are written. A question returning 500 wide
candidate records would otherwise put 500 records into the checkpoint table
on every turn, turning conversation history into a data warehouse.
"""

from __future__ import annotations

import functools
import logging
from contextlib import asynccontextmanager
from typing import Any, Optional

from langgraph.graph import END, START, StateGraph

from .. import observability as obs
from .deps import Deps
from .edges import (
    EXECUTE_ROUTES,
    VALIDATE_ROUTES,
    route_after_execute,
    route_after_validate,
)
from .node import with_checkpoint_allowlist
from .nodes import (
    execute,
    finalize,
    generate,
    link_schema,
    normalize,
    retrieve_examples,
    validate,
)
from .state import GraphOutput, PipelineState, fresh_question_state

logger = logging.getLogger(__name__)


def build_graph(deps: Deps, checkpointer: Optional[Any] = None):
    """Assemble and compile the pipeline graph."""
    # Derived from the state schema rather than hand-listed, so adding a
    # field to PipelineState needs no change here. See node.py for why the
    # documented `with_allowlist` route does not work.
    checkpointer = with_checkpoint_allowlist(checkpointer, PipelineState)

    bind = functools.partial
    graph = StateGraph(PipelineState)

    graph.add_node("normalize", bind(normalize, deps=deps))
    graph.add_node("link_schema", bind(link_schema, deps=deps))
    graph.add_node("retrieve_examples", bind(retrieve_examples, deps=deps))
    graph.add_node("generate", bind(generate, deps=deps))
    graph.add_node("validate", bind(validate, deps=deps))
    graph.add_node("execute", bind(execute, deps=deps))
    graph.add_node("finalize", bind(finalize, deps=deps))

    graph.add_edge(START, "normalize")
    graph.add_edge("normalize", "link_schema")
    graph.add_edge("link_schema", "retrieve_examples")
    graph.add_edge("retrieve_examples", "generate")
    graph.add_edge("generate", "validate")

    settings = deps.settings

    graph.add_conditional_edges(
        "validate",
        lambda state: route_after_validate(state, settings),
        VALIDATE_ROUTES,
    )

    graph.add_conditional_edges(
        "execute",
        lambda state: route_after_execute(state, settings),
        EXECUTE_ROUTES,
    )

    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer)


@asynccontextmanager
async def build_postgres_checkpointer(dsn: str):
    """Persistent async Postgres checkpointer.

    The FastAPI application uses `app.astream()`, so the graph requires an
    async checkpointer implementing LangGraph's async checkpoint methods.

    The checkpointer and its connection remain alive for the lifetime of
    the graph.

    Usage:

        async with build_postgres_checkpointer(dsn) as saver:
            await saver.setup()
            app = build_graph(deps, saver)
            ...
    """
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    async with AsyncPostgresSaver.from_conn_string(dsn) as saver:
        yield saver


def run_state(
    app,
    question: str,
    thread_id: str = "default",
    params: Optional[dict] = None,
    execute_sql: bool = True,
) -> PipelineState:
    """Invoke and return the FULL final state.

    `GraphOutput` deliberately narrows what callers see, which is right for
    an API but useless for debugging: it reduces the repair history to a
    count. When a question takes four attempts, the useful information is
    what each attempt produced and why it was rejected, and that lives in
    `state.attempts`.
    """
    # `fresh_question_state` rather than a bare PipelineState: on a
    # checkpointed thread, fields the new input does not mention KEEP their
    # previous values. Passing only question/params/execute meant the next
    # question inherited the last one's attempts, SQL, rows, and failure -
    # which read exactly like a repair loop that had run four times.
    config = {"configurable": {"thread_id": thread_id}}

    # The root span. Everything below - link, retrieve, generate, validate,
    # execute - nests under it, so one trace is one question and the
    # waterfall shows where the wall-clock time went.
    with obs.span(
        "nl2sql.ask",
        thread_id=thread_id,
        execute=execute_sql,
        **obs.question_attr(question),
    ) as sp:
        final = app.invoke(
            fresh_question_state(question, params, execute_sql),
            config,
        )

        state = PipelineState.model_validate(final)

        obs.set_attributes(
            sp,
            ok=state.ok,
            attempts=len(state.attempts),
            row_count=state.row_count,
            empty=state.empty,
            failure_kind=state.failure_kind.value,
            llm_ms_total=sum(a.llm_ms for a in state.attempts),
        )

        return state


def run(
    app,
    question: str,
    thread_id: str = "default",
    params: Optional[dict] = None,
    execute_sql: bool = True,
) -> GraphOutput:
    """Convenience wrapper around invoke.

    `thread_id` selects the conversation. Two callers using the same id
    share history; different ids are fully isolated.
    """
    return GraphOutput.from_state(
        run_state(
            app,
            question,
            thread_id,
            params,
            execute_sql,
        )
    )


def describe(app) -> str:
    """Mermaid source for the compiled graph.

    Useful in a PR: the repair loop is a picture rather than three functions
    that have to be read together.
    """
    try:
        return app.get_graph().draw_mermaid()
    except Exception as exc:  # pragma: no cover - drawing is optional
        return f"(could not render graph: {exc})"