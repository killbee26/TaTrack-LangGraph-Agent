"""
edges.py
========
Routing. The repair loop lives here as graph topology rather than as a
`for` loop inside a function.

That is the main thing LangGraph buys for this pipeline. In v1 the retry
logic was a loop with several `break` and `return` paths tangled through
generate, validate, and execute; deciding whether a given failure retried
meant reading all three. Here each decision is one small function with a
name, and the graph is a picture of the control flow.

    generate -> validate -> (fatal)      -> finalize
                         -> (repairable) -> generate
                         -> (ok)         -> execute -> (ok/empty)   -> finalize
                                                    -> (terminal)   -> finalize
                                                    -> (repairable) -> generate

Two rules carry most of the weight
----------------------------------
FATAL FAILURES DO NOT RETRY. A model that returned a DELETE will not talk
itself into a SELECT, and a truncated response truncates identically on the
next attempt. Spending a generation on either wastes twenty seconds and
produces the same result.

EMPTY RESULTS ARE SUCCESS. There is deliberately no edge from "zero rows"
back to generate. If there were, the model would learn - within one question
- to loosen filters until something returned.
"""

from __future__ import annotations

import logging

from langgraph.graph import END

from ..config import Settings
from ..models import FailureKind
from .state import PipelineState

logger = logging.getLogger(__name__)

#: Edge labels, so the graph definition and these functions cannot drift.
GENERATE = "generate"
EXECUTE = "execute"
FINALIZE = "finalize"


def budget_exhausted(state: PipelineState, settings: Settings) -> bool:
    """One initial generation plus `max_repairs` retries."""
    return len(state.attempts) >= settings.llm.max_repairs + 1


def route_after_validate(state: PipelineState, settings: Settings) -> str:
    """Fatal ends the run, repairable loops back, valid proceeds."""
    kind = state.failure_kind

    if kind in (FailureKind.FATAL_VALIDATION, FailureKind.TRUNCATED,
                FailureKind.LLM_ERROR):
        return FINALIZE

    if kind is FailureKind.NONE:
        # `execute=False` is a dry run: validated SQL, no database contact.
        if not state.execute:
            return FINALIZE
        return EXECUTE

    if budget_exhausted(state, settings):
        logger.info("Repair budget exhausted after %d attempts",
                    len(state.attempts))
        return FINALIZE
    return GENERATE


def route_after_execute(state: PipelineState, settings: Settings) -> str:
    """Success - including zero rows - ends the run."""
    if state.ok:
        return FINALIZE
    if state.failure_kind is FailureKind.TERMINAL_EXECUTION:
        return FINALIZE
    if budget_exhausted(state, settings):
        return FINALIZE
    return GENERATE


#: Destination maps. Passed to `add_conditional_edges` so LangGraph can draw
#: the graph and validate that every branch has a target.
VALIDATE_ROUTES = {GENERATE: GENERATE, EXECUTE: EXECUTE, FINALIZE: FINALIZE}
EXECUTE_ROUTES = {GENERATE: GENERATE, FINALIZE: FINALIZE}
FINALIZE_ROUTES = {END: END}