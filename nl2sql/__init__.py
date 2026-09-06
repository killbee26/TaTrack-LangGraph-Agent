"""
nl2sql
======
Natural-language questions against the recruitment database.

Why this file has code in it
----------------------------
LangGraph's own tracing is emitted through LangSmith's OpenTelemetry bridge,
and enabling that bridge is done with three environment variables that
LangSmith reads AT IMPORT TIME:

    LANGSMITH_OTEL_ENABLED   route LangSmith's instrumentation to OTEL
    LANGSMITH_OTEL_ONLY      do NOT also send to LangSmith's own cloud
    LANGSMITH_TRACING        emit traces at all

"Before LangGraph is imported" is the constraint, and it is not satisfiable
from `observability.configure()`: that runs inside the API lifespan handler
or `ask.py:main()`, long after `nl2sql.graph.build` has imported langgraph at
module scope. Setting them there produces no LangGraph spans and no error -
the least helpful combination.

Package `__init__` is the earliest available hook. Importing anything under
`nl2sql.` executes this file first, and langgraph is only ever imported from
inside `nl2sql.graph.*`, so this runs strictly before it.

`LANGSMITH_OTEL_ONLY=true` matters for a second reason: without it LangSmith
also ships traces to its own hosted service, which needs an account this
project does not have. With it, spans go only to whatever OTEL exporter
Logfire configured.

The variables are set only when observability is enabled, and an existing
value is never overwritten - someone who has deliberately configured
LangSmith keeps their configuration.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

__all__ = ["__version__"]
__version__ = "2.0.0"

#: The bridge variables, with the values LangGraph tracing needs.
_LANGSMITH_OTEL_VARS = {
    "LANGSMITH_OTEL_ENABLED": "true",
    # Without this, LangSmith also targets its own cloud, which needs an
    # account. Only the OTEL side is wanted.
    "LANGSMITH_OTEL_ONLY": "true",
    "LANGSMITH_TRACING": "true",
}


def _env_flag(name: str) -> bool:
    """Read a boolean from the environment, falling back to `.env`.

    Runs at import time, before `Settings` exists, so pydantic-settings is
    not available - and these flags normally live in `.env`, which has not
    been loaded yet at this point.
    """
    value = os.environ.get(name)
    if value is None:
        try:
            from dotenv import dotenv_values
            value = (dotenv_values(
                os.environ.get("NL2SQL_ENV_FILE", ".env")) or {}).get(name)
        except Exception:
            return False
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def _observability_requested() -> bool:
    """Whether tracing is switched on, read as cheaply as possible.

    This runs at import time, before `Settings` exists, so it cannot use
    pydantic-settings. It reads the process environment and then falls back
    to parsing `.env` directly - because `NL2SQL_OBS_ENABLED` normally lives
    in `.env`, which pydantic-settings has not loaded yet at this point.
    """
    return _env_flag("NL2SQL_OBS_ENABLED")


def _enable_langgraph_tracing() -> None:
    """Enable the bridge, only when BOTH flags are on.

    Gated separately from tracing in general because LangSmith's
    instrumentation serialises node state - including result rows - and so
    bypasses every export control in ObservabilitySettings. See
    `instrument_langgraph` there for the full reasoning.
    """
    if not _observability_requested():
        return
    if not _env_flag("NL2SQL_OBS_INSTRUMENT_LANGGRAPH"):
        return
    for key, value in _LANGSMITH_OTEL_VARS.items():
        # setdefault semantics: never clobber a deliberate setting.
        if key not in os.environ:
            os.environ[key] = value
    logger.debug("LangSmith OTEL bridge enabled for LangGraph tracing")


_enable_langgraph_tracing()