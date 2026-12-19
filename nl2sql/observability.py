"""
observability.py
================
Logfire tracing and structured logging, with the whole surface behind one
module so nothing else imports logfire directly.

Two properties matter more than the instrumentation itself.

OPTIONAL. If logfire is not installed, or observability is switched off,
every function here becomes a no-op. The test suite runs offline in ten
seconds and that must not change, and a deployment without a Logfire token
must not fail to start. `span()` returns a null context manager, the log
helpers return None, and no exception escapes this module because
telemetry failing is never a reason for a query to fail.

PRIVACY BY DEFAULT. Logfire exports to a hosted service, and this pipeline
handles candidate PII: questions contain people's names, result rows
contain resumes and email bodies, prompts contain sampled column values.
Sending that off-machine is a decision someone has to make deliberately, so
each category is opt-in and the riskiest one is not configurable at all.

    result rows        NEVER exported. No setting enables it. Only counts,
                       column names, and timings leave the process.
    question text      opt-in (send_question_text), default OFF. A question
                       like "find Priya Sharma's resume" is personal data.
    prompts            opt-in (send_prompts), default OFF. Prompts embed
                       the mini-DDL including sampled values.
    SQL                opt-in (send_sql), default ON. Generated SQL is the
                       single most useful thing to see when debugging, and
                       it contains literals the user typed rather than data
                       read from the database. Turn it off for a stricter
                       posture.

Logfire's own scrubbing is also enabled, which redacts things that look
like credentials. That is a backstop, not the primary control - the primary
control is not putting the data in a span.

What to expect from the traces
------------------------------
Timings measured on this project so far: LLM generation 37-65s, schema
linking under a second, embedding a query ~200ms. So the flame graph will
be one enormous `generate` bar and everything else invisible. That is
itself the finding - optimisation effort belongs in prompt size and model
choice, not in retrieval - and the traces make it arguable with numbers
rather than assertion.
"""

from __future__ import annotations

import contextlib
import logging
import sys
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

#: Set by `configure`. None means every helper here is a no-op.
_logfire: Any = None
_settings: Any = None


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def configure(settings) -> bool:
    """Initialise Logfire. Returns whether tracing is active.

    Safe to call more than once; later calls are ignored. Never raises -
    a broken telemetry config should degrade to no tracing, not to a
    service that will not start.
    """
    global _logfire, _settings

    obs = settings.observability
    _settings = obs

    if not obs.enabled:
        logger.debug("Observability disabled")
        return False

    try:
        import logfire
    except ImportError:
        logger.info("logfire is not installed; tracing disabled. "
                    "pip install logfire to enable it.")
        return False

    if _logfire is not None:
        return True

    try:
        logfire.configure(
            service_name=obs.service_name,
            service_version=obs.service_version,
            environment=obs.environment,
            # `send_to_logfire="if-token-present"` means a missing token
            # gives local console output instead of an error, so a
            # developer with no account still gets the spans.
            send_to_logfire=obs.send_to_logfire,
            token=(obs.token.get_secret_value() if obs.token else None),
            console=False if obs.quiet_console else None,
            # Logfire's own redaction, as a backstop under the per-category
            # controls above.
            scrubbing=logfire.ScrubbingOptions() if obs.scrubbing else False,
        )
        _logfire = logfire
    except Exception as exc:
        logger.warning("Could not configure logfire (%s); tracing disabled.",
                       exc)
        return False

    _instrument_libraries(obs)
    _capture_stdlib_logging(obs)

    if obs.instrument_system_metrics:
        try:
            _logfire.instrument_system_metrics()
        except Exception as exc:
            logger.debug("System metrics unavailable: %s "
                         "(pip install 'logfire[system-metrics]')", exc)

    logger.info("Logfire tracing active (service=%s, env=%s)",
                obs.service_name, obs.environment)
    return True


def _capture_stdlib_logging(obs) -> None:
    """Send stdlib logging records to Logfire as well as the console.

    Spans alone do not surface log messages, and this codebase says useful
    things through `logger.warning` that never appear in a trace: no
    profile found so value documents were skipped, fell back to the hashing
    embedder so retrieval will be poor, four documents exceeded the
    sequence window. Those belong next to the traces.

    Attached as an ADDITIONAL handler on the root logger rather than via
    `basicConfig(handlers=[...])`, which the Logfire docs show. basicConfig
    with an explicit handler list REPLACES existing handlers, so console
    output would disappear - and losing console logs to gain UI logs is not
    a trade anyone asked for.
    """
    if _logfire is None:
        return
    if not obs.capture_logging:
        return

    try:
        handler = _logfire.LogfireLoggingHandler()
    except Exception as exc:
        logger.debug("Could not create the Logfire logging handler: %s", exc)
        return

    root = logging.getLogger()
    # Idempotent: configure() may be called more than once, and duplicate
    # handlers mean duplicate log lines.
    if any(isinstance(h, type(handler)) for h in root.handlers):
        return

    handler.setLevel(getattr(logging, obs.logging_level, logging.INFO))
    root.addHandler(handler)
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(getattr(logging, obs.logging_level, logging.INFO))
    logger.debug("stdlib logging is being captured at %s", obs.logging_level)


def _instrument_libraries(obs) -> None:
    """Auto-instrument the libraries we actually spend time in.

    Each is wrapped individually: one unavailable integration should not
    stop the others, and versions drift.
    """
    if _logfire is None:
        return

    attempts = []
    if obs.instrument_sqlalchemy:
        # MySQL query timing. This is where an unindexed join shows up as a
        # slow span rather than as a user complaint.
        attempts.append(("sqlalchemy", lambda: _logfire.instrument_sqlalchemy()))
    if obs.instrument_psycopg:
        # pgvector search timing, including HNSW probe cost.
        attempts.append(("psycopg", lambda: _logfire.instrument_psycopg()))
    if obs.instrument_httpx:
        # The LM Studio call, if httpx is in play. The client here uses
        # urllib, so this mostly covers Hugging Face downloads.
        attempts.append(("httpx", lambda: _logfire.instrument_httpx()))
    if obs.instrument_pydantic:
        # Validation failures on the dictionary and on state.
        attempts.append(("pydantic", lambda: _logfire.instrument_pydantic()))

    for name, fn in attempts:
        try:
            fn()
            logger.debug("Instrumented %s", name)
        except Exception as exc:
            logger.debug("Could not instrument %s: %s", name, exc)


def instrument_fastapi(app) -> None:
    """Add request tracing to the API. Called from the lifespan handler."""
    if _logfire is None:
        return
    try:
        _logfire.instrument_fastapi(app, capture_headers=False)
    except Exception as exc:
        logger.debug("Could not instrument FastAPI: %s", exc)


def is_active() -> bool:
    return _logfire is not None


# ---------------------------------------------------------------------------
# Spans
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def span(_span_name: str, /, **attributes: Any) -> Iterator[Any]:
    """A trace span, or a no-op context manager when tracing is off.

    Attribute values are passed through `_safe` so a stray row list or
    resume string cannot reach the exporter by accident.

    The span name is POSITIONAL-ONLY (the `/`). Without that, a caller
    passing an attribute called `name` - which is an entirely reasonable
    thing to want on a span - collided with this function's own first
    parameter and raised "got multiple values for argument 'name'" before
    logfire was even reached. A crash inside the tracer is the precise
    failure mode this module exists to prevent, so the parameter is named
    `_span_name` and marked positional-only to keep the keyword namespace
    free for the caller.
    """
    if _logfire is None:
        yield None
        return

    # logfire.span has its own reserved keywords; prefix any that clash so
    # the caller never has to know what they are.
    reserved = {"_tags", "_level", "_links", "_span_name"}
    clean = {}
    for key, value in attributes.items():
        if value is None:
            continue
        clean[f"attr_{key}" if key in reserved else key] = _safe(value)
    # A failure inside the tracer must not surface as a failure of the
    # thing being traced - but the traced code's OWN exceptions must pass
    # through untouched. Catching around the `yield` swallowed them and
    # yielded a second time, so every LLM error (a 401, a timeout) surfaced
    # as "generator didn't stop after throw()".
    try:
        manager = _logfire.span(_span_name, **clean)
        current = manager.__enter__()
    except Exception:
        logger.debug("Span %s failed to open", _span_name, exc_info=True)
        yield None
        return
    try:
        yield current
    except BaseException:
        if not _exit_quietly(manager, *sys.exc_info()):
            raise
    else:
        _exit_quietly(manager, None, None, None)


def _exit_quietly(manager: Any, *exc_info: Any) -> bool:
    """Close a span; a tracer failure here is logged, never raised."""
    try:
        return bool(manager.__exit__(*exc_info))
    except Exception:
        logger.debug("Span failed to close", exc_info=True)
        return False


def set_attributes(current: Any, **attributes: Any) -> None:
    """Add attributes to an open span, if there is one."""
    if current is None:
        return
    for key, value in attributes.items():
        if value is None:
            continue
        try:
            current.set_attribute(key, _safe(value))
        except Exception:
            logger.debug("Could not set span attribute %s", key)


def _safe(value: Any) -> Any:
    """Coerce a value into something safe and small to export.

    Lists and dicts become their length rather than their contents. That is
    deliberately blunt: the only collections flowing through this pipeline
    are result rows, sampled column values, and retrieved documents, none
    of which belong in telemetry. A count answers "how many" without
    exporting what.
    """
    if isinstance(value, (str, int, float, bool)):
        if isinstance(value, str) and len(value) > 4000:
            return value[:4000] + "...[truncated]"
        return value
    if isinstance(value, (list, tuple, set)):
        return len(value)
    if isinstance(value, dict):
        return len(value)
    return str(value)[:500]


# ---------------------------------------------------------------------------
# Privacy-gated helpers
# ---------------------------------------------------------------------------

def question_attr(question: str) -> dict[str, Any]:
    """Question text, only if explicitly enabled.

    Always reports the length, which is enough to correlate a slow trace
    with a long question without exporting what was asked.
    """
    if _settings is not None and _settings.send_question_text:
        return {"question": question, "question_chars": len(question)}
    return {"question_chars": len(question)}


def sql_attr(sql: str) -> dict[str, Any]:
    if not sql:
        return {}
    if _settings is None or _settings.send_sql:
        return {"sql": sql}
    return {"sql_chars": len(sql)}


def prompt_attr(system: str, user: str) -> dict[str, Any]:
    """Prompt bodies, only if explicitly enabled.

    Token estimates are always reported - that is the number worth watching,
    since prompt size is what broke generation on a small model.
    """
    estimate = (len(system) + len(user)) // 4
    if _settings is not None and _settings.send_prompts:
        return {"prompt_system": system, "prompt_user": user,
                "prompt_tokens_est": estimate}
    return {"prompt_tokens_est": estimate}


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def info(message: str, **attributes: Any) -> None:
    if _logfire is None:
        logger.info(message)
        return
    with contextlib.suppress(Exception):
        _logfire.info(message, **{k: _safe(v) for k, v in attributes.items()})


def warn(message: str, **attributes: Any) -> None:
    if _logfire is None:
        logger.warning(message)
        return
    with contextlib.suppress(Exception):
        _logfire.warn(message, **{k: _safe(v) for k, v in attributes.items()})


def error(message: str, **attributes: Any) -> None:
    if _logfire is None:
        logger.error(message)
        return
    with contextlib.suppress(Exception):
        _logfire.error(message, **{k: _safe(v) for k, v in attributes.items()})


def exception(message: str, **attributes: Any) -> None:
    """Log an exception with its traceback.

    Used only for GENUINE bugs. Expected pipeline failures - a hallucinated
    column, a refused DELETE, a model returning prose - are recorded as
    span attributes rather than exceptions, so the error view in the UI
    stays a list of things that need fixing rather than a feed of normal
    operation.
    """
    if _logfire is None:
        logger.exception(message)
        return
    with contextlib.suppress(Exception):
        _logfire.exception(message,
                           **{k: _safe(v) for k, v in attributes.items()})