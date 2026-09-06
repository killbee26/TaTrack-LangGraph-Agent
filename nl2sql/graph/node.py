"""
node.py
=======
A decorator that turns silent state loss into an exception.

The bug this exists for
-----------------------
In the original agent, a node returned a field that was not a declared
channel. LangGraph dropped it, the next node read a default, and the agent
behaved as though a whole step had never run. No exception, no log line.
Tracking it down took hours.

The obvious fix - declare state as a Pydantic model with `extra="forbid"` -
does NOT work, and it is worth being precise about why. LangGraph filters a
node's returned dict against the known channels BEFORE handing anything to
the state schema, so unknown keys are discarded upstream of validation.
Pydantic never sees them. Verified directly:

    def bad(state): return {"typo_field": "lost forever"}
    # -> runs cleanly, field silently gone

So the check has to happen at the node boundary, on the way out. That is
what `@node` does: compare the returned keys against the state model's
fields and raise on anything unrecognised, with a suggestion when the key
looks like a near-miss for a real one.

Cost is one set comparison per node call. In exchange, a typo becomes a
stack trace at the line that caused it.

Usage
-----
    @node(PipelineState)
    def link_schema(state: PipelineState, deps: Deps) -> dict:
        return {"linked": linked_schema}

Nodes take `(state, deps)` and return a partial dict. Dependencies are
injected rather than stored in state, because live connections and loaded
models are not JSON-serialisable and state gets checkpointed.
"""

from __future__ import annotations

import functools
import logging
from difflib import get_close_matches
from typing import Any, Callable, Type, TypeVar

from pydantic import BaseModel

from .. import observability as obs

logger = logging.getLogger(__name__)

StateT = TypeVar("StateT", bound=BaseModel)


class UndeclaredStateField(KeyError):
    """A node tried to write a field the state schema does not declare."""


def node(state_model: Type[BaseModel], *, name: str | None = None):
    """Wrap a node so undeclared return keys raise instead of vanishing."""

    allowed = set(state_model.model_fields)

    def decorator(function: Callable[..., dict[str, Any]]):
        label = name or function.__name__

        @functools.wraps(function)
        def wrapper(state, *args, **kwargs):
            # One span per node, so the flame graph answers "which stage is
            # slow" without any per-node instrumentation. Wrapping here
            # rather than in each node means a new node is traced the
            # moment it is decorated - there is nothing to remember.
            with obs.span(f"node.{label}") as current:
                result = function(state, *args, **kwargs)
                if isinstance(result, dict):
                    obs.set_attributes(current,
                                       **_span_attributes(label, result))

            if result is None:
                # A node that writes nothing is legitimate - a pure routing
                # or logging step - but it is also what a forgotten `return`
                # looks like, so say so at debug level.
                logger.debug("Node %s returned no state update", label)
                return {}

            if not isinstance(result, dict):
                raise TypeError(
                    f"Node {label!r} returned {type(result).__name__}, "
                    "expected a dict of state updates."
                )

            unknown = set(result) - allowed
            if unknown:
                hints = []
                for key in sorted(unknown):
                    close = get_close_matches(key, allowed, n=1, cutoff=0.6)
                    hints.append(f"{key!r}" + (f" (did you mean {close[0]!r}?)"
                                               if close else ""))
                raise UndeclaredStateField(
                    f"Node {label!r} tried to write "
                    f"{', '.join(hints)}, which {state_model.__name__} does "
                    f"not declare. LangGraph would DISCARD these silently - "
                    f"add the field to the state model, or fix the key."
                )
            return result

        wrapper.__nl2sql_node__ = label  # type: ignore[attr-defined]
        return wrapper

    return decorator


def _span_attributes(label: str, result: dict[str, Any]) -> dict[str, Any]:
    """The few fields worth attaching per node.

    Deliberately narrow. Everything here is a count, a flag, or an
    identifier - never a row, never a document, never a sample value.
    `obs._safe` would reduce a collection to its length anyway, but naming
    the fields explicitly makes the export surface reviewable rather than
    implicit.
    """
    attributes: dict[str, Any] = {}

    linked = result.get("linked")
    if linked is not None:
        attributes["tables"] = ", ".join(linked.tables)
        attributes["table_count"] = len(linked.tables)
        attributes["schema_tokens_est"] = linked.estimated_tokens()

    few_shot = result.get("few_shot")
    if few_shot is not None:
        attributes["example_ids"] = ", ".join(few_shot.example_ids)
        attributes["used_baseline"] = few_shot.used_baseline

    if result.get("sql"):
        attributes.update(obs.sql_attr(result["sql"]))
    if result.get("attempt_number"):
        attributes["attempt"] = result["attempt_number"]

    kind = result.get("failure_kind")
    if kind is not None and getattr(kind, "value", "none") != "none":
        attributes["failure_kind"] = kind.value
        # The failure text is the actionable part - which column was
        # hallucinated, which statement was refused - and contains schema
        # names rather than data.
        attributes["failure"] = (result.get("failure") or "")[:600]

    execution = result.get("execution")
    if execution is not None:
        attributes["row_count"] = execution.row_count
        attributes["db_ms"] = execution.elapsed_ms
        attributes["db_ok"] = execution.ok
        if execution.error_code:
            attributes["mysql_errno"] = execution.error_code

    if "row_count" in result and execution is None:
        attributes["row_count"] = result["row_count"]

    return attributes


def build_checkpoint_serde(state_model: Type[Any]) -> Any:
    """A serializer whose msgpack allowlist is derived from the state schema.

    LangGraph logs this on every checkpoint read:

        Deserializing unregistered type nl2sql.models.LinkedSchema from
        checkpoint. This will be blocked in a future version.

    Two earlier attempts at silencing it failed, and both failures are
    worth recording because each looked like success.

    The first pushed a hand-written tuple of models into
    `langgraph.checkpoint.serde.jsonplus.allowed_msgpack_modules`. That
    symbol does not exist in langgraph 1.2, and the code checked for it and
    returned quietly - so it looked like registration and did nothing.

    The second used the real API, `checkpointer.with_allowlist(...)`. That
    is the documented route and it is still a no-op here, for a reason only
    visible in the source: the default `_allowed_msgpack_modules` is `True`,
    meaning "allow everything, but warn". Merging an explicit allowlist
    into `True` changes nothing, so `with_allowlist` returns the
    checkpointer unchanged. Verified by counting the LOG channel rather
    than Python warnings - the messages are logged, not warned, which is
    also why a test using pytest's `recwarn` measured zero and passed while
    seven warnings were being emitted.

    The working approach is to construct the serializer with an EXPLICIT
    allowlist so the permissive default never applies. `curated_core_allowlist`
    supplies LangGraph's own safe types; `build_serde_allowlist` walks the
    state model and collects every nested Pydantic model, enum, and
    dataclass, so adding a field to state needs no change here.

    Returns None when this langgraph version exposes neither API, in which
    case the caller leaves the checkpointer alone and the warnings remain
    harmless.
    """
    try:
        from langgraph._internal._serde import (build_serde_allowlist,
                                                curated_core_allowlist)
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    except ImportError:  # pragma: no cover - older or newer langgraph
        logger.debug("No serde allow-list API in this langgraph version")
        return None

    allowlist = curated_core_allowlist() | build_serde_allowlist(
        schemas=[state_model])
    return JsonPlusSerializer(allowed_msgpack_modules=allowlist)


def with_checkpoint_allowlist(checkpointer: Any,
                              state_model: Type[Any]) -> Any:
    """Attach the derived serializer to a checkpointer, if possible."""
    if checkpointer is None:
        return checkpointer
    serde = build_checkpoint_serde(state_model)
    if serde is None:
        return checkpointer
    try:
        checkpointer.serde = serde
    except Exception as exc:  # pragma: no cover - immutable checkpointer
        logger.debug("Could not set checkpointer serde: %s", exc)
    return checkpointer