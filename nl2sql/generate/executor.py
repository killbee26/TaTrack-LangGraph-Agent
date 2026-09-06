"""
executor.py
===========
Runs validated SQL with guardrails, and classifies failures so the repair
loop knows what to do with them.

Guardrails
----------
LIMIT INJECTION   any statement without one gets a cap. A generated query
                  missing its WHERE clause would otherwise pull the whole
                  candidates table.
TIMEOUT           MySQL's MAX_EXECUTION_TIME hint, bounding a pathological
                  join at the server rather than on the client socket.
STATEMENT TYPE    re-checked here even though the validator rejects it
                  first, because this is the component holding a live
                  connection and the cost of being wrong is highest.

Do not re-render the SQL
------------------------
An earlier version round-tripped every statement through sqlglot to add the
LIMIT. That rewrites dialect constructs even when nothing needs changing -
`x REGEXP 'p'` becomes `REGEXP_LIKE(x, 'p')`, which does not exist before
MySQL 8.0.4. What runs should be what the model wrote, modified only where
a guardrail requires it, so LIMIT is appended textually on a new line
(which also terminates any trailing `--` comment).

Error classification
--------------------
REPAIRABLE   unknown column or table, syntax error, ambiguous column,
             group-by violation. The message names the problem and a model
             can act on it.
TERMINAL     access denied, connection lost, timeout. Retrying reproduces
             the failure exactly; the loop should stop and report.

Empty results are NOT an error and never trigger a repair. See pipeline for
why that distinction carries so much weight.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Optional

from .. import observability as obs
from ..config import DatabaseSettings
from ..models import ExecutionResult

logger = logging.getLogger(__name__)

#: MySQL errors a model can plausibly fix from the message alone.
REPAIRABLE_CODES = frozenset({
    1054,  # unknown column
    1146,  # table doesn't exist
    1064,  # syntax error
    1052,  # ambiguous column
    1305,  # function does not exist
    1055,  # ONLY_FULL_GROUP_BY violation
    1140,  # aggregate mixed with non-aggregate
    1247,  # reference not supported
    1109,  # unknown table in scope
    1582,  # wrong argument count
    1630,  # function does not exist (alt spelling)
})

#: Errors where retrying is pointless.
TERMINAL_CODES = frozenset({
    1044, 1045, 1142, 1143,  # access denied
    2003, 2006, 2013,        # connection failures
    3024,                    # MAX_EXECUTION_TIME exceeded
    1317,                    # query interrupted
})

_WRITE_STATEMENT = re.compile(
    r"^\s*(INSERT|UPDATE|DELETE|DROP|TRUNCATE|ALTER|GRANT|CREATE|REPLACE)\b",
    re.I)


class SqlExecutor:
    """Executes SELECT statements with guardrails."""

    def __init__(self, engine, settings: Optional[DatabaseSettings] = None):
        """`engine` is a SQLAlchemy Engine, passed in rather than built here
        so the caller owns connection lifecycle and the profiler can share
        it."""
        self.engine = engine
        self.settings = settings or DatabaseSettings()

    # ------------------------------------------------------------------

    def execute(self, sql: str, params: Optional[dict[str, Any]] = None,
                row_limit: Optional[int] = None) -> ExecutionResult:
        from sqlalchemy import text as sa_text

        limit = row_limit if row_limit is not None else self.settings.row_limit
        prepared = self.prepare(sql, row_limit=limit)

        with obs.span("db.execute", row_limit=limit,
                      timeout_ms=self.settings.timeout_ms) as sp:
            started = time.time()
            try:
                with self.engine.connect() as connection:
                    cursor = connection.execute(sa_text(prepared),
                                                params or {})
                    columns = list(cursor.keys())
                    # One extra row detects truncation without a second
                    # query.
                    fetched = cursor.fetchmany(limit + 1)
            except Exception as exc:
                code = _error_code(exc)
                obs.set_attributes(sp, ok=False, mysql_errno=code,
                                   terminal=code in TERMINAL_CODES)
                return ExecutionResult(
                    ok=False, error=_clean_error(exc), error_code=code,
                    terminal=code in TERMINAL_CODES,
                    elapsed_ms=int((time.time() - started) * 1000),
                    executed_sql=prepared)

            rows = [dict(zip(columns, row)) for row in fetched[:limit]]
            # Counts and column NAMES only. Row contents are never
            # exported, under any setting.
            obs.set_attributes(sp, ok=True, row_count=len(rows),
                               columns=",".join(columns)[:500],
                               truncated=len(fetched) > limit)
            return ExecutionResult(
                ok=True, rows=rows, columns=columns, row_count=len(rows),
                truncated=len(fetched) > limit,
                elapsed_ms=int((time.time() - started) * 1000),
                executed_sql=prepared)

    # ------------------------------------------------------------------

    def prepare(self, sql: str, row_limit: Optional[int] = None) -> str:
        """Apply guardrails and return exactly what will run."""
        limit = row_limit if row_limit is not None else self.settings.row_limit
        sql = sql.strip().rstrip(";").strip()

        if _WRITE_STATEMENT.match(sql):
            raise ValueError(
                "Refusing to execute a non-SELECT statement. The validator "
                "should have caught this; reaching here means something "
                "bypassed it.")

        if not re.search(r"\bLIMIT\b\s+\d+", sql, re.I):
            # Newline first, so a trailing `-- comment` cannot swallow it.
            sql = f"{sql}\nLIMIT {limit}"
        return self._add_timeout_hint(sql)

    def _add_timeout_hint(self, sql: str) -> str:
        """MySQL optimizer hint, immediately after the leading SELECT.

        sqlglot does not model MySQL hints, so this is textual by necessity.
        A WITH-prefixed statement gets no hint rather than a syntactically
        invalid one.
        """
        if self.settings.timeout_ms <= 0:
            return sql
        if re.search(r"MAX_EXECUTION_TIME", sql, re.I):
            return sql
        return re.sub(
            r"^(\s*SELECT)\b",
            rf"\1 /*+ MAX_EXECUTION_TIME({self.settings.timeout_ms}) */",
            sql, count=1, flags=re.I)


# ---------------------------------------------------------------------------

def _error_code(exc: Exception) -> Optional[int]:
    original = getattr(exc, "orig", None)
    args = getattr(original, "args", None) if original is not None else None
    if args and isinstance(args[0], int):
        return args[0]
    match = re.search(r"\((\d{4})[,)]", str(exc))
    return int(match.group(1)) if match else None


def _clean_error(exc: Exception) -> str:
    """A short error suitable for feeding back to the model.

    SQLAlchemy wraps errors in a block repeating the whole statement and
    appending a docs URL. Sending that back wastes context and buries the
    message the model needs.
    """
    text = str(exc)
    text = re.sub(r"\(Background on this error at:.*?\)", "", text, flags=re.S)
    text = re.sub(r"\[SQL:.*?\]", "", text, flags=re.S)
    text = re.sub(r"\[parameters:.*?\]", "", text, flags=re.S)
    return " ".join(text.split())[:600]


def is_repairable(code: Optional[int]) -> bool:
    """Unknown codes are treated as repairable.

    Optimistic on purpose: an unrecognised error costs one wasted attempt,
    whereas wrongly classifying a fixable error as terminal loses the answer
    outright.
    """
    return code not in TERMINAL_CODES if code is not None else True