"""
profile.py
==========
Samples the live database so documents can carry real values and real types.

What the profile adds
---------------------
  * distinct counts and sample values, which become Level C documents
  * detected type, which catches columns declared one way and stored another
  * numeric range
  * a report of TEXT columns holding NUMBERS, which is how `cast_to` gets
    set - and which found `ai_total_experience` storing '7 years'

Credential safety
-----------------
This is the one component that reads actual data, so it is the one place a
password could leak into an artifact on disk.

Columns matching `system_column_patterns` are SKIPPED ENTIRELY - not
sampled, not counted, never held in memory. The check happens before the
query is built, not after results return, because "we read it and then
discarded it" is not the same guarantee. Any column already classed
`system` in the dictionary is skipped for the same reason.

On the real database this skipped 17 columns: password hashes, access and
refresh tokens, `ms_graph_*` and `googleapis_*` credentials. The count is
reported so the number can be eyeballed against expectations.

Sampling strategy
-----------------
`SELECT c, COUNT(*) FROM (SELECT col FROM t LIMIT scan) GROUP BY c` rather
than a plain DISTINCT over the whole table. The inner LIMIT bounds the work
on large tables; the outer GROUP BY gives frequency, so samples are the
values that actually occur often rather than whatever the storage engine
returns first.

Per-column failures are caught and reported, never fatal. Several tables
hold empty-string timestamps from a legacy import which are illegal under
NO_ZERO_DATE; those columns simply go unprofiled rather than aborting the
run. Appending `?sql_mode=` to the connection URL clears strict modes for
the session and lets them through.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from ..models import ColumnRole
from .dictionary import DataDictionary

logger = logging.getLogger(__name__)

#: Rows scanned per column before grouping. Bounds work on large tables.
SCAN_LIMIT = 50_000
#: Distinct values kept per column.
SAMPLE_LIMIT = 50

#: Recognises a value that is entirely numeric, for the text-holding-numbers
#: report. Deliberately strict: '7 years' must NOT match, because the whole
#: point is to surface values that would silently truncate under CAST.
_NUMERIC = re.compile(r"^-?\d+(?:\.\d+)?$")


@dataclass
class ProfileReport:
    tables_profiled: int = 0
    columns_profiled: int = 0
    #: Documented columns matching a credential pattern, skipped before any
    #: query was built.
    columns_skipped_sensitive: int = 0
    #: Columns skipped as system/plumbing without being credentials -
    #: timestamps, soft-delete markers, audit ids.
    columns_skipped_system: int = 0
    failures: list[str] = field(default_factory=list)
    #: Text columns whose sampled values are all numeric - candidates for
    #: `cast_to` in the dictionary.
    numeric_text_columns: list[str] = field(default_factory=list)
    #: Values in those columns that are NOT numeric. These are the dangerous
    #: ones: MySQL's CAST reads leading digits and silently returns 0 or a
    #: truncated number, so a filter appears to work and quietly excludes or
    #: miscounts rows.
    non_numeric_values: dict[str, list[str]] = field(default_factory=dict)

    def render(self) -> str:
        lines = [
            f"Profiled {self.columns_profiled} columns across "
            f"{self.tables_profiled} tables.",
            f"Skipped {self.columns_skipped_sensitive} documented credential "
            f"column(s) and {self.columns_skipped_system} system/plumbing "
            "column(s); values were not read.",
            "Columns absent from the dictionary are never queried at all, so "
            "undocumented credentials cannot be reached by this profiler.",
        ]
        if self.numeric_text_columns:
            lines.append("\nText columns that actually hold numbers "
                         "(these need CAST):")
            lines += [f"  {c}" for c in self.numeric_text_columns]
        if self.non_numeric_values:
            lines.append("\nNon-numeric values in the above columns "
                         "(CAST silently returns 0 or a truncated number):")
            for column, values in self.non_numeric_values.items():
                lines.append(f"  {column}: " +
                             ", ".join(repr(v) for v in values[:5]))
        if self.failures:
            lines.append(f"\n{len(self.failures)} column(s) could not be "
                         "sampled:")
            lines += [f"  {f}" for f in self.failures[:20]]
        return "\n".join(lines)


class DatabaseProfiler:
    """Reads the live database to enrich the dictionary."""

    def __init__(self, engine, dictionary: DataDictionary,
                 scan_limit: int = SCAN_LIMIT,
                 sample_limit: int = SAMPLE_LIMIT):
        self.engine = engine
        self.dictionary = dictionary
        self.scan_limit = scan_limit
        self.sample_limit = sample_limit
        self.report = ProfileReport()

    # ------------------------------------------------------------------

    def profile(self, tables: Optional[Sequence[str]] = None) -> dict:
        names = list(tables) if tables else list(self.dictionary.tables)
        out: dict[str, Any] = {"version": "2.0", "tables": {}}

        for table_name in names:
            table = self.dictionary.tables.get(table_name)
            if table is None:
                continue
            logger.info("Profiling %s", table_name)
            out["tables"][table_name] = self._profile_table(table_name, table)
            self.report.tables_profiled += 1
        return out

    def _profile_table(self, table_name: str, table) -> dict:
        result: dict[str, Any] = {"row_count": self._row_count(table_name),
                                  "columns": {}}
        for column in table.columns.values():
            # The credential guard. Before any query is built.
            if column.role is ColumnRole.SYSTEM or column.sensitive:
                if self._is_credential(column.name):
                    self.report.columns_skipped_sensitive += 1
                    continue
            if self._is_credential(column.name):
                self.report.columns_skipped_sensitive += 1
                continue
            if column.role is ColumnRole.SYSTEM:
                self.report.columns_skipped_system += 1
                continue

            profile = self._profile_column(table_name, column.name)
            if profile is None:
                continue
            result["columns"][column.name] = profile
            self.report.columns_profiled += 1
            self._note_numeric_text(table_name, column.name, profile)
        return result

    def _is_credential(self, column_name: str) -> bool:
        return any(p.match(column_name)
                   for p in self.dictionary.system_patterns)

    # ------------------------------------------------------------------

    def _row_count(self, table_name: str) -> Optional[int]:
        from sqlalchemy import text as sa_text
        try:
            with self.engine.connect() as connection:
                value = connection.execute(
                    sa_text(f"SELECT COUNT(*) FROM `{table_name}`")).scalar()
            return int(value) if value is not None else None
        except Exception as exc:
            self.report.failures.append(f"{table_name} row count: {_brief(exc)}")
            return None

    def _profile_column(self, table_name: str,
                        column_name: str) -> Optional[dict]:
        from sqlalchemy import text as sa_text

        # NOTE the absence of `AND c <> ''`.
        #
        # That guard was here to drop blank strings, and it made every DATE
        # and TIMESTAMP column unprofilable: comparing a date to '' asks
        # MySQL to coerce an empty string into a date, which it refuses with
        # `1525 Incorrect DATE value: ''`. Thirty-four columns failed that
        # way, including candidates.created_at and
        # candidate_project.created_at - the two that "candidates added in
        # the last 5 days" depends on.
        #
        # The long-standing workaround was appending `?sql_mode=` to the
        # connection URL to disable strict mode. That silences the error
        # without fixing anything, and it weakens every other query on the
        # connection. The data was never the problem; the comparison was.
        #
        # Blanks are filtered in Python below, where '' is just a string.
        sql = sa_text(
            f"SELECT c AS v, COUNT(*) AS n FROM "
            f"(SELECT `{column_name}` AS c FROM `{table_name}` "
            f"LIMIT :scan) AS s "
            "WHERE c IS NOT NULL "
            "GROUP BY c ORDER BY n DESC LIMIT :lim"
        )
        try:
            with self.engine.connect() as connection:
                rows = connection.execute(
                    sql, {"scan": self.scan_limit,
                          "lim": self.sample_limit + 1}).fetchall()
        except Exception as exc:
            self.report.failures.append(
                f"{table_name}.{column_name}: {_brief(exc)}")
            return None

        # Fetch one MORE than we keep, so a column with more distinct
        # values than the sample limit can be told apart from one that
        # happens to have exactly that many.
        #
        # This was wrong for a long time: `distinct_count = len(samples)`
        # with samples capped at 50 meant a column holding 10,000 distinct
        # names reported 50, sailed under the `<= 60` value-document
        # ceiling, and emitted 50 value documents. The ceiling has never
        # filtered anything; the only thing holding the corpus together was
        # the hand-maintained `high_cardinality` list, which is why 66
        # columns needed flagging by hand.
        # Drop blanks here rather than in SQL, so the same code path works
        # for dates, numbers, and text alike.
        kept = [row for row in rows if str(row[0]).strip() != ""]
        overflowed = len(kept) > self.sample_limit
        samples = [str(row[0]) for row in kept[:self.sample_limit]]

        profile: dict[str, Any] = {
            "samples": samples,
            "detected_type": _detect_type(samples),
            #: True when the column has MORE distinct values than we
            #: sampled, so `distinct_count` is a floor rather than a count.
            "distinct_truncated": overflowed,
        }

        if overflowed:
            # Exact count, so the ceiling can do its job. One extra query
            # per wide column at build time, which is worth paying to stop
            # people's names entering the retrieval corpus.
            profile["distinct_count"] = self._distinct_count(
                table_name, column_name) or (self.sample_limit + 1)
        else:
            profile["distinct_count"] = len(samples)
        numeric = [float(s) for s in samples if _NUMERIC.match(s)]
        if numeric:
            profile["numeric_min"] = min(numeric)
            profile["numeric_max"] = max(numeric)
        return profile

    def _distinct_count(self, table_name: str,
                        column_name: str) -> Optional[int]:
        """Exact distinct count, bounded by the scan limit.

        Only called for columns that overflowed the sample, so most columns
        never pay for it.
        """
        from sqlalchemy import text as sa_text

        # Same reason as above: no `<> ''` comparison against a typed
        # column. A handful of blank rows in the count is harmless here -
        # this only decides whether a column is enumerable.
        sql = sa_text(
            f"SELECT COUNT(DISTINCT c) FROM "
            f"(SELECT `{column_name}` AS c FROM `{table_name}` "
            f"LIMIT :scan) AS s WHERE c IS NOT NULL")
        try:
            with self.engine.connect() as connection:
                value = connection.execute(
                    sql, {"scan": self.scan_limit}).scalar()
            return int(value) if value is not None else None
        except Exception as exc:
            self.report.failures.append(
                f"{table_name}.{column_name} distinct count: {_brief(exc)}")
            return None

    def _note_numeric_text(self, table_name: str, column_name: str,
                           profile: dict) -> None:
        """Flag text columns holding numbers, and the values that break CAST."""
        samples = profile.get("samples") or []
        if not samples or profile.get("detected_type") != "text":
            return
        numeric = [s for s in samples if _NUMERIC.match(s)]
        if len(numeric) < max(1, len(samples) // 2):
            return
        qualified = f"{table_name}.{column_name}"
        self.report.numeric_text_columns.append(qualified)
        offenders = [s for s in samples if not _NUMERIC.match(s)]
        if offenders:
            self.report.non_numeric_values[qualified] = offenders


# ---------------------------------------------------------------------------

def _detect_type(samples: Sequence[str]) -> str:
    if not samples:
        return "unknown"
    lowered = {s.strip().lower() for s in samples}
    if lowered <= {"0", "1", "true", "false"}:
        return "boolean"
    if all(_NUMERIC.match(s) for s in samples):
        return "number"
    if all(re.match(r"^\d{4}-\d{2}-\d{2}", s) for s in samples):
        return "date"
    return "text"


def _brief(exc: Exception) -> str:
    text = re.sub(r"\[SQL:.*", "", str(exc), flags=re.DOTALL)
    text = re.sub(r"\(Background on this error.*", "", text, flags=re.DOTALL)
    return " ".join(text.split())[:200]


def write_profile(profile: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2, default=str))


def read_profile(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())