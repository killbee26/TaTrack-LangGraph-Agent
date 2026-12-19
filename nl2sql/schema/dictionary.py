"""
dictionary.py
=============
Loads the authored YAML fragments into typed specs, validates them against
the live schema, and exposes the join graph.

This is the source of truth for the whole pipeline. Documents, retrieval,
the mini-DDL, and SQL validation all read from here, so a mistake in this
file is a mistake everywhere.

Strict by default
-----------------
`ColumnSpec` and `TableSpec` use `extra="forbid"`, so a misspelled key is an
error naming the field rather than a value that quietly does nothing.
`role: primry` used to mean "this column is support" with no complaint.

Pass `strict=False` to downgrade unknown keys to warnings - useful the first
time you run against a dictionary written before the models existed, so you
learn everything that is wrong in one pass rather than one key per run.

Fragment merging
----------------
Six YAML files merge into one dictionary:

  * `entities` union; a duplicate entity across fragments is an error
  * `system_column_patterns`, `ignored_tables`, `ignored_table_patterns`
    union, so any fragment may add to them
  * tables merge COLUMN BY COLUMN, and individual column fields merge too

That last rule is what lets `data_dictionary.cardinality.yaml` flip
`high_cardinality` on fifty columns without restating their definitions.

Merging is additive for lists, with a consequence worth knowing: a later
fragment can ADD a synonym but cannot REMOVE one. Removing means editing the
fragment that declared it. This bit once - a follow-up file tried to narrow
`tracks` by dropping the bare synonym "search", and the union quietly kept
it.

Validation levels
-----------------
  errors    the dictionary names something the database lacks. Fatal: a
            document would be built describing a column that does not
            exist, which is the hallucination this design exists to stop.
  warnings  the database has a business-looking column nobody documented,
            so no question can retrieve it.
  excluded  columns deliberately classed as system or plumbing.
"""

from __future__ import annotations

import glob
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..models import (
    ColumnRole,
    ColumnSpec,
    EntitySpec,
    JunctionSpec,
    RelationshipSpec,
    TableSpec,
)

logger = logging.getLogger(__name__)

#: Columns the database is expected to have without the dictionary naming
#: them. Silences the "undocumented" warning for plumbing.
EXPECTED_MISSING = re.compile(
    r"^(?:id|created_at|updated_at|deleted_at|created_by|updated_by"
    r"|global_id|import_session_id|.*_id)$",
    re.I,
)

_UNION_KEYS = {"ignored_tables", "ignored_table_patterns", "system_column_patterns"}
_TABLE_LIST_FIELDS = {"synonyms", "caveats", "default_filters"}


class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    excluded: list[str] = Field(default_factory=list)
    ignored: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def render(self) -> str:
        lines = [f"  ERROR   {e}" for e in self.errors]
        lines += [f"  WARN    {w}" for w in self.warnings]
        lines.append(
            f"  -- {len(self.errors)} errors, {len(self.warnings)} warnings, "
            f"{len(self.excluded)} columns excluded as system/plumbing, "
            f"{len(self.ignored)} tables ignored by rule"
        )
        return "\n".join(lines)


class JoinEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    to: str
    kind: str = "belongs_to"
    #: The literal predicate. Authored or derived from a `references`
    #: marker, never guessed. Direction matters: the FK for clients lives on
    #: projects, and guessing produced `clients.id = projects.id` - a join
    #: that runs, returns rows, and is wrong.
    via: str = ""
    through: Optional[str] = None


class DataDictionary:
    """Merged, validated business metadata."""

    def __init__(self, raw: dict, strict: bool = True):
        self.raw = raw
        self.strict = strict
        self.database: str = raw.get("database", "")
        self.dialect: str = raw.get("dialect", "mysql")
        self.system_patterns = [re.compile(p) for p in
                                raw.get("system_column_patterns") or []]
        self.ignored_tables: set[str] = set(raw.get("ignored_tables") or [])
        self.ignored_table_patterns = [re.compile(p) for p in
                                       raw.get("ignored_table_patterns") or []]
        self.global_default_filters: dict = raw.get("global_default_filters") or {}
        self.entities: dict[str, EntitySpec] = {}
        self.tables: dict[str, TableSpec] = {}
        self.parse_warnings: list[str] = []
        #: Problems found during parsing. In strict mode these are raised
        #: together at the end rather than one per run - finding out about
        #: one typo, fixing it, and discovering the next is a miserable
        #: loop when six hand-written YAML files are involved.
        self.parse_errors: list[str] = []
        self._parse()
        if self.strict and self.parse_errors:
            raise ValueError(
                f"{len(self.parse_errors)} problem(s) in the dictionary:\n"
                + "\n".join(f"  - {e}" for e in self.parse_errors)
                + "\n\nLoad with strict=False to treat unknown keys as "
                  "warnings. Type errors are always fatal."
            )

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, pattern: str = "context/data_dictionary.*.yaml",
             strict: bool = True) -> "DataDictionary":
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"No dictionary fragments matched {pattern!r}")
        merged: dict[str, Any] = {"tables": {}, "entities": {}}

        for path in paths:
            fragment = yaml.safe_load(Path(path).read_text()) or {}
            for key, value in fragment.items():
                if key == "entities" and isinstance(value, dict):
                    overlap = set(merged["entities"]) & set(value)
                    if overlap:
                        raise ValueError(
                            f"{path}: entity {sorted(overlap)} already defined "
                            "in an earlier fragment. Entities do not merge; "
                            "each must be declared exactly once."
                        )
                    merged["entities"].update(value)
                elif key == "tables" and isinstance(value, dict):
                    for table_name, body in value.items():
                        body = body or {}
                        if table_name in merged["tables"]:
                            merged["tables"][table_name] = _merge_table(
                                merged["tables"][table_name], body)
                        else:
                            merged["tables"][table_name] = body
                elif key in _UNION_KEYS and isinstance(value, list):
                    existing = merged.setdefault(key, [])
                    existing.extend(v for v in value if v not in existing)
                else:
                    merged[key] = value

        logger.info("Merged %d fragments: %s", len(paths),
                    ", ".join(Path(p).name for p in paths))
        return cls(merged, strict=strict)

    def _parse(self) -> None:
        for name, body in (self.raw.get("entities") or {}).items():
            body = body or {}
            self.entities[name] = EntitySpec(
                name=name,
                label=body.get("label", name),
                description=(body.get("description") or "").strip(),
                root_table=body.get("root_table", ""),
                synonyms=[str(s).lower() for s in body.get("synonyms", [])],
            )

        for table_name, body in (self.raw.get("tables") or {}).items():
            body = body or {}
            columns: dict[str, ColumnSpec] = {}
            for column_name, column_body in (body.get("columns") or {}).items():
                clean = str(column_name).strip("`")
                column_body = dict(column_body or {})
                column_body.setdefault("role", "support")
                # A column matching a credential pattern is forced to system
                # whatever the author wrote, unless it is a key. This is the
                # guarantee that passwords and tokens are never embedded.
                if column_body["role"] != "key" and self._is_system(clean):
                    column_body["role"] = "system"
                columns[clean] = self._build(
                    ColumnSpec,
                    {**column_body, "table": table_name, "name": clean},
                    where=f"{table_name}.{clean}")

            payload: dict[str, Any] = {
                "name": table_name,
                "entity": body.get("entity", ""),
                "grain": (body.get("grain") or "").strip(),
                "description": (body.get("description") or "").strip(),
                "use_when": (body.get("use_when") or "").strip(),
                "synonyms": [str(s) for s in body.get("synonyms", [])],
                "caveats": [str(c).strip() for c in body.get("caveats", [])],
                "default_filters": list(body.get("default_filters", [])),
                "row_estimate": body.get("row_estimate"),
                "verified": bool(body.get("verified", True)),
                "columns": columns,
            }
            if body.get("relationship"):
                payload["relationship"] = self._build(
                    RelationshipSpec, body["relationship"],
                    where=f"{table_name}.relationship")
            if body.get("junction"):
                payload["junction"] = self._build(
                    JunctionSpec, body["junction"],
                    where=f"{table_name}.junction")

            self.tables[table_name] = self._build(TableSpec, payload,
                                                  where=table_name)

    def _build(self, model, payload: dict, where: str):
        """Construct a spec, accumulating problems rather than raising.

        Unknown keys are recoverable - drop them and carry on, recording a
        warning in lenient mode or an error in strict. A TYPE error is not
        recoverable, because there is no sensible value to substitute, so it
        is always recorded as an error and the field is dropped so parsing
        can continue and report the rest.
        """
        try:
            return model.model_validate(payload)
        except ValidationError as exc:
            unknown, bad_types = set(), []
            for error in exc.errors():
                field = error["loc"][0] if error["loc"] else "?"
                if error["type"] == "extra_forbidden":
                    unknown.add(field)
                else:
                    bad_types.append(f"{where}.{field}: {error['msg']} "
                                     f"(got {error.get('input')!r})")

            for key in sorted(unknown):
                message = f"{where}: unknown key {key!r}"
                if self.strict:
                    self.parse_errors.append(message)
                else:
                    self.parse_warnings.append(message + " ignored")
            self.parse_errors.extend(bad_types)

            drop = unknown | {e["loc"][0] for e in exc.errors()
                              if e["loc"] and e["type"] != "extra_forbidden"}
            try:
                return model.model_validate(
                    {k: v for k, v in payload.items() if k not in drop})
            except ValidationError:
                # Unrecoverable even after dropping - re-raise so the
                # failure is visible rather than producing a half-built spec.
                raise

    # ------------------------------------------------------------------

    def _is_system(self, column_name: str) -> bool:
        return any(p.match(column_name) for p in self.system_patterns)

    def _is_ignored_table(self, table_name: str) -> bool:
        if table_name in self.ignored_tables:
            return True
        return any(p.match(table_name) for p in self.ignored_table_patterns)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate_against(self, physical: dict) -> ValidationReport:
        report = ValidationReport(warnings=list(self.parse_warnings))
        physical_tables = physical.get("tables") or {}

        for table_name, table in self.tables.items():
            if table_name not in physical_tables:
                if table.verified:
                    report.errors.append(
                        f"table '{table_name}' is in the dictionary but not "
                        "in the database")
                else:
                    report.warnings.append(
                        f"table '{table_name}' is marked unverified and is "
                        "absent from the reference schema")
                continue

            actual = {str(n).strip("`") for n in
                      (physical_tables[table_name].get("columns") or {})}
            for column_name, column in table.columns.items():
                if column_name not in actual:
                    report.errors.append(
                        f"column '{table_name}.{column_name}' is in the "
                        "dictionary but not in the database")
                elif column.role is ColumnRole.SYSTEM:
                    report.excluded.append(column.qualified)

            for column_name in sorted(actual - set(table.columns)):
                if self._is_system(column_name) or EXPECTED_MISSING.match(column_name):
                    report.excluded.append(f"{table_name}.{column_name}")
                else:
                    report.warnings.append(
                        f"column '{table_name}.{column_name}' exists in the "
                        "database but is undocumented - no question can "
                        "retrieve it")

        for table_name in sorted(set(physical_tables) - set(self.tables)):
            if self._is_ignored_table(table_name):
                report.ignored.append(table_name)
            else:
                report.warnings.append(
                    f"table '{table_name}' exists in the database but is "
                    "undocumented")
        return report

    def apply_global_default_filters(self, physical: dict) -> list[str]:
        """Add `global_default_filters` to every table the rule fits.

        The YAML has declared "deleted_at IS NULL on every table that has
        the column" since the start, but nothing applied it - only tables
        with a hand-written `default_filters` entry got the predicate. An
        eval run showed the cost: `users` and `contacts` were counted with
        deleted rows included.

        Needs the PHYSICAL schema, because `deleted_at` is a system column
        and the dictionary deliberately does not document it. Returns the
        predicates added, so a caller can log them.
        """
        column = self.global_default_filters.get("soft_delete_column")
        rule = self.global_default_filters.get("rule")
        if not column or not rule:
            return []

        physical_tables = physical.get("tables") or {}
        added: list[str] = []
        for table_name, table in self.tables.items():
            actual = {str(n).strip("`") for n in
                      ((physical_tables.get(table_name) or {})
                       .get("columns") or {})}
            if column not in actual:
                continue
            qualified = f"{table_name}.{column}"
            if any(qualified in existing for existing in table.default_filters):
                continue
            predicate = rule.format(table=table_name)
            table.default_filters.append(predicate)
            added.append(predicate)
        return added

    # ------------------------------------------------------------------
    # Join graph
    # ------------------------------------------------------------------

    def join_graph(self) -> dict[str, list[JoinEdge]]:
        """Adjacency list built from three sources.

        1. `references` markers on columns. The most natural way to record
           an FK, and previously invisible to the graph - which left
           `candidate_project`, the central candidates-to-jobs link, with
           zero edges. Junction traversal could never fire for the most
           common join in the schema, and every candidate-to-job question
           depended on a few-shot example happening to demonstrate it.
        2. Authored `relationship` blocks.
        3. `junction` blocks, emitting many-to-many edges through the bridge.
        """
        graph: dict[str, list[JoinEdge]] = defaultdict(list)
        for name in self.tables:
            graph[name] = []

        for name, table in self.tables.items():
            for column in table.columns.values():
                if not column.references:
                    continue
                target, _, target_key = column.references.partition(".")
                target = target.strip("`")
                target_key = (target_key or "id").strip("`")
                if target not in self.tables or target == name:
                    continue
                predicate = f"{name}.{column.name} = {target}.{target_key}"
                graph[name].append(JoinEdge(to=target, kind="belongs_to",
                                            via=predicate))
                graph[target].append(JoinEdge(to=name, kind="has_many",
                                              via=predicate))

        for name, table in self.tables.items():
            rel = table.relationship
            if rel and rel.to and rel.to in self.tables:
                graph[name].append(JoinEdge(to=rel.to, kind=rel.kind,
                                            via=rel.via, through=rel.through))
                graph[rel.to].append(JoinEdge(to=name, kind=_invert(rel.kind),
                                              via=rel.via, through=rel.through))

        for name, table in self.tables.items():
            if not table.junction:
                continue
            left, right = table.junction.left, table.junction.right
            for source, target in ((left.table, right.table),
                                   (right.table, left.table)):
                if source in graph:
                    graph[source].append(JoinEdge(to=target,
                                                  kind="many_to_many",
                                                  through=name))
        return dict(graph)

    def is_lookup(self, table_name: str) -> bool:
        """A small reference table whose purpose is to name a code.

        Shared by the linker, which budgets lookups separately from business
        tables, and the validator, which does not demand soft-delete filters
        on them.
        """
        table = self.tables.get(table_name)
        if table is None or table.is_junction or len(table.columns) > 8:
            return False
        name_column = table.columns.get("name")
        return bool(name_column and name_column.enumerable)

    def referenced_tables(self, table_name: str) -> list[str]:
        """Tables this one points at through `references` markers."""
        table = self.tables.get(table_name)
        if table is None:
            return []
        targets: list[str] = []
        for column in table.columns.values():
            if not column.references:
                continue
            target = column.references.split(".")[0].strip("`")
            if target != table_name and target not in targets:
                targets.append(target)
        return targets

    def junction_between(self, left: str, right: str) -> Optional[str]:
        """Find a table bridging two others.

        Explicit `junction` blocks first, then any table carrying
        `references` to BOTH endpoints whose NAME mentions both.

        The name check keeps the fallback honest. `tasks` also holds FKs to
        candidates and projects, but it is a to-do list with its own
        identity, not a bridge - without the name test it was returned as
        the junction between them. In this schema, as in Laravel conventions
        generally, a real join table is named after what it joins.
        """
        for name, table in self.tables.items():
            if table.junction:
                pair = {table.junction.left.table, table.junction.right.table}
                if pair == {left, right}:
                    return name

        def stems(value: str) -> set[str]:
            return {part.rstrip("s") for part in value.split("_") if part}

        left_stems, right_stems = stems(left), stems(right)
        best: Optional[str] = None
        for name, table in self.tables.items():
            if name in (left, right):
                continue
            targets = {(c.references or "").split(".")[0].strip("`")
                       for c in table.columns.values() if c.references}
            if not {left, right} <= targets:
                continue
            name_stems = stems(name)
            if not (left_stems & name_stems and right_stems & name_stems):
                continue
            if best is None or len(table.columns) < len(self.tables[best].columns):
                best = name
        return best

    # ------------------------------------------------------------------

    def column(self, qualified: str) -> Optional[ColumnSpec]:
        if "." not in qualified:
            return None
        table_name, column_name = qualified.split(".", 1)
        table = self.tables.get(table_name)
        return table.columns.get(column_name.strip("`")) if table else None

    def stats(self) -> dict:
        columns = [c for t in self.tables.values() for c in t.columns.values()]
        graph = self.join_graph()
        return {
            "tables": len(self.tables),
            "entities": len(self.entities),
            "columns_documented": len(columns),
            "columns_embeddable": sum(1 for c in columns if c.embeddable),
            "columns_primary": sum(1 for c in columns
                                   if c.role is ColumnRole.PRIMARY),
            "columns_system": sum(1 for c in columns
                                  if c.role is ColumnRole.SYSTEM),
            "high_cardinality_columns": sum(1 for c in columns
                                            if c.high_cardinality),
            "ignored_tables": len(self.ignored_tables),
            "join_edges": sum(len(v) for v in graph.values()),
        }


# ---------------------------------------------------------------------------

def _merge_table(base: dict, extra: dict) -> dict:
    """Merge one table block into another, column by column."""
    merged = dict(base)
    for key, value in extra.items():
        if key in _TABLE_LIST_FIELDS and isinstance(value, list):
            existing = list(merged.get(key) or [])
            existing.extend(v for v in value if v not in existing)
            merged[key] = existing
        elif key == "columns" and isinstance(value, dict):
            columns = dict(merged.get("columns") or {})
            for column_name, column_body in value.items():
                if column_name in columns and isinstance(column_body, dict):
                    columns[column_name] = {**(columns[column_name] or {}),
                                            **column_body}
                else:
                    columns[column_name] = column_body
            merged["columns"] = columns
        elif key in ("relationship", "junction") and isinstance(value, dict):
            merged[key] = {**(merged.get(key) or {}), **value}
        else:
            merged[key] = value
    return merged


def _invert(kind: str) -> str:
    return {"has_many": "belongs_to", "belongs_to": "has_many",
            "has_one": "belongs_to",
            "many_to_many": "many_to_many"}.get(kind, kind)


def load_reference_schema(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())