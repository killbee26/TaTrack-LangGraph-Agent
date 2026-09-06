"""
documents.py
============
Turns the dictionary into the documents that get embedded.

Three levels, each answering a different retrieval question:

  Level A  one per table   "which tables does this question touch?"
  Level B  one per column  "which columns, precisely?"
  Level C  one per value   "which literal is meant?"

Level C policy, and why it is strict
------------------------------------
Value documents earn their place for CLOSED enumerable lists - pipeline
stages, activity types, task states. They are actively harmful for open
text, and this was learned the expensive way: an early build emitted 560
value documents because many free-text columns happened to show fewer than
sixty distinct values in a production sample. The corpus filled with things
like

    Value: 'Priya Sharma'
    Is one of the possible values of candidates.in_first_name.

which cannot help route a question anywhere, competes with real signal in
the retriever, and costs tokens. The corrected build emits 212.

Emission requires ALL of:

  * role is primary or support
  * `high_cardinality` is NOT set - the hard block, applied to names,
    companies, titles, addresses
  * the live sample shows <= VALUE_DOC_MAX_DISTINCT distinct values
  * detected type is text or boolean
  * a POSITIVE enumerable signal: `enumerable: true`, a `value_map`, or a
    status/type/category-shaped column name

That last gate is the one that matters. Without it, a small incidentally-
enumerable sample of proper nouns still qualifies. Set `enumerable: true`
to force emission when the naming convention would otherwise disqualify a
genuine lookup.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from ..config import SchemaSettings
from ..models import ColumnRole, ColumnSpec, DocKind, SchemaDoc, TableSpec
from .dictionary import DataDictionary

logger = logging.getLogger(__name__)

#: Defaults live in `SchemaSettings`; these remain as documentation of the
#: shipped values and for code that builds documents without settings.
VALUE_DOC_MAX_DISTINCT = 60
SAMPLES_IN_COLUMN_DOC = 12

#: Column names suggesting a closed set even without `enumerable: true`.
#: Suffix-matched, so `candidate_status_id` counts. Deliberately narrow:
#: a false negative is fixed by one YAML line, a false positive floods the
#: corpus with noise.
_ENUM_NAME_HINTS = re.compile(
    r"(?:^|_)(?:status|state|stage|type|kind|category|level|priority|"
    r"direction|sentiment|role|tier|band)(?:_id)?$",
    re.I,
)


class DocumentBuilder:
    """Serialises a dictionary (plus an optional profile) into documents."""

    def __init__(self, dictionary: DataDictionary,
                 profile: Optional[dict] = None,
                 settings: Optional[SchemaSettings] = None):
        self.dictionary = dictionary
        self.profile = (profile or {}).get("tables", {}) or {}
        self.settings = settings or SchemaSettings()

    # ------------------------------------------------------------------

    def build_all(self) -> list[SchemaDoc]:
        docs: list[SchemaDoc] = []
        for table in self.dictionary.tables.values():
            # Pure junctions get no document. There is nothing about
            # `candidate_language` a recruiter would search for; it reaches
            # the mini-DDL through graph traversal instead.
            if table.is_junction:
                continue
            docs.append(self.build_table_doc(table))
            for column in table.embeddable_columns():
                docs.append(self.build_column_doc(table, column))
                docs.extend(self.build_value_docs(table, column))

        counts = {kind: sum(1 for d in docs if d.kind is kind) for kind in DocKind}
        logger.info("Built %d documents (%d table, %d column, %d value)",
                    len(docs), counts[DocKind.TABLE], counts[DocKind.COLUMN],
                    counts[DocKind.VALUE])
        return docs

    # ------------------------------------------------------------------
    # Level A
    # ------------------------------------------------------------------

    def build_table_doc(self, table: TableSpec) -> SchemaDoc:
        entity = self.dictionary.entities.get(table.entity)
        lines = [f"Table: {table.name}"]

        if entity:
            lines.append(f"Business entity: {entity.label}")
        if table.grain:
            lines.append(f"Grain: {table.grain}")
        lines.append(f"Description: {_flow(table.description)}")
        if table.use_when:
            lines.append(f"Use this table when: {_flow(table.use_when)}")

        # Only the entity's ROOT table inherits the entity's synonyms.
        #
        # Unioning them onto every table in the entity was the single
        # largest source of retrieval noise. The `candidate` entity carries
        # "candidate, contact, applicant, profile, person, people, resume,
        # cv, talent, lead", and 24 tables declare `entity: candidate` - so
        # `notes`, `tracks`, `states`, `users` and `task_types` all
        # advertised themselves as matching the word "candidates". A table
        # of US states claimed to match "resume".
        #
        # Every question in this domain contains "candidates", so this put
        # two dozen tables in contention on every query. `notes` won most
        # often because its description is the vaguest, and it appeared in
        # all three remaining eval failures as pure noise.
        #
        # Child tables keep their OWN synonyms, which are specific and
        # useful: skill_wise_experience has "years per skill", languages
        # has "speaks" and "fluent in". Those are what should match.
        vocabulary = set(table.synonyms)
        if entity and table.name == entity.root_table:
            vocabulary |= set(entity.synonyms)
        vocabulary = sorted(vocabulary)
        if vocabulary:
            lines.append(f"Also called: {', '.join(vocabulary)}")

        relationship = self._describe_relationships(table)
        if relationship:
            lines.append(f"Relationships: {relationship}")

        primary = table.columns_by_role(ColumnRole.PRIMARY)
        if primary:
            lines.append("Key columns: " + ", ".join(
                f"{c.name} ({c.label.lower()})" for c in primary[:18]))

        profile = self.profile.get(table.name) or {}
        if profile.get("row_count") is not None:
            lines.append(f"Approximate row count: {profile['row_count']:,}")
        elif table.row_estimate:
            lines.append(f"Approximate size: {table.row_estimate}")

        if table.default_filters:
            lines.append(f"Always apply: {'; '.join(table.default_filters)}")
        if table.caveats:
            lines.append("Cautions: " + " ".join(
                f"({i+1}) {_flow(c)}" for i, c in enumerate(table.caveats)))
        if not table.verified:
            lines.append("NOTE: this table is inferred and may not exist in "
                         "the live database.")

        return SchemaDoc(
            id=f"table::{table.name}",
            kind=DocKind.TABLE,
            text="\n".join(lines),
            table=table.name,
            entity=table.entity or None,
            keywords=sorted(set(vocabulary) | {table.name.replace("_", " ")}),
            metadata={
                "grain": table.grain,
                "default_filters": table.default_filters,
                "caveats": table.caveats,
                "verified": table.verified,
                "primary_columns": [c.name for c in primary],
            },
        )

    def _describe_relationships(self, table: TableSpec) -> str:
        parts: list[str] = []
        rel = table.relationship
        if rel and rel.to:
            clause = f"{rel.kind.replace('_', ' ')} {rel.to}"
            if rel.through:
                clause += f" through the {rel.through} junction table"
            if rel.via:
                clause += f" - join on {rel.via}"
            parts.append(clause)
        for column in table.columns.values():
            if column.references:
                parts.append(
                    f"{column.name} references {column.references} "
                    f"(the foreign key is on {table.name})")
        return "; ".join(parts)

    # ------------------------------------------------------------------
    # Level B
    # ------------------------------------------------------------------

    def build_column_doc(self, table: TableSpec, column: ColumnSpec) -> SchemaDoc:
        profile = self._column_profile(table.name, column.name)
        lines = [
            f"Table: {table.name}",
            f"Column: {column.name}",
            f"Means: {column.label}",
        ]

        detected = (profile or {}).get("detected_type")
        if detected and detected != "unknown" and detected not in column.type:
            lines.append(f"Type: {column.type} (stored as {detected} in the "
                         "database)")
        else:
            lines.append(f"Type: {column.type}")

        if column.description:
            lines.append(f"Description: {_flow(column.description)}")
        if column.unit:
            lines.append(f"Unit: {column.unit}")
        if column.synonyms:
            lines.append("Users may call this: "
                         + ", ".join(sorted(set(column.synonyms))))
        if column.value_map:
            lines.append("Encoded values: " + ", ".join(
                f"{k} = {v}" for k, v in column.value_map.items()))

        samples = self._samples(profile)
        if samples:
            shown = samples[:self.settings.samples_in_column_doc]
            lines.append("Sample values: " + ", ".join(f"'{s}'" for s in shown))
            distinct = (profile or {}).get("distinct_count")
            if distinct and distinct > len(shown):
                lines.append(f"Distinct values: about {distinct:,}")
        elif column.enumerable:
            lines.append("Sample values: not yet profiled - run the profiler")

        if profile and profile.get("numeric_min") is not None:
            lines.append(f"Observed range: {profile['numeric_min']:g} to "
                         f"{profile['numeric_max']:g}")

        if column.cast_to:
            lines.append(
                f"IMPORTANT: stored as text. Cast before comparing - "
                f"CAST({table.name}.{column.name} AS {column.cast_to}).")
        if column.caveats:
            lines.append("Cautions: " + " ".join(_flow(c) for c in column.caveats))
        if column.sensitive:
            lines.append("Sensitive: personal attribute - use only when "
                         "explicitly asked.")

        keywords = sorted(
            set(column.synonyms)
            | {column.name.replace("_", " "), column.label.lower()}
            | {s.lower() for s in samples[:30]}
        )
        return SchemaDoc(
            id=f"column::{table.name}.{column.name}",
            kind=DocKind.COLUMN,
            text="\n".join(lines),
            table=table.name,
            column=column.name,
            entity=table.entity or None,
            role=column.role,
            keywords=keywords,
            metadata={
                "type": column.type,
                "detected_type": detected,
                "cast_to": column.cast_to,
                "unit": column.unit,
                "sensitive": column.sensitive,
                "enumerable": column.enumerable,
                "high_cardinality": column.high_cardinality,
                "distinct_count": (profile or {}).get("distinct_count"),
                "value_map": column.value_map,
                "caveats": column.caveats,
            },
        )

    # ------------------------------------------------------------------
    # Level C
    # ------------------------------------------------------------------

    def _looks_enumerable(self, column: ColumnSpec) -> bool:
        """Require a POSITIVE signal that the column holds a bounded set.

        `high_cardinality` is the hard block. Absent that, the column must
        declare itself enumerable, carry a value_map, or be named like a
        status. Everything else is presumed open text, because a small
        sample of proper nouns looks identical to a closed list and the
        cost of guessing wrong is a corpus full of people's names.
        """
        if column.high_cardinality:
            return False
        if column.enumerable or column.value_map:
            return True
        return bool(_ENUM_NAME_HINTS.search(column.name))

    def build_value_docs(self, table: TableSpec,
                         column: ColumnSpec) -> list[SchemaDoc]:
        profile = self._column_profile(table.name, column.name)
        if not profile or not self._looks_enumerable(column):
            return []
        distinct = profile.get("distinct_count") or 0
        if not (0 < distinct <= self.settings.value_doc_max_distinct):
            return []
        if profile.get("detected_type") not in ("text", "boolean"):
            return []

        docs = []
        # Note this reads the RAW samples, not the truncated ones. A value
        # document exists to give the model an exact literal to filter on,
        # so a truncated value would be worse than none - it would produce
        # SQL comparing against a string that matches nothing. Anything too
        # long to be a real literal is skipped instead.
        limit = self.settings.max_sample_value_chars
        raw_samples = [" ".join(str(s).split())
                       for s in (profile.get("samples") or [])]
        usable = [s for s in raw_samples if s and len(s) <= limit]
        for value in usable[:self.settings.value_doc_max_distinct]:
            docs.append(SchemaDoc(
                id=f"value::{table.name}.{column.name}::{value}",
                kind=DocKind.VALUE,
                text=(f"Value: '{value}'\n"
                      f"Is one of the possible values of "
                      f"{table.name}.{column.name} ({column.label}).\n"
                      f"To filter on it: {table.name}.{column.name} = '{value}'"),
                table=table.name,
                column=column.name,
                entity=table.entity or None,
                role=column.role,
                value=value,
                keywords=[value.lower(), column.label.lower()],
                metadata={"exact_literal": value},
            ))
        return docs

    # ------------------------------------------------------------------

    def _column_profile(self, table_name: str,
                        column_name: str) -> Optional[dict]:
        table_profile = self.profile.get(table_name) or {}
        return (table_profile.get("columns") or {}).get(column_name)

    def _samples(self, profile: Optional[dict]) -> list[str]:
        """Sample values, each truncated to a length that is actually a
        SAMPLE.

        For a long-text column a raw sample is the entire cell - a whole
        resume, a full call transcript, an email body. Embedding those
        wastes the sequence window, buries the column description, and puts
        personal data into the vector store for no retrieval benefit.
        """
        if not profile:
            return []
        limit = self.settings.max_sample_value_chars
        out: list[str] = []
        for raw in profile.get("samples") or []:
            text = " ".join(str(raw).split())
            if not text:
                continue
            out.append(text if len(text) <= limit
                       else text[:limit].rstrip() + "...")
        return out


# ---------------------------------------------------------------------------

def _flow(text: str) -> str:
    return " ".join((text or "").split())


def write_documents(docs: Iterable[SchemaDoc], path: str | Path) -> int:
    """Write JSONL. Kept alongside the pgvector store so a corpus can be
    inspected, diffed, and version-controlled without a database."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w") as handle:
        for doc in docs:
            handle.write(json.dumps(doc.model_dump(mode="json")) + "\n")
            count += 1
    return count


def read_documents(path: str | Path) -> list[SchemaDoc]:
    docs = []
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                docs.append(SchemaDoc.model_validate_json(line))
    return docs