"""
library.py
==========
Loads and validates the authored `Question -> Thought -> SQL` seed library.

Same contract as the dictionary loader: YAML under `context/examples/`,
merged, validated against the schema, exposed as typed objects. A stale
example is worse than no example - it embeds fine, retrieves fine, and hands
the model SQL referencing a table that no longer exists - so schema drift is
a load-time error rather than a runtime surprise.

The authored `normalized:` field
--------------------------------
Kept, but NOT what gets embedded. The store embeds the computed
normalisation of `question`, because the query side is normalised the same
way and the two must speak one vocabulary. An author writing
`{skill_a} and {skill_b}` while the normaliser produces `{skill} and
{skill}` silently degrades every match for that seed.

So `normalized:` serves as documentation and as a drift check: if it
disagrees with the computed form, the normaliser is doing something the
author did not expect, which is worth surfacing even though it no longer
affects retrieval. That is a warning, not an error.
"""

from __future__ import annotations

import glob
import logging
import re
from pathlib import Path
from typing import Iterable, Optional, Sequence

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..models import Complexity, DocKind, Example, SchemaDoc
from ..schema.dictionary import DataDictionary
from .normalizer import Normalizer

logger = logging.getLogger(__name__)

#: Permissive table extraction for validation. Not a parser - false
#: positives inside strings are acceptable because this is an authoring aid,
#: not a security boundary. The AST validator in `generate/` does the real
#: checking on model output.
_TABLE_RE = re.compile(r"\b(?:FROM|JOIN)\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?", re.I)


class ExampleReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def render(self) -> str:
        lines = [f"  ERROR   {e}" for e in self.errors]
        lines += [f"  WARN    {w}" for w in self.warnings]
        lines.append(f"  -- {len(self.errors)} errors, "
                     f"{len(self.warnings)} warnings")
        return "\n".join(lines)


class ExampleLibrary:
    """The merged, validated collection of authored examples."""

    def __init__(self, examples: Sequence[Example]):
        self.examples = list(examples)
        self._by_id = {e.id: e for e in self.examples}

    # ------------------------------------------------------------------

    @classmethod
    def load(cls, pattern: str = "context/examples/*.yaml") -> "ExampleLibrary":
        examples: list[Example] = []
        seen: set[str] = set()

        for path in sorted(glob.glob(pattern)):
            raw = yaml.safe_load(Path(path).read_text()) or []
            if not isinstance(raw, list):
                raise ValueError(
                    f"{path}: top level must be a list of examples, got "
                    f"{type(raw).__name__}")
            for entry in raw:
                try:
                    example = Example.model_validate(entry)
                except ValidationError as exc:
                    raise ValueError(
                        f"{path}: example {entry.get('id', '?')!r} is "
                        f"invalid.\n{exc}") from exc
                if example.id in seen:
                    raise ValueError(
                        f"{path}: duplicate example id {example.id!r}. Ids "
                        "must be unique so retrieval, logs, and edits all "
                        "refer to the same object.")
                seen.add(example.id)
                examples.append(example)

        logger.info("Loaded %d examples", len(examples))
        return cls(examples)

    # ------------------------------------------------------------------

    def validate_against(self, dictionary: DataDictionary,
                         normalizer: Optional[Normalizer] = None
                         ) -> ExampleReport:
        report = ExampleReport()

        for example in self.examples:
            for table_name in example.tables:
                if table_name not in dictionary.tables:
                    report.errors.append(
                        f"{example.id}: declares table {table_name!r}, which "
                        "is not in the dictionary")

            referenced = _tables_in_sql(example.sql)
            declared = set(example.tables)

            undeclared = referenced - declared
            if undeclared:
                # Not cosmetic: the retriever filters examples by table
                # overlap with the linked schema, so an omission here makes
                # the example invisible for questions it would answer well.
                report.warnings.append(
                    f"{example.id}: SQL references {sorted(undeclared)} but "
                    "they are missing from `tables:` - table-overlap "
                    "filtering will not see them")

            unused = declared - referenced
            if unused:
                report.warnings.append(
                    f"{example.id}: `tables:` declares {sorted(unused)} but "
                    "the SQL does not reference them")

            for table_name in referenced & set(dictionary.tables):
                pass  # table exists; column-level checking is the AST
                      # validator's job, on generated SQL rather than seeds

            if normalizer is not None:
                computed = normalizer.normalize(example.question).text
                if computed != example.normalized:
                    report.warnings.append(
                        f"{example.id}: authored normalisation differs from "
                        f"computed (retrieval uses the computed form)\n"
                        f"                authored: {example.normalized!r}\n"
                        f"                computed: {computed!r}")
        return report

    # ------------------------------------------------------------------

    def get(self, example_id: str) -> Optional[Example]:
        return self._by_id.get(example_id)

    def by_tables(self, tables: Iterable[str]) -> list[Example]:
        wanted = set(tables)
        return [e for e in self.examples if set(e.tables) & wanted]

    def to_documents(self, normalizer: Normalizer) -> list[SchemaDoc]:
        """Pack examples as documents so they reuse the same store.

        The embedded text is the COMPUTED normalisation - see the module
        docstring. `table` carries the first declared table so the store's
        single-valued filter has something sensible, and the full list rides
        in metadata for the overlap filter that actually matters.
        """
        docs: list[SchemaDoc] = []
        for example in self.examples:
            computed = normalizer.normalize(example.question).text or example.question
            docs.append(SchemaDoc(
                id=f"example::{example.id}",
                kind=DocKind.EXAMPLE,
                text=computed,
                table=example.tables[0] if example.tables else "",
                keywords=list(example.tags) + list(example.tables),
                metadata={"example": example.model_dump(mode="json")},
            ))
        return docs

    def stats(self) -> dict:
        by_complexity: dict[str, int] = {}
        by_table: dict[str, int] = {}
        for example in self.examples:
            key = (example.complexity.value
                   if isinstance(example.complexity, Complexity)
                   else str(example.complexity))
            by_complexity[key] = by_complexity.get(key, 0) + 1
            for table in example.tables:
                by_table[table] = by_table.get(table, 0) + 1
        return {
            "examples": len(self.examples),
            "by_complexity": by_complexity,
            "tables_covered": len(by_table),
            "table_coverage": dict(sorted(by_table.items(),
                                          key=lambda kv: -kv[1])),
        }


def _tables_in_sql(sql: str) -> set[str]:
    stripped = re.sub(r"--[^\n]*", "", sql)
    stripped = re.sub(r"/\*.*?\*/", "", stripped, flags=re.DOTALL)
    return {m.group(1) for m in _TABLE_RE.finditer(stripped)}