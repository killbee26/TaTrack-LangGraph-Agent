"""
models.py
=========
The typed vocabulary of the pipeline. Every value that crosses a module or
node boundary is one of these.

Why Pydantic and not dataclasses
--------------------------------
Two reasons specific to this project.

First, LangGraph. In the original agent, one of the root-cause bugs was
state silently vanishing: a node wrote a field that was not declared as a
channel, LangGraph dropped it, and the next node saw a default. No error, no
log. A Pydantic state model turns that from a silent data loss into a
validation error at the boundary.

Second, the dictionary is authored by hand in YAML. Pydantic validates it on
load with useful messages pointing at the offending field, instead of a
KeyError three modules later.

Naming
------
`*Doc` types are things that get embedded. `*Spec` types are authored
metadata. `*Result` types are what a stage returns. Keeping that consistent
makes the graph state readable at a glance.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class ColumnRole(str, Enum):
    """What a column is FOR, which drives whether it is embedded and how it
    is prioritised when the mini-DDL has to be pruned."""

    KEY = "key"          # identity and foreign keys - always kept
    PRIMARY = "primary"  # the columns a user asks about
    SUPPORT = "support"  # useful but secondary
    SYSTEM = "system"    # plumbing and credentials - never embedded


class DocKind(str, Enum):
    TABLE = "table"    # Level A - "which tables does this question touch?"
    COLUMN = "column"  # Level B - "which columns, precisely?"
    VALUE = "value"    # Level C - "which literal is meant?"
    #: An authored Question -> Thought -> SQL pair. Stored as a document so
    #: examples reuse the same hybrid search, filters, and pgvector schema
    #: as everything else rather than needing a parallel implementation.
    EXAMPLE = "example"


class Complexity(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class FailureKind(str, Enum):
    """Why an attempt failed, and therefore what to do next.

    The distinction that matters is FATAL vs repairable. A model that
    returned a DELETE will not talk itself into a SELECT, so spending a
    repair round trip on it is waste. An unknown column, by contrast, is
    exactly the kind of thing a model fixes when told which column exists.
    """

    NONE = "none"
    NO_SQL = "no_sql"                    # response contained no SELECT
    TRUNCATED = "truncated"              # cut off - see llm.py for why it matters
    VALIDATION = "validation"            # references something that does not exist
    FATAL_VALIDATION = "fatal_validation"  # not a SELECT, or multiple statements
    EXECUTION = "execution"              # MySQL rejected it, repairably
    TERMINAL_EXECUTION = "terminal_execution"  # access denied, timeout, lost connection
    LLM_ERROR = "llm_error"              # could not reach the model at all

    @property
    def repairable(self) -> bool:
        return self in {
            FailureKind.NO_SQL,
            FailureKind.VALIDATION,
            FailureKind.EXECUTION,
        }


# ---------------------------------------------------------------------------
# Dictionary
# ---------------------------------------------------------------------------

class ColumnSpec(BaseModel):
    """One authored column definition."""

    model_config = ConfigDict(extra="forbid")

    table: str = ""
    name: str
    role: ColumnRole = ColumnRole.SUPPORT
    label: str = ""
    type: str = "text"
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    unit: Optional[str] = None

    #: Set when the column is stored as text but holds numbers. MySQL will
    #: happily compare '10' < '5' as strings, and CAST(x AS FLOAT) is
    #: silently dropped - it must be DECIMAL. This field is what puts the
    #: CAST hint into the mini-DDL.
    cast_to: Optional[str] = None

    value_map: dict[str, str] = Field(default_factory=dict)
    caveats: list[str] = Field(default_factory=list)
    references: Optional[str] = None

    #: Positive signal that the column holds a bounded set, so its values
    #: are worth embedding individually.
    enumerable: bool = False
    #: Hard block on value documents. Set for free text - names, companies,
    #: titles. Without it, a small sample of proper nouns gets emitted as
    #: retrievable literals and competes with real signal.
    high_cardinality: bool = False
    sensitive: bool = False

    @property
    def qualified(self) -> str:
        return f"{self.table}.{self.name}"

    @property
    def embeddable(self) -> bool:
        return self.role in {ColumnRole.PRIMARY, ColumnRole.SUPPORT}

    @field_validator("synonyms", mode="after")
    @classmethod
    def _lower(cls, value: list[str]) -> list[str]:
        return [s.lower().strip() for s in value if s and s.strip()]

    @model_validator(mode="after")
    def _default_label(self) -> "ColumnSpec":
        if not self.label:
            object.__setattr__(self, "label", self.name.replace("_", " "))
        return self


class RelationshipSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    to: str
    kind: Literal["has_many", "belongs_to", "has_one", "many_to_many"] = "has_many"
    #: The literal join predicate. Authored rather than inferred because
    #: DIRECTION matters: the FK for clients lives on projects, and guessing
    #: produced `clients.id = projects.id` - a join that runs, returns rows,
    #: and is wrong.
    via: str = ""
    through: Optional[str] = None


class JunctionSide(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str
    key: str


class JunctionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    left: JunctionSide
    right: JunctionSide


class TableSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    entity: str = ""
    grain: str = ""
    description: str = ""
    use_when: str = ""
    synonyms: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    default_filters: list[str] = Field(default_factory=list)
    #: Authored order-of-magnitude hint, written qualitatively in the real
    #: dictionary ("large", "small", "tens of thousands") rather than as a
    #: number. Typed as a string for that reason - an int field rejected the
    #: existing YAML. The profiler supplies exact counts separately; this is
    #: only to tell the model whether it is joining against tens or millions.
    row_estimate: Optional[str] = None
    relationship: Optional[RelationshipSpec] = None
    junction: Optional[JunctionSpec] = None
    verified: bool = True
    columns: dict[str, ColumnSpec] = Field(default_factory=dict)

    @property
    def is_junction(self) -> bool:
        return self.junction is not None

    def embeddable_columns(self) -> list[ColumnSpec]:
        return [c for c in self.columns.values() if c.embeddable]

    def columns_by_role(self, role: ColumnRole) -> list[ColumnSpec]:
        return [c for c in self.columns.values() if c.role == role]

    @field_validator("synonyms", mode="after")
    @classmethod
    def _lower(cls, value: list[str]) -> list[str]:
        return [s.lower().strip() for s in value if s and s.strip()]


class EntitySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    label: str = ""
    description: str = ""
    root_table: str = ""
    synonyms: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

class SchemaDoc(BaseModel):
    """One embeddable unit of schema knowledge."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: DocKind
    text: str
    table: str
    column: Optional[str] = None
    entity: Optional[str] = None
    role: Optional[ColumnRole] = None
    value: Optional[str] = None
    #: Synonyms and sample values. Fed to the lexical index and appended to
    #: the embedding text, because recruiters use colloquial terms that do
    #: not appear in an authored description.
    keywords: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def embedding_text(self) -> str:
        keywords = " ".join(self.keywords)
        return f"{self.text}\n{keywords}" if keywords else self.text


class Example(BaseModel):
    """One authored Question -> Thought -> SQL pair."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    #: Authored pattern, kept for documentation and as a cross-check. NOT
    #: what gets embedded: the store embeds the COMPUTED normalisation of
    #: `question`, because the query side is normalised the same way and the
    #: two must speak one vocabulary. An author writing `{skill_a}` while the
    #: normaliser produces `{skill}` silently degrades every match.
    normalized: str = ""
    thought: str
    sql: str
    tables: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    complexity: Complexity = Complexity.MEDIUM

    def render(self) -> str:
        return (
            f"Question: {self.question}\n"
            f"Thought: {self.thought.rstrip()}\n"
            f"SQL:\n{self.sql.rstrip()}"
        )

    @model_validator(mode="after")
    def _default_normalized(self) -> "Example":
        if not self.normalized:
            object.__setattr__(self, "normalized", self.question)
        return self


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

class Hit(BaseModel):
    """A scored retrieval result."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    score: float
    dense_rank: Optional[int] = None
    lexical_rank: Optional[int] = None
    dense_score: Optional[float] = None
    lexical_score: Optional[float] = None
    doc: Optional[SchemaDoc] = None


class ValueHint(BaseModel):
    """A literal the question probably refers to, with where to filter it."""

    model_config = ConfigDict(extra="forbid")

    table: str
    column: str
    value: str
    label: str = ""
    score: float = 0.0


class LinkedSchema(BaseModel):
    """The pruned schema handed to generation."""

    model_config = ConfigDict(extra="forbid")

    question: str
    tables: list[str] = Field(default_factory=list)
    columns: dict[str, list[str]] = Field(default_factory=dict)
    values: list[ValueHint] = Field(default_factory=list)
    ddl: str = ""
    join_hints: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    default_filters: list[str] = Field(default_factory=list)
    table_scores: dict[str, float] = Field(default_factory=dict)
    debug: dict[str, Any] = Field(default_factory=dict)

    def to_prompt_context(self) -> str:
        sections = [self.ddl]
        if self.join_hints:
            sections.append("Join hints:\n"
                            + "\n".join(f"  {h}" for h in self.join_hints))
        if self.values:
            lines = ["Known literal values that likely appear in this question:"]
            for value in self.values[:10]:
                lines.append(f"  {value.table}.{value.column} = "
                             f"'{value.value}'  ({value.label})")
            sections.append("\n".join(lines))
        if self.default_filters:
            sections.append("Always apply:\n"
                            + "\n".join(f"  {p}" for p in self.default_filters))
        if self.caveats:
            sections.append("Cautions:\n"
                            + "\n".join(f"  - {c}" for c in self.caveats))
        return "\n\n".join(s for s in sections if s.strip())

    def estimated_tokens(self) -> int:
        """Rough size of the schema block. Worth watching: an 8-table DDL
        (~2600 tokens) caused a 4B model to stop producing SQL entirely."""
        return len(self.to_prompt_context()) // 4


class NormalizedQuery(BaseModel):
    """A question with user literals replaced by placeholders."""

    model_config = ConfigDict(extra="forbid")

    original: str
    text: str
    literals: dict[str, list[str]] = Field(default_factory=dict)


class ExampleHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    example: Example
    score: float
    dense_score: float = 0.0
    lexical_score: float = 0.0


class FewShotBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_block: str = ""
    hits: list[ExampleHit] = Field(default_factory=list)
    used_baseline: bool = False
    threshold: float = 0.0

    @property
    def example_ids(self) -> list[str]:
        return [hit.example.id for hit in self.hits]


# ---------------------------------------------------------------------------
# Generation, validation, execution
# ---------------------------------------------------------------------------

class ValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    fatal: bool = False
    tables_used: list[str] = Field(default_factory=list)
    normalized_sql: str = ""

    def error_text(self) -> str:
        return "\n".join(self.errors)


class ExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool
    rows: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    error: str = ""
    error_code: Optional[int] = None
    terminal: bool = False
    elapsed_ms: int = 0
    executed_sql: str = ""

    @property
    def empty(self) -> bool:
        """Zero rows from a SUCCESSFUL execution.

        Deliberately distinct from `not ok`. An empty result is a correct
        answer to a question nothing matches, and the pipeline must never
        retry on it - a model told to try again will loosen filters until
        something returns, turning "no candidates with 30 years of Rust"
        into a confident, well-formatted, wrong list.
        """
        return self.ok and self.row_count == 0


class Attempt(BaseModel):
    """One pass through generate -> validate -> execute."""

    model_config = ConfigDict(extra="forbid")

    number: int
    sql: str = ""
    raw_completion: str = ""
    validation: Optional[ValidationResult] = None
    execution: Optional[ExecutionResult] = None
    failure_kind: FailureKind = FailureKind.NONE
    failure: str = ""
    llm_ms: int = 0