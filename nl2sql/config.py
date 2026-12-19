"""
config.py
=========
Typed configuration for the whole pipeline, loaded from environment or a
`.env` file.

Everything that was previously a module-level constant tuned by hand now
lives here, so a deployment can change retrieval behaviour without editing
code, and so the values that came out of the eval grid are recorded in one
place rather than scattered across modules.

The retrieval defaults below are EMPIRICAL. They were measured with
`scripts/eval_linking.py --grid` against 15 labelled cases, not chosen on
principle. Re-run the grid after changing the embedding model or the
dictionary - a different embedder produces a different score distribution
and these numbers will not transfer.
"""

from __future__ import annotations

import logging
import os
from typing import Literal, Optional

from pydantic import Field, PostgresDsn, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_logger = logging.getLogger(__name__)

#: The dotenv file every settings group reads.
#:
#: Declared on EACH nested group rather than only on the root. A nested
#: BaseSettings built via `default_factory` constructs itself with its own
#: `model_config`, so it does not inherit the parent's `env_file` - it reads
#: the process environment and nothing else. That worked by accident for
#: most fields and then failed for one group, giving
#: `observability.enabled = False` while the value sat plainly in `.env`.
#:
#: Overridable so the test suite can point every group at a path that does
#: not exist, which is how the suite stays independent of a developer's
#: local configuration.
_ENV_FILE = os.environ.get("NL2SQL_ENV_FILE", ".env")


class DatabaseSettings(BaseSettings):
    """The MySQL database questions are answered against.

    Read-only in spirit: the validator rejects non-SELECT statements and the
    executor re-checks. On a production target, back that with a MySQL user
    holding only SELECT grants - a code-level guard holds exactly as long as
    this code is the only path to the data.
    """

    model_config = SettingsConfigDict(
        env_prefix="NL2SQL_DB_", extra="ignore",
        env_file=_ENV_FILE, env_file_encoding="utf-8")

    url: str = Field(
        default="",
        description="SQLAlchemy URL, e.g. mysql+pymysql://user:pw@host:3306/db?sql_mode=",
    )
    row_limit: int = Field(default=500, ge=1, le=10_000)
    timeout_ms: int = Field(default=5_000, ge=100)
    pool_pre_ping: bool = True

    @field_validator("url")
    @classmethod
    def _warn_on_empty_sql_mode(cls, value: str) -> str:
        # Several tables in this schema hold empty-string timestamps from a
        # legacy import, which are illegal under NO_ZERO_DATE. Appending
        # `?sql_mode=` clears strict modes for the session and lets profiling
        # and querying proceed.
        return value


class SchemaSettings(BaseSettings):
    """Document-building behaviour.

    `value_doc_max_distinct` is the ceiling above which a column is treated
    as open text rather than a closed list. Raising it widens value-document
    coverage of lookup tables - `languages` and `states` hold more entries
    than fit under 60, so a query naming an unsampled one matches only the
    column document. Raising it also risks readmitting free text, which is
    how an early build produced 560 documents full of people's names.
    """

    model_config = SettingsConfigDict(
        env_prefix="NL2SQL_SCHEMA_", extra="ignore",
        env_file=_ENV_FILE, env_file_encoding="utf-8")

    value_doc_max_distinct: int = Field(default=60, ge=1, le=1000)
    samples_in_column_doc: int = Field(default=12, ge=1, le=100)

    #: Longest single sample VALUE shown in a document, in characters.
    #:
    #: Without a cap this was unbounded, and for long-text columns a
    #: "sample" is the whole cell: seven documents exceeded 1024 tokens and
    #: the largest reached ~23,000 - a full resume from
    #: `candidates.resume_extract` embedded as an example value.
    #:
    #: That is bad three ways. It is useless for retrieval, since no
    #: question resembles an entire resume. It drowns the column's actual
    #: description in the same vector. And it copies candidate resumes and
    #: note bodies into the vector store as embedded text, which is a
    #: privacy surface nobody asked for.
    #:
    #: 120 characters is enough to show the SHAPE of a value, which is all
    #: a sample is for.
    max_sample_value_chars: int = Field(default=120, ge=16, le=2000)


class VectorStoreSettings(BaseSettings):
    """Postgres + pgvector, holding embeddings only.

    Deliberately separate from the MySQL business database: Postgres stores
    vectors, MySQL answers questions. Two servers, but no schema coupling
    and no risk of an index rebuild touching production data.
    """

    model_config = SettingsConfigDict(
        env_prefix="NL2SQL_PG_", extra="ignore",
        env_file=_ENV_FILE, env_file_encoding="utf-8")

    #: Matches the credentials in docker-compose.yml. These two drifted
    #: apart once already - the default here said `postgres:postgres` while
    #: compose created a `nl2sql` role, so a clean setup failed with
    #: "password authentication failed" that looked like a Postgres problem
    #: rather than a mismatch between two files in this repo.
    dsn: str = Field(
        default="postgresql://nl2sql:nl2sql_local_only@localhost:5432/nl2sql",
        description="Postgres DSN for the vector store. Must match "
                    "POSTGRES_USER/PASSWORD in docker-compose.yml.",
    )
    schema_name: str = Field(default="nl2sql")
    schema_collection: str = Field(default="schema_documents")
    example_collection: str = Field(default="examples")

    #: HNSW build parameters. Defaults suit a corpus of a few thousand rows;
    #: raising them costs build time for marginal recall at this scale.
    hnsw_m: int = Field(default=16, ge=4)
    hnsw_ef_construction: int = Field(default=64, ge=8)
    #: Query-time breadth. Higher = better recall, slower. Must exceed the
    #: number of rows you want back.
    hnsw_ef_search: int = Field(default=100, ge=10)


class EmbeddingSettings(BaseSettings):
    """Which embedder, and how it is prompted.

    Qwen3-Embedding is trained for ASYMMETRIC retrieval: documents are
    embedded plainly, queries are prefixed with a task description. That
    matters here because the two sides live in different registers - a short
    colloquial question against long structured schema prose - which is
    exactly where a symmetric model like BGE-m3 loses ground.

    If you switch back to a symmetric model, set `query_instruction` to an
    empty string; prefixing a model that was not trained for it hurts.
    """

    model_config = SettingsConfigDict(
        env_prefix="NL2SQL_EMBED_", extra="ignore",
        env_file=_ENV_FILE, env_file_encoding="utf-8")

    backend: Literal["qwen3", "bge-m3", "hashing"] = "qwen3"
    model_name: str = Field(default="Qwen/Qwen3-Embedding-0.6B")
    device: Optional[str] = Field(
        default=None, description="cuda / mps / cpu; auto-detected when unset"
    )
    batch_size: int = Field(default=16, ge=1)

    #: Token window the model allocates per sequence. THIS MATTERS MORE
    #: THAN IT LOOKS.
    #:
    #: Qwen3-Embedding-0.6B defaults to 32768, and sentence-transformers
    #: sizes its attention allocation from that rather than from the actual
    #: input. A batch of 16 therefore reserves space for 16 x 32k tokens -
    #: a single 2.3 GiB allocation, which OOM'd an 8 GB GPU and then killed
    #: the process outright on CPU.
    #:
    #: The longest document this pipeline produces is ~590 tokens (a table
    #: document with description, use_when, caveats, and sample values), so
    #: 1024 leaves comfortable headroom while cutting the allocation ~32x.
    #:
    #: Raise it if `build_index.py` warns about truncation - a silently
    #: truncated document loses the end of its text, which is where sample
    #: values and caveats live.
    max_seq_length: int = Field(default=1024, ge=64, le=32768)
    #: Set explicitly so the pgvector column dimension can be created before
    #: the model loads. Qwen3-Embedding-0.6B and BGE-m3 are both 1024, which
    #: is why switching between them needs no migration.
    dimension: int = Field(default=1024, ge=8)

    query_instruction: str = Field(
        default=(
            "Given a question about a recruitment database, retrieve the "
            "table and column descriptions needed to answer it."
        ),
        description="Prefixed to QUERIES only, never to documents.",
    )
    example_query_instruction: str = Field(
        default=(
            "Given a question about a recruitment database, retrieve similar "
            "example questions and their SQL."
        ),
    )


class RetrievalSettings(BaseSettings):
    """Schema-linking behaviour.

    Every default here came from `scripts/eval_linking.py --grid` against 15
    labelled cases. They are measurements, not principles, and they will not
    transfer to a different embedder.

    The history behind `max_tables` is worth preserving: an earlier value of
    8 scored better on recall alone but produced ~2600 tokens of schema, and
    a 4B model then failed to emit any SQL at all on a single-table question.
    Recall bought at the cost of the answer is not a gain. The eval scorer
    now penalises prompt size for that reason.
    """

    model_config = SettingsConfigDict(
        env_prefix="NL2SQL_RETRIEVAL_", extra="ignore",
        env_file=_ENV_FILE, env_file_encoding="utf-8")

    table_top_k: int = Field(default=6, ge=1)
    column_top_k: int = Field(default=25, ge=1)
    value_top_k: int = Field(default=10, ge=0)

    max_tables: int = Field(default=5, ge=1, le=20)
    max_columns_per_table: int = Field(default=12, ge=2)
    #: Lookup tables (statuses, types - a name and a code) are budgeted
    #: SEPARATELY from `max_tables` and only included when a chosen table
    #: references them. Sharing one budget let a two-column
    #: `client_statuses` take the last slot from `clients` on "for each
    #: client, how many searches", leaving the model nothing to join to.
    max_lookup_tables: int = Field(default=2, ge=0, le=10)
    #: Fraction of a lookup's score credited to each table referencing it.
    #: "Stage" matches `candidate_statuses` strongly, but the stage lives on
    #: `candidate_project`; without the credit the sales `pipeline` table
    #: outranked it on "pipeline entries in each stage".
    lookup_credit_weight: float = Field(default=0.5, ge=0.0, le=2.0)

    column_hit_decay: float = Field(default=0.25, ge=0.0, le=1.0)
    score_range_band: float = Field(default=0.55, ge=0.0, le=1.0)
    associative_closure_min_ratio: float = Field(default=0.5, ge=0.0, le=2.0)

    #: How much a column or value hit promotes its parent table. Table
    #: documents are written to answer "is this table relevant", so a
    #: column hit is weaker evidence of the same thing and is discounted.
    #: Exposed here rather than left as module constants so the eval grid
    #: can search them - they interact with `column_hit_decay` and there is
    #: no reason to believe 0.6/0.5 is optimal for a new embedder.
    column_hit_weight: float = Field(default=0.6, ge=0.0, le=2.0)
    value_hit_weight: float = Field(default=0.5, ge=0.0, le=2.0)

    rrf_k: int = Field(default=60, ge=1)
    #: Weight of the lexical side in fusion. Skill and company names are
    #: proper nouns, and dense embeddings blur Java/JavaScript exactly where
    #: precision matters, so BM25 is not optional in this domain.
    bm25_weight: float = Field(default=1.0, ge=0.0)


class FewShotSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NL2SQL_FEWSHOT_", extra="ignore",
        env_file=_ENV_FILE, env_file_encoding="utf-8")

    top_k: int = Field(default=3, ge=0, le=10)
    #: Calibrate with scripts/calibrate.py after changing embedder. The
    #: plan's 0.82 was a hosted-embedding number and never applied here.
    threshold: float = Field(default=0.35, ge=0.0)
    baseline_ids: list[str] = Field(
        default_factory=lambda: ["skill_years_single", "hired_count_all_searches"]
    )
    #: If fewer than this many examples clear the threshold, bring in
    #: baselines. Below two the model tends to over-fit the single example
    #: it was given; a bad lone example is worse than a generic pair.
    fallback_min_examples: int = Field(default=2, ge=0, le=10)

    library_glob: str = "context/examples/*.yaml"


class LLMSettings(BaseSettings):
    """LM Studio, or anything else speaking the OpenAI chat API.

    `max_tokens` is OUR cap. It is not the context window, and confusing the
    two costs an afternoon: a response can stop early because the server's
    n_ctx filled up, in which case raising max_tokens changes nothing. The
    client distinguishes them in its error message.
    """

    model_config = SettingsConfigDict(
        env_prefix="NL2SQL_LLM_", extra="ignore",
        env_file=_ENV_FILE, env_file_encoding="utf-8")

    base_url: str = "http://localhost:1234/v1"
    model: Optional[str] = Field(
        default=None, description="omit to auto-discover via GET /v1/models"
    )
    api_key: Optional[SecretStr] = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=3072, ge=64)
    timeout_s: float = Field(default=180.0, ge=1.0)
    max_repairs: int = Field(default=2, ge=0, le=5)


class ApiSettings(BaseSettings):
    """Service behaviour, including what gets persisted.

    `max_checkpointed_rows` bounds what goes into the checkpoint table. The
    full result set still reaches the caller; this caps only the saved copy.
    Without it, a question returning 500 wide candidate rows writes 500 rows
    into conversation history on every turn.
    """

    model_config = SettingsConfigDict(
        env_prefix="NL2SQL_API_", extra="ignore",
        env_file=_ENV_FILE, env_file_encoding="utf-8")

    enable_checkpoints: bool = True
    max_checkpointed_rows: int = Field(default=50, ge=0, le=1000)
    #: Prior turns fed into the prompt so follow-ups resolve. Two is enough
    #: for "that" and "those" without spending hundreds of tokens on history
    #: the question does not refer to.
    history_turns_in_prompt: int = Field(default=2, ge=0, le=10)

    #: Origins allowed to call this API from a browser. Empty means CORS is
    #: not configured at all - fine for same-origin deployments, wrong for
    #: a separate Next.js frontend, which needs its dev/prod origin listed
    #: explicitly here or every request is rejected before it reaches this
    #: process.
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000"])


class ObservabilitySettings(BaseSettings):
    """Logfire tracing and structured logging.

    PRIVACY. Logfire exports to a hosted service and this pipeline handles
    candidate PII. Each category of potentially-personal data is opt-in,
    and the riskiest one is not configurable at all: result rows are never
    exported under any setting. Only counts, column names, and timings
    leave the process.
    """

    model_config = SettingsConfigDict(
        env_prefix="NL2SQL_OBS_", extra="ignore",
        env_file=_ENV_FILE, env_file_encoding="utf-8")

    enabled: bool = False
    token: Optional[SecretStr] = None
    service_name: str = "nl2sql"
    service_version: str = "2.0.0"
    environment: str = "local"

    #: Accepts a bool or "if-token-present" - the last of which gives
    #: console-only spans when no token is set, so a developer without an
    #: account still sees the traces. Typed as the union because logfire
    #: accepts both and a str-only field rejected `false` from the
    #: environment.
    send_to_logfire: bool | Literal["if-token-present"] = "if-token-present"
    quiet_console: bool = False
    #: Logfire's own credential redaction. A backstop beneath the per-
    #: category controls, not the primary defence.
    scrubbing: bool = True

    # --- what may leave the machine ------------------------------------
    #: Questions contain people's names - "find Priya Sharma's resume".
    #: Length is always reported, which correlates a slow trace with a long
    #: question without exporting the question.
    send_question_text: bool = False
    #: Prompts embed the mini-DDL, including sampled column values.
    #: Estimated token count is always reported, since prompt size is what
    #: broke generation on a small model.
    send_prompts: bool = False
    #: Generated SQL is the most useful thing to see when debugging, and
    #: its literals come from the user rather than from the database.
    #: Turn off for a stricter posture.
    send_sql: bool = True
    #: Result rows have NO setting. They are never exported.

    # --- auto-instrumentation ------------------------------------------
    instrument_sqlalchemy: bool = True   # MySQL query timing
    instrument_psycopg: bool = True      # pgvector search timing
    instrument_httpx: bool = False       # the client uses urllib
    instrument_pydantic: bool = False    # noisy; validation failures
    instrument_fastapi: bool = True

    #: LangGraph's OWN tracing, via LangSmith's OpenTelemetry bridge.
    #:
    #: OFF by default, for a reason worth reading before switching it on.
    #:
    #: LangSmith's instrumentation serialises each node's inputs and
    #: outputs. For this graph that is the whole `PipelineState`, including
    #: `rows` - so enabling it exports candidate resumes, email bodies, and
    #: phone numbers to Logfire. That routes around every control in this
    #: class: `send_question_text`, `send_prompts` and the hard rule that
    #: result rows are never exported apply to OUR spans, and LangSmith
    #: does not consult them.
    #:
    #: It also does not nest. LangSmith uses its own tracer, so its spans
    #: arrive as separate roots rather than under `nl2sql.ask`, giving two
    #: parallel trees per question and duplicating every `node.*` span we
    #: already emit.
    #:
    #: What it adds over our spans is state detail we deliberately do not
    #: export. So it is useful in one situation: debugging LangGraph itself
    #: - a reducer not firing, an edge not taken - on a local Logfire with
    #: no token and no real candidate data. Not for a shared project, and
    #: not against production data.
    instrument_langgraph: bool = False

    #: CPU, memory, and thread counts as metrics. Cheap, and the fastest
    #: way to spot the embedding model competing with the LLM for RAM -
    #: which killed the build process silently once already.
    instrument_system_metrics: bool = True

    #: Route stdlib `logging` through Logfire so warnings and errors appear
    #: in the UI alongside the traces.
    #:
    #: This is the half of "logs and traces in a UI" that spans alone do not
    #: give: every `logger.warning` in this codebase - a missing profile, a
    #: fallback to the hashing embedder, a truncated document - currently
    #: only reaches the console.
    capture_logging: bool = True
    #: Minimum level forwarded. INFO is reasonable; DEBUG is very chatty
    #: because sentence-transformers and httpx both log per request.
    logging_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class Settings(BaseSettings):
    """Root settings object. Construct once and pass it down."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    dictionary_glob: str = "context/data_dictionary.*.yaml"
    reference_schema: str = "reference/physical_schema.json"
    profile_path: str = "artifacts/schema_profile.json"

    schema_docs: SchemaSettings = Field(default_factory=SchemaSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    vector: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    fewshot: FewShotSettings = Field(default_factory=FewShotSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    api: ApiSettings = Field(default_factory=ApiSettings)
    observability: ObservabilitySettings = Field(
        default_factory=ObservabilitySettings)

    @model_validator(mode="after")
    def _clear_instructions_for_symmetric_models(self) -> "Settings":
        """Blank instruction prefixes when the backend cannot use them.

        Qwen3-Embedding is trained for asymmetric retrieval: documents
        plain, queries carrying a task description. BGE-m3 is symmetric and
        was never trained on prefixes, so applying one degrades it.

        An earlier version RAISED on the mismatch. That was wrong twice
        over. The hazard is already handled - BGEM3Embedder ignores any
        instruction it is handed and says so - and refusing to start meant
        switching backends required editing `.env`, which made an A/B
        between the two embedders needlessly awkward. It also interacted
        badly with PowerShell, where `$env:VAR=""` REMOVES a variable
        rather than setting it empty, so the documented way to clear the
        instruction silently did not.

        Clearing with a warning keeps the safety property and lets
        `NL2SQL_EMBED_BACKEND=bge-m3` be the only change needed.
        """
        if self.embedding.backend != "qwen3":
            for field in ("query_instruction", "example_query_instruction"):
                if getattr(self.embedding, field):
                    _logger.warning(
                        "Clearing %s: backend is %r, which is symmetric and "
                        "was not trained on instruction prefixes.",
                        field, self.embedding.backend)
                    setattr(self.embedding, field, "")
        return self


def load_settings(**overrides) -> Settings:
    """Single entry point, so tests can inject overrides cleanly."""
    return Settings(**overrides)