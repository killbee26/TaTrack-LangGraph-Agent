# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An NL→SQL service for a recruitment database (TaTrack). A LangGraph pipeline turns a natural-language question into validated MySQL `SELECT`s, runs them, and streams a summary to a Vercel AI SDK `useChat` frontend. Two databases are involved and must not be confused:

- **MySQL** (`NL2SQL_DB_URL`) — the business data questions are answered against. Read-only in intent.
- **Postgres + pgvector** (`NL2SQL_PG_DSN`, from `docker-compose.yaml`) — embeddings and LangGraph checkpoints only, never business data.

The LLM is any OpenAI-compatible chat server (default LM Studio at `localhost:1234`; model auto-discovered if `NL2SQL_LLM_MODEL` is unset). All config is `nl2sql/config.py` (pydantic-settings, `NL2SQL_<GROUP>_<FIELD>` env vars, `.env`); `.env.example` documents every setting and why its default was chosen.

## Commands

```bash
docker compose up -d                      # pgvector Postgres
pip install -r requirements.txt

pytest                                    # full suite, hermetic (no DB, no model download)
pytest tests/test_graph.py::test_name     # single test
pyright                                   # static checks (pyrightconfig.json, Python 3.12)

python run_server.py                      # API on :8000 (use this on Windows, see below)
uvicorn nl2sql.api:app --port 8000        # API on non-Windows

python scripts/ask.py "question" --no-execute   # generate + validate only, no MySQL contact
python scripts/ask.py --interactive --thread s1 # multi-turn conversation
```

Most scripts accept `--backend memory --embedder hashing` to run with no Postgres and no model download.

**End-to-end eval** (`eval/sql_cases.yaml`, held out from `context/examples/`; needs MySQL and the LLM):

```bash
python scripts/eval_e2e.py --check-gold                         # run gold SQL only, review sizes
python -u scripts/eval_e2e.py --backend memory --label <name>   # full run -> artifacts/eval/*.json
python scripts/eval_e2e.py --backend memory --only id1,id2 -v   # selected cases, print SQL
```

Scores by comparing result rows, not SQL text. Score against `state.execution.rows`, not `state.rows`, which is capped at `api.max_checkpointed_rows`.

**Rebuild order** (order matters — documents need the profile; validation needs the reference):

```bash
python scripts/dump_schema.py      # -> reference/physical_schema.json (committed on purpose)
python scripts/profile_db.py       # -> artifacts/schema_profile.json (sampled values, never commit)
python scripts/build_index.py      # -> pgvector + artifacts/schema_documents.jsonl
python scripts/calibrate.py        # -> artifacts/calibration.json (report for picking NL2SQL_FEWSHOT_THRESHOLD)
python scripts/dump_schema.py --check   # after a migration: non-zero exit on drift
```

`artifacts.md` explains every generated file. After changing the embedding model, re-run `scripts/eval_linking.py --grid` (retrieval constants) and `scripts/calibrate.py` (few-shot threshold) — the defaults in `RetrievalSettings`/`FewShotSettings` are measurements for a specific embedder, not principles.

## Testing

`tests/conftest.py` strips every `NL2SQL_*` env var and points `.env` at a nonexistent file for the whole session, so tests must pass settings explicitly. pgvector integration tests run only when `NL2SQL_TEST_PG_DSN` is set. End-to-end graph/API tests use `ScriptedLLM` (`nl2sql/generate/llm.py`) and `MemoryStore` (`nl2sql/vectorstore/memory.py`) injected via `build_deps(settings, store=..., llm=...)`.

## Architecture

**Pipeline graph** (`nl2sql/graph/`): `normalize → link_schema → retrieve_examples → generate → validate → [execute] → finalize`. The repair loop is graph topology in `edges.py`, not a loop in code:
- Fatal failures (non-SELECT, truncated output, LLM error) go straight to `finalize` — never retried.
- Repairable validation/execution failures loop back to `generate` until `llm.max_repairs + 1` attempts.
- **Empty results are success** — there is intentionally no edge from zero rows back to generate.
- `execute=False` is a dry run that stops after validation; with no `NL2SQL_DB_URL` the executor is `None` and the graph never executes.

**State vs. Deps**: `PipelineState` (`state.py`) is checkpointed and must be JSON-serialisable. Live objects (embedder, store, linker, LLM, validator, executor) live in the `Deps` dataclass (`deps.py`), built once at startup by `build_deps()` and bound into nodes with `functools.partial`. Nodes are `(state, deps) -> partial dict`.

- Nodes are wrapped with `@node(PipelineState)` (`node.py`), which raises on returned keys that aren't state fields — LangGraph otherwise silently drops them. Adding state means adding a field to `PipelineState`.
- New questions on an existing thread must start from `fresh_question_state(...)`, otherwise fields from the previous turn (attempts, SQL, rows, failure) leak into the new one.
- Checkpointed rows are capped (`api.max_checkpointed_rows`); `history` keeps question/SQL/row count per turn, not rows.

**Source of truth: the data dictionary** (`context/data_dictionary.*.yaml`, loaded by `nl2sql/schema/dictionary.py`). Fragments merge: entities union (duplicates error), tables merge column-by-column, list fields are additive (a later fragment can add but not remove a synonym). Specs use `extra="forbid"`. The dictionary is validated against `reference/physical_schema.json` both in `build_index.py` and at service startup in `build_deps()`; naming a column the DB lacks is fatal. Joins are authored (`data_dictionary.joins.yaml`) because FK direction can't be inferred safely.

**Retrieval** (`nl2sql/retrieval/linker.py`): documents come in three levels (`DocKind`: table / column / value) plus few-shot `example` docs, all in the same pgvector store. Search is hybrid — vector + Postgres full-text fused with RRF in one SQL statement (`vectorstore/pgvector.py`). The linker scores hits per table (with geometric decay on repeat hits), keeps tables within a score-range band, keeps connected components, adds junction/associative endpoints (gated), prunes to `max_tables`/`max_columns_per_table`, and renders a mini-DDL. Prompt size is a hard constraint: too many tables makes small models stop emitting SQL.

**Few-shot** (`nl2sql/fewshot/`): authored question/thought/SQL pairs in `context/examples/*.yaml`. The normalizer masks user-invented literals but keeps schema-anchored ones (value docs from `store.documents_of_kind("value")`). Below `fallback_min_examples` matches, baseline examples are used.

**Generate** (`nl2sql/generate/`): `prompt.py` builds the prompt, `llm.py` is a urllib OpenAI-compatible client (distinguishes our `max_tokens` cap from server context-window truncation), `validator.py` uses sqlglot to reject non-SELECT and unknown tables/columns, `executor.py` re-checks and enforces row limit/timeout.

**API** (`nl2sql/api.py`): FastAPI; `lifespan` builds Deps and an `AsyncPostgresSaver` checkpointer. Endpoints: `POST /ask`, `POST /api/chat` (streaming), `GET/DELETE /threads/{id}`, `GET /health`, `GET /schema/link`, `GET /graph`. `thread_id` is a caller-supplied namespace, not an auth boundary.

**Streaming** (`nl2sql/api_stream/ui_stream.py`): emits the Vercel AI SDK UI Message Stream protocol (SSE, `x-vercel-ai-ui-message-stream: v1` header, `[DONE]` sentinel). The graph runs to completion with `data-status` parts per node, then `data-sql`, then the summary as real `text-delta` tokens. All protocol details are confined to this one file. Summarization (`generate/summarize.py`) is deliberately **not** a graph node — it runs after the graph, called from the API layer, because token streaming doesn't fit atomic checkpoint writes.

**Observability** (`nl2sql/observability.py`): Logfire, every helper is a no-op when disabled or not installed. Result rows are never exported under any setting; question text and prompts are opt-in. Keep `instrument_langgraph` off against real data — it exports full state including rows.

## Platform notes

- Windows: psycopg's async driver doesn't work on the default Proactor event loop, so `run_server.py` starts uvicorn on a `SelectorEventLoop`. Use it instead of the `uvicorn` CLI on Windows.
- PowerShell `$env:VAR=""` removes a variable rather than setting it empty.
- Embedding `max_seq_length` defaults to 1024 deliberately; Qwen3's 32k default OOMs.
