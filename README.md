<div align="center">

# TaTrack NL→SQL Agent

**Ask a recruitment database questions in plain English. Get validated, read-only MySQL — and an answer.**

A LangGraph pipeline that links the question to a 36-table schema, writes SQL with a local
or serverless LLM, checks it with a SQL parser, repairs it when it is wrong, runs it, and streams a
summary to a chat UI.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-streaming-009688?logo=fastapi&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-read--only-4479A1?logo=mysql&logoColor=white)
![pgvector](https://img.shields.io/badge/Postgres-pgvector-4169E1?logo=postgresql&logoColor=white)
![Tests](https://img.shields.io/badge/tests-270%2B%20passing-2ea44f)

</div>

```text
Q: how many candidates know python
```
```sql
SELECT COUNT(DISTINCT c.id) AS candidate_count
FROM candidates c
WHERE c.deleted_at IS NULL
  AND EXISTS (
    SELECT 1 FROM skill_wise_experience swe
    WHERE swe.candidate_id = c.id
      AND LOWER(CONCAT(' ', swe.name, ' ')) REGEXP '[^a-z0-9+#.]python[^a-z0-9+#.]'
  )
```

Every line of that query is a lesson the pipeline learned the hard way: `COUNT(DISTINCT)` because
the data holds duplicate people, `deleted_at IS NULL` because rows are soft-deleted, `EXISTS` so a
candidate with five skills is not counted five times, and a word-boundary match because
`LIKE '%java%'` also matches *JavaScript*.

---

## Results

Measured end to end with [`scripts/eval_e2e.py`](scripts/eval_e2e.py): 36 held-out questions
(counts, joins, follow-ups, empty results and three refusal cases), scored by **comparing result rows
against gold SQL**, not by comparing SQL text. The best configuration scored the same in both
repeat rounds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/eval-progress-dark.svg">
  <img alt="End-to-end accuracy rising from 77% to 89% across four iterations" src="docs/images/eval-progress-light.svg" width="640">
</picture>

Each bar is a round of fixes found by reading the failures, not by tuning prompts per question:
*prompt + vocabulary* added business terms to the data dictionary; *structural fixes* made the
validator enforce soft-delete filters and let follow-up questions keep the previous answer's tables;
*linker selection* stopped tables reached through joins from taking slots that retrieval earned.
(The first two rounds used 30 questions; 6 more were written before the third round so part of the
set was never seen while fixing.)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/model-comparison-dark.svg">
  <img alt="Mellum 12B scores 89% against Qwen3-8B's 81%; Qwen3-8B answers faster" src="docs/images/model-comparison-light.svg" width="640">
</picture>

The pipeline is model-agnostic: any OpenAI-compatible server works. Above, the same pipeline on a
12B mixture-of-experts model running on a Mac mini (MLX) and on Qwen3-8B on a RunPod serverless
vLLM worker. Qwen3's three extra misses were all free-text matching (`LIKE 'microsoft%'` instead of
`'%microsoft%'`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/capabilities-dark.svg">
  <img alt="Pass rate per capability: 100% on single-table, joins, free text, soft deletes, safety; 60-67% on follow-ups, group-bys and recruiting stages" src="docs/images/capabilities-light.svg" width="640">
</picture>

What is still hard: questions where two parts of the schema share a word. "Stage" can mean a
candidate's recruiting stage or a sales deal's stage, and both tables exist.

---

## How it works

```mermaid
flowchart TB
    U([Chat UI<br/>Vercel AI SDK]) -->|POST /api/chat| API[FastAPI]
    API --> G

    subgraph G[LangGraph pipeline]
        direction TB
        N[normalize] --> L[link_schema] --> E[retrieve_examples] --> GEN[generate]
        GEN --> V{validate}
        V -->|repairable error| GEN
        V -->|ok| X[execute]
        X -->|SQL error| GEN
        X --> F[finalize]
        V -->|write / fatal| F
    end

    L <-->|hybrid search| PG[(Postgres + pgvector<br/>schema & example docs)]
    E <--> PG
    GEN <-->|OpenAI-compatible| LLM[[LLM<br/>LM Studio · MLX · vLLM]]
    X -->|read-only SELECT| MY[(MySQL<br/>business data)]
    F --> S[summarize<br/>token stream] --> API
    G <-.->|checkpoints| PG
```

Two databases, never mixed: **MySQL** holds the business data and is only ever read;
**Postgres + pgvector** holds embeddings and LangGraph conversation checkpoints.

### 1. Schema linking — the part that decides accuracy

A small model given all 36 tables stops writing SQL. Given the wrong 4, it writes confident, wrong
SQL. [`nl2sql/retrieval/linker.py`](nl2sql/retrieval/linker.py) picks the right handful:

```mermaid
flowchart TD
    Q[question] --> H["Hybrid search<br/>vector + Postgres full-text, fused with RRF"]
    H --> SC["Score per table<br/>geometric decay on repeat hits"]
    SC --> CC["Keep the best connected group<br/>(tables the SQL could actually join)"]
    CC --> B["Range band<br/>drop the weak tail"]
    B --> T["Traverse the join graph<br/>junction tables · associative endpoints · lookups"]
    T --> P["Budgeted selection<br/>retrieved tables first; join tables only as a bundle"]
    P --> D["Mini-DDL + join hints + caveats + 'always apply' filters"]
```

Documents exist at three levels — table, column and sampled value — so *"hired"* can resolve to a
literal in `candidate_statuses` and *"Pune"* to a city column. Every constant here was measured
against [`eval/linking_cases.yaml`](eval/linking_cases.yaml) with `scripts/eval_linking.py --grid`
(currently 13/15 questions linked perfectly, 92% recall).

### 2. A data dictionary as the source of truth

[`context/data_dictionary.*.yaml`](context/) describes what the raw schema cannot: synonyms
("searches" are internal projects), numbers stored as text that must be `CAST`, soft-delete rules,
which way a foreign key points, and data-quality caveats (the `languages` table also contains
*Python* and *Docker*, filed there by a résumé parser). It is validated against
[`reference/physical_schema.json`](reference/physical_schema.json) at startup — naming a column the
database lacks is a startup error, not a runtime surprise.

### 3. Repair is graph topology, not a retry loop

The routing lives in [`nl2sql/graph/edges.py`](nl2sql/graph/edges.py):

| Outcome | Route |
|---|---|
| Unknown column, missing soft-delete filter, MySQL error | back to `generate` with the exact error, up to `max_repairs` |
| Non-`SELECT`, truncated output, model unreachable | straight to `finalize` — never retried |
| **Zero rows** | **success** — there is deliberately no edge from "empty" back to `generate`, so the model is never taught to loosen filters until something comes back |

### 4. Safety in layers

- **Validator** ([`validator.py`](nl2sql/generate/validator.py)) parses every statement with `sqlglot`:
  one `SELECT` only, every table and column must exist, every soft-deleted table must be filtered.
- **Executor** re-checks, enforces a row limit and a statement timeout.
- **Credentials columns** are not in the dictionary, so they cannot be linked or selected.
- **Observability** ([Logfire](https://logfire.pydantic.dev/)) never exports result rows under any
  setting; question text and prompts are opt-in.

### 5. Streaming to a chat UI

`POST /api/chat` speaks the Vercel AI SDK UI-message stream: a `data-status` part per graph node,
then the validated SQL, then the summary as real token deltas. Summarisation runs *after* the graph
rather than as a node, because token streaming and atomic checkpoint writes do not mix.

---

## Quick start

```bash
docker compose up -d                     # Postgres + pgvector
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env                     # set NL2SQL_DB_URL and the LLM endpoint
```

Build the retrieval index (order matters):

```bash
python scripts/dump_schema.py            # physical schema snapshot
python scripts/profile_db.py             # sample values (stays local, git-ignored)
python scripts/build_index.py            # embed documents into pgvector
```

Ask something:

```bash
python scripts/ask.py "how many candidates know python" --no-execute   # generate + validate only
python scripts/ask.py --interactive --thread demo                       # multi-turn
python run_server.py                                                    # API on :8000
```

> **Windows:** use `run_server.py` rather than the `uvicorn` CLI — psycopg's async driver needs a
> selector event loop.

### Point it at any OpenAI-compatible model

```ini
# LM Studio (default)
NL2SQL_LLM_BASE_URL=http://localhost:1234/v1

# RunPod serverless vLLM
NL2SQL_LLM_BASE_URL=https://api.runpod.ai/v2/<endpoint-id>/openai/v1
NL2SQL_LLM_MODEL=Qwen/Qwen3-8B
NL2SQL_LLM_API_KEY=...
NL2SQL_LLM_MAX_TOKENS=6144   # prompt + this must fit the worker's MAX_MODEL_LEN
```

Every setting, and why its default was chosen, is documented in [`.env.example`](.env.example).

---

## Evaluation

```bash
pytest                                                    # 270+ tests, no DB or model needed
python scripts/eval_linking.py --backend memory           # schema-linking recall / precision
python scripts/eval_e2e.py --check-gold                   # run the gold SQL only
python -u scripts/eval_e2e.py --backend memory --repeat 2 --label my-run
python scripts/readme_charts.py                           # regenerate the charts above
```

The test suite is hermetic: a scripted LLM and an in-memory vector store stand in for the real
ones, and every test that pins a routing rule says which failure it prevents.

---

## Project layout

```text
nl2sql/
  graph/          LangGraph nodes, edges (repair routing), state, dependency wiring
  retrieval/      schema linker: scoring, graph traversal, budgeted selection, mini-DDL
  generate/       prompt, OpenAI-compatible client, sqlglot validator, executor, summariser
  fewshot/        example library, literal-masking normaliser, example retriever
  schema/         data-dictionary loader, merge rules, document builder
  vectorstore/    pgvector hybrid search (and an in-memory twin for tests)
  api.py          FastAPI app;  api_stream/ - Vercel AI SDK stream protocol
context/          data dictionary fragments + few-shot examples
eval/             linking and end-to-end question sets
scripts/          index building, profiling, evals, chart generation
```

## What I would do next

- **A cross-encoder reranker** on schema linking. Every remaining linking miss is a ranking
  mistake (the right table was retrieved but ranked below a near-synonym), which is what rerankers
  fix.
- **Retrieval over free text** for résumés and notes, routed alongside SQL: SQL for counting and
  filtering, BM25 + embeddings for "who has led a cloud migration".
- **Few-shot selection that can say no.** Twelve extra examples covering new tables *lowered* the
  score (89% → 83%), because the retriever always fills its slots and generic examples displaced
  relevant ones. They are kept in [`context/examples/experimental/`](context/examples/experimental/)
  until selection is fixed.
