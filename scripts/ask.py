"""
ask.py
======
Command-line entry point.

    # Validate only - no database contact, no risk
    python scripts/ask.py "candidates with 5+ years of python" --no-execute

    # Real answer
    python scripts/ask.py "how many candidates are hired"

    # Conversation: the second question refers back to the first
    python scripts/ask.py --interactive --thread mysession

Start with --no-execute on any new class of question. It shows exactly what
SQL was produced and what the validator made of it, with no round trip.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import InMemorySaver

from nl2sql import observability as obs
from nl2sql.config import load_settings
from nl2sql.graph.build import (build_graph, build_postgres_checkpointer,
                                describe, run, run_state)
from nl2sql.graph.deps import build_deps
from nl2sql.graph.state import GraphOutput


def render(result, show_rows: int = 20) -> str:
    lines = [f"Q: {result.question}"]
    if result.tables:
        lines.append(f"Tables: {', '.join(result.tables)}")
    if result.example_ids:
        lines.append(f"Examples: {', '.join(result.example_ids)}")
    lines.append(f"Attempts: {result.attempts}")

    if result.ok and result.empty:
        lines.append("Result: 0 rows - no records match")
    elif result.ok and result.row_count:
        lines.append(f"Result: {result.row_count} rows"
                     + (" (truncated)" if result.truncated else ""))
    elif result.ok:
        lines.append("Validated OK, not executed")
    else:
        lines.append(f"FAILED [{result.failure_kind.value}]: {result.error}")

    for warning in result.warnings:
        lines.append(f"  warn: {warning}")
    if result.sql:
        lines += ["", result.sql]

    if result.rows:
        lines.append("")
        lines.append(" | ".join(result.columns))
        lines.append("-" * min(100, sum(len(c) + 3 for c in result.columns)))
        for row in result.rows[:show_rows]:
            lines.append(" | ".join(str(row.get(c, ""))[:40]
                                    for c in result.columns))
        if result.row_count > show_rows:
            lines.append(f"... {result.row_count - show_rows} more rows")
    return "\n".join(lines)


def render_attempts(state) -> str:
    """Per-attempt detail.

    A question answered on the fourth try and one answered on the first are
    very different systems - at ~20s per generation that is 80 seconds
    versus 20. The headline output shows only the count, so this is where
    the repair loop becomes visible: what each attempt produced, and what
    the validator or the database rejected it for.
    """
    lines = ["", "--- attempts ---"]
    for attempt in state.attempts:
        lines.append(f"[{attempt.number}] llm={attempt.llm_ms}ms  "
                     f"{attempt.failure_kind.value}")
        if attempt.sql:
            for row in attempt.sql.splitlines():
                lines.append(f"      {row}")
        elif attempt.raw_completion:
            # No SQL extracted - the raw text is the only thing that
            # explains why.
            raw = " ".join(attempt.raw_completion.split())[:400]
            lines.append(f"      raw: {raw}")
        if attempt.failure:
            for row in attempt.failure.splitlines()[:6]:
                lines.append(f"      ! {row}")
        if attempt.execution and not attempt.execution.ok:
            lines.append(f"      ! mysql: {attempt.execution.error[:200]}")
    total = sum(a.llm_ms for a in state.attempts)
    lines.append(f"total generation time: {total/1000:.1f}s across "
                 f"{len(state.attempts)} attempt(s)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--thread", default="cli",
                        help="conversation id; reuse it for follow-ups")
    parser.add_argument("--no-execute", action="store_true",
                        help="generate and validate only")
    parser.add_argument("--param", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="bind parameter, e.g. --param user_id=42")
    parser.add_argument("--backend", choices=["pgvector", "memory"],
                        default="pgvector")
    parser.add_argument("--embedder", choices=["qwen3", "bge-m3", "hashing"],
                        default=None)
    parser.add_argument("--max-tables", type=int, default=None,
                        help="shrink the prompt; lower this first if a small "
                             "model returns prose instead of SQL")
    parser.add_argument("--few-shot-k", type=int, default=None)
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--trace", action="store_true",
                        help="force Logfire tracing on for this run")
    parser.add_argument("--debug", action="store_true",
                        help="show every attempt: its SQL, its failure, and "
                             "how long generation took")
    parser.add_argument("--show-graph", action="store_true")
    parser.add_argument("--interactive", "-i", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    settings = load_settings()
    if args.trace:
        settings.observability.enabled = True
    obs.configure(settings)
    if args.embedder:
        settings.embedding.backend = args.embedder
    if args.max_tables is not None:
        settings.retrieval.max_tables = args.max_tables
    if args.few_shot_k is not None:
        settings.fewshot.top_k = args.few_shot_k

    store = None
    if args.backend == "memory":
        from nl2sql.embeddings.base import build_embedder
        from nl2sql.schema.dictionary import DataDictionary
        from nl2sql.schema.documents import DocumentBuilder, read_documents
        from nl2sql.schema.profile import read_profile
        from nl2sql.vectorstore.memory import MemoryStore

        documents_path = Path("artifacts/schema_documents.jsonl")
        if documents_path.exists():
            docs = read_documents(documents_path)
        else:
            dictionary = DataDictionary.load(settings.dictionary_glob)
            profile = (read_profile(settings.profile_path)
                       if Path(settings.profile_path).exists() else None)
            docs = DocumentBuilder(dictionary, profile).build_all()
        store = MemoryStore(build_embedder(settings.embedding))
        store.upsert_documents(docs)

    deps = build_deps(settings, store=store)

    params: dict[str, str] = {}
    for item in args.param:
        key, _, value = item.partition("=")
        params[key] = value

    checkpointer_cm = None
    checkpointer = None
    if not args.no_checkpoint:
        try:
            checkpointer_cm = build_postgres_checkpointer(settings.vector.dsn)
            checkpointer = checkpointer_cm.__enter__()
            checkpointer.setup()
        except Exception as exc:
            print(f"note: Postgres checkpointing unavailable ({exc}); "
                  "using in-memory, so history is lost when this exits.",
                  file=sys.stderr)
            checkpointer_cm = None
            checkpointer = InMemorySaver()

    try:
        app = build_graph(deps, checkpointer=checkpointer)
        if args.show_graph:
            print(describe(app))
            return

        execute_sql = deps.can_execute and not args.no_execute

        def ask(question: str) -> None:
            if args.debug:
                state = run_state(app, question, thread_id=args.thread,
                                  params=params, execute_sql=execute_sql)
                print(render(GraphOutput.from_state(state)))
                print(render_attempts(state))
                return
            result = run(app, question, thread_id=args.thread, params=params,
                         execute_sql=execute_sql)
            if args.json:
                print(json.dumps(result.model_dump(mode="json"), indent=2,
                                 default=str))
            else:
                print(render(result))

        if args.question and not args.interactive:
            ask(args.question)
            return

        if not execute_sql:
            print("(validation only - no database, or --no-execute)")
        print(f"Thread {args.thread!r}. Follow-ups can refer to earlier "
              "answers. Ctrl-D to exit.")
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not question:
                continue
            try:
                ask(question)
            except Exception as exc:
                print(f"error: {exc}")
    finally:
        if checkpointer_cm is not None:
            checkpointer_cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()