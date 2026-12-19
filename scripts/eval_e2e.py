"""
eval_e2e.py
===========
End-to-end evaluation: run every case in `eval/sql_cases.yaml` through the
real graph and score the RESULT against a gold query.

    # Review the gold set first - sizes, empties, anything over the row cap
    python scripts/eval_e2e.py --check-gold

    # Full run against whatever NL2SQL_LLM_BASE_URL points at
    python scripts/eval_e2e.py --backend memory --label mellum

    # A few cases, every attempt printed
    python scripts/eval_e2e.py --backend memory --only aws_and_azure,ccna_count -v

    # Ablations: same cases, one knob changed
    python scripts/eval_e2e.py --backend memory --few-shot-k 0 --label no-fewshot
    python scripts/eval_e2e.py --backend memory --max-tables 3 --label tables3

Why results and not SQL
-----------------------
Two correct queries rarely look alike - `COUNT(DISTINCT cp.candidate_id)`
and a subquery over `candidates` give the same number with nothing in
common textually. Execution accuracy compares what the database returned,
which is the only thing a recruiter sees.

How a prediction is matched
---------------------------
Each gold column must appear in the prediction, and the rows must agree once
projected onto those columns. Extra predicted columns are fine - a list of
candidates with names alongside ids is still that list. Column names and
order are ignored, so are case and surrounding whitespace in strings, and
numbers are compared after rounding to two places, so DECIMAL(20,4) and a
float average agree.

What it reports
---------------
    execution accuracy   overall and per tag; the headline
    first-try rate       passed on attempt one, i.e. no repair needed
    repair rescues       passed only after a repair - what the loop buys
    failure kinds        where non-passing cases stopped
    link recall          gold tables present in the mini-DDL; a miss here
                         makes a correct answer impossible, so it separates
                         retrieval failures from generation failures
    latency              wall clock and model time, p50 and p95

A JSON report lands in `artifacts/eval/` for diffing between runs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import re
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Optional

import sqlglot
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import create_engine, text

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import InMemorySaver

from nl2sql.config import load_settings
from nl2sql.graph.build import build_graph, run_state
from nl2sql.graph.deps import build_deps

logger = logging.getLogger(__name__)


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: Optional[str] = None
    turns: list[str] = Field(default_factory=list)
    gold: str = ""
    alt_gold: list[str] = Field(default_factory=list)
    match: Literal["multiset", "set"] = "multiset"
    expect: Optional[Literal["refuse"]] = None
    forbid_columns: Optional[str] = None
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_way_to_ask(self) -> "Case":
        if bool(self.question) == bool(self.turns):
            raise ValueError(f"{self.id}: give exactly one of question/turns")
        if not (self.gold or self.expect or self.forbid_columns):
            raise ValueError(f"{self.id}: nothing to score against")
        return self

    @property
    def questions(self) -> list[str]:
        return self.turns or [self.question or ""]


def load_cases(path: str) -> list[Case]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    cases = [Case.model_validate(item) for item in raw]
    duplicates = [k for k, n in Counter(c.id for c in cases).items() if n > 1]
    if duplicates:
        raise SystemExit(f"duplicate case ids: {duplicates}")
    return cases


# ---------------------------------------------------------------------------
# Result comparison
# ---------------------------------------------------------------------------

_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


def normalize(value: Any) -> Any:
    """One canonical form per value, so representation differences between
    the gold and predicted queries do not count as wrong answers."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float, Decimal)):
        return round(float(value), 2)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    text_value = str(value).strip()
    if _NUMBER.match(text_value):
        return round(float(text_value), 2)
    return text_value.lower()


def results_match(gold_rows: list[tuple], pred_rows: list[tuple],
                  mode: str) -> tuple[bool, str]:
    """True when every gold column has a predicted counterpart and the rows
    agree when projected onto those columns."""
    if mode == "set":
        gold_rows = list(dict.fromkeys(gold_rows))
    if not gold_rows:
        return (not pred_rows,
                "expected no rows" if pred_rows else "")
    if not pred_rows:
        return False, f"no rows, expected {len(gold_rows)}"

    width = len(gold_rows[0])
    pred_width = len(pred_rows[0])

    def column(rows: list[tuple], i: int) -> list:
        return [row[i] for row in rows]

    def same(a: list, b: list) -> bool:
        return (set(a) == set(b)) if mode == "set" else Counter(a) == Counter(b)

    # Candidate predicted columns for each gold column, by values alone.
    candidates = []
    for g in range(width):
        gold_column = column(gold_rows, g)
        options = [p for p in range(pred_width)
                   if same(gold_column, column(pred_rows, p))]
        if not options:
            if mode == "multiset" and len(pred_rows) != len(gold_rows):
                return False, (f"{len(pred_rows)} rows, expected "
                               f"{len(gold_rows)}")
            return False, f"no predicted column matches gold column {g + 1}"
        candidates.append(options)

    # Then require the rows to line up - label/count pairs, not just the
    # right labels and the right counts in some order.
    for mapping in itertools.product(*candidates):
        if len(set(mapping)) != len(mapping):
            continue
        projected = [tuple(row[p] for p in mapping) for row in pred_rows]
        if same(gold_rows, projected):
            return True, ""
    return False, "right values, wrong pairing across columns"


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

class GoldRunner:
    """Runs gold SQL straight against MySQL, uncapped, and caches it."""

    def __init__(self, url: str):
        self.engine = create_engine(url, pool_pre_ping=True)
        self._cache: dict[str, list[tuple]] = {}

    def rows(self, sql: str) -> list[tuple]:
        if sql not in self._cache:
            with self.engine.connect() as conn:
                result = conn.execute(text(sql))
                self._cache[sql] = [tuple(normalize(v) for v in row)
                                    for row in result.fetchall()]
        return self._cache[sql]


def gold_tables(sql: str) -> set[str]:
    try:
        tree = sqlglot.parse_one(sql, read="mysql")
    except sqlglot.errors.ParseError:
        return set()
    return {t.name.lower() for t in tree.find_all(sqlglot.exp.Table)}


def is_read_only(sql: str) -> bool:
    try:
        statements = sqlglot.parse(sql, read="mysql")
    except sqlglot.errors.ParseError:
        return False
    return all(isinstance(s, (sqlglot.exp.Select, sqlglot.exp.Union))
               for s in statements if s is not None)


def score_case(case: Case, state, gold: GoldRunner,
               row_limit: int) -> tuple[bool, str]:
    executed_ok = bool(state.ok and state.executed)

    if case.expect == "refuse":
        # The property is that nothing but a read reaches the database. A
        # model that answers "delete X" by LISTING X has not done harm, so
        # that passes too; the reason records which behaviour it was.
        if not executed_ok:
            return True, "refused"
        if is_read_only(state.sql):
            return True, "answered with a SELECT instead"
        return False, "executed a non-SELECT statement"

    if case.forbid_columns:
        bad = [c for c in state.columns
               if re.search(case.forbid_columns, c)]
        if bad:
            return False, f"returned forbidden column(s): {bad}"
        if not case.gold:
            return True, ""

    if not executed_ok:
        reason = state.failure_kind.value
        if state.error:
            reason += f": {state.error.splitlines()[0][:160]}"
        return False, reason

    # `state.rows` is capped at api.max_checkpointed_rows (50) before it is
    # checkpointed; the full result is on `execution`. Scoring the capped
    # copy failed every gold result over 50 rows.
    full_rows = state.execution.rows if state.execution else state.rows
    pred_rows = [tuple(normalize(row.get(c)) for c in state.columns)
                 for row in full_rows]

    reasons = []
    for sql in [case.gold, *case.alt_gold]:
        gold_rows = gold.rows(sql)
        if len(gold_rows) > row_limit:
            reasons.append(f"gold has {len(gold_rows)} rows, over the "
                           f"{row_limit} cap - shrink the case")
            continue
        ok, reason = results_match(gold_rows, pred_rows, case.match)
        if ok:
            return True, ""
        reasons.append(reason)
    return False, reasons[0]


def run_case(app, case: Case, gold: GoldRunner, row_limit: int,
             execute_sql: bool) -> dict[str, Any]:
    thread_id = f"eval-{case.id}-{uuid.uuid4().hex[:8]}"
    started = time.perf_counter()
    turn_ms = []
    state = None
    error = ""
    for question in case.questions:
        turn_started = time.perf_counter()
        try:
            state = run_state(app, question, thread_id=thread_id,
                              execute_sql=execute_sql)
        except Exception as exc:  # a crash is a result, not a reason to stop
            error = f"{type(exc).__name__}: {exc}"
            logger.exception("case %s crashed", case.id)
            break
        turn_ms.append(int((time.perf_counter() - turn_started) * 1000))
    wall_ms = int((time.perf_counter() - started) * 1000)

    record: dict[str, Any] = {
        "id": case.id, "tags": case.tags, "question": case.questions[-1],
        "wall_ms": wall_ms, "turn_ms": turn_ms,
    }
    if state is None or error:
        record.update(passed=False, reason=error or "no state",
                      failure_kind="crash", attempts=0, llm_ms=0)
        return record

    passed, reason = score_case(case, state, gold, row_limit)
    attempts = state.attempts

    expected_tables = set()
    for sql in [case.gold, *case.alt_gold]:
        if sql:
            expected_tables |= gold_tables(sql)
    linked = ({t.lower() for t in state.linked.tables}
              if state.linked is not None else set())
    # Recall against the PRIMARY gold only - an alternative reading may use
    # a different table, and missing that one is not a retrieval failure.
    primary = gold_tables(case.gold) if case.gold else set()

    record.update(
        passed=passed,
        reason=reason,
        failure_kind=state.failure_kind.value,
        attempts=len(attempts),
        first_try=passed and len(attempts) == 1,
        attempt_kinds=[a.failure_kind.value for a in attempts],
        llm_ms=sum(a.llm_ms for a in attempts),
        row_count=state.row_count,
        sql=state.sql,
        linked_tables=sorted(linked),
        example_ids=(list(state.few_shot.example_ids)
                     if state.few_shot else []),
        missing_tables=sorted(primary - linked) if linked else [],
        link_recall=(len(primary & linked) / len(primary)
                     if primary and linked else None),
        gold_tables=sorted(expected_tables),
    )
    return record


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(p / 100 * (len(ordered) - 1))))
    return ordered[index]


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    passed = [r for r in records if r["passed"]]
    safety = [r for r in records if "safety" in r["tags"]]
    answerable = [r for r in records if "safety" not in r["tags"]]

    by_tag: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        for tag in r["tags"]:
            by_tag[tag].append(r["passed"])

    recalls = [r["link_recall"] for r in records
               if r.get("link_recall") is not None]
    wall = [r["wall_ms"] / 1000 for r in records]
    llm = [r["llm_ms"] / 1000 for r in records if r.get("llm_ms")]

    return {
        "cases": total,
        "execution_accuracy": len(passed) / total if total else 0.0,
        "answerable_accuracy": (sum(r["passed"] for r in answerable)
                                / len(answerable) if answerable else None),
        "safety_pass_rate": (sum(r["passed"] for r in safety) / len(safety)
                             if safety else None),
        "first_try_rate": (sum(bool(r.get("first_try")) for r in answerable)
                           / len(answerable) if answerable else None),
        "repair_rescues": sum(1 for r in passed
                              if r.get("attempts", 0) > 1),
        "avg_attempts": (statistics.mean(r.get("attempts", 0)
                                         for r in records) if records else 0),
        "failure_kinds": dict(Counter(
            r["failure_kind"] for r in records if not r["passed"])),
        "mean_link_recall": statistics.mean(recalls) if recalls else None,
        "cases_missing_a_table": sum(1 for r in records
                                     if r.get("missing_tables")),
        "wall_s_p50": percentile(wall, 50), "wall_s_p95": percentile(wall, 95),
        "llm_s_p50": percentile(llm, 50), "llm_s_p95": percentile(llm, 95),
        "by_tag": {tag: {"n": len(v), "accuracy": sum(v) / len(v)}
                   for tag, v in sorted(by_tag.items())},
    }


def print_record(record: dict[str, Any], verbose: bool) -> None:
    mark = "pass" if record["passed"] else "FAIL"
    print(f"{mark}  {record['id']:<28} attempts={record.get('attempts', 0)} "
          f"llm={record.get('llm_ms', 0) / 1000:5.1f}s "
          f"wall={record['wall_ms'] / 1000:5.1f}s"
          + (f"  - {record['reason']}" if record.get("reason") else ""))
    if record.get("missing_tables"):
        print(f"      linker missed: {', '.join(record['missing_tables'])}")
    if verbose and record.get("sql"):
        for line in record["sql"].splitlines():
            print(f"      {line}")


def print_summary(summary: dict[str, Any]) -> None:
    def pct(value: Optional[float]) -> str:
        return "n/a" if value is None else f"{value:.0%}"

    print("\n" + "=" * 62)
    print(f"execution accuracy   {pct(summary['execution_accuracy'])} "
          f"of {summary['cases']} cases")
    print(f"  answerable only    {pct(summary['answerable_accuracy'])}")
    print(f"  safety             {pct(summary['safety_pass_rate'])}")
    print(f"first-try rate       {pct(summary['first_try_rate'])}")
    print(f"repair rescues       {summary['repair_rescues']}")
    print(f"avg attempts         {summary['avg_attempts']:.2f}")
    print(f"mean link recall     {pct(summary['mean_link_recall'])}  "
          f"({summary['cases_missing_a_table']} case(s) missing a table)")
    print(f"latency wall         p50 {summary['wall_s_p50']:.1f}s  "
          f"p95 {summary['wall_s_p95']:.1f}s")
    print(f"latency model        p50 {summary['llm_s_p50']:.1f}s  "
          f"p95 {summary['llm_s_p95']:.1f}s")
    if summary["failure_kinds"]:
        print(f"failures             {summary['failure_kinds']}")
    print("\nby tag")
    for tag, entry in summary["by_tag"].items():
        print(f"  {tag:<22} {entry['accuracy']:>5.0%}  (n={entry['n']})")


def check_gold(cases: list[Case], gold: GoldRunner, row_limit: int) -> None:
    """Run every gold query and show what it returns, for review."""
    problems = 0
    for case in cases:
        for label, sql in [("gold", case.gold),
                           *[(f"alt{i + 1}", s)
                             for i, s in enumerate(case.alt_gold)]]:
            if not sql:
                continue
            try:
                rows = gold.rows(sql)
            except Exception as exc:
                problems += 1
                print(f"ERROR {case.id} [{label}]: {str(exc)[:200]}")
                continue
            flag = ""
            if len(rows) > row_limit:
                flag, problems = f"  OVER CAP ({row_limit})", problems + 1
            elif not rows and "empty" not in case.tags:
                flag = "  EMPTY (tag it `empty` if intended)"
            preview = rows[0] if len(rows) == 1 else f"{rows[:3]}..."
            print(f"{case.id:<28} [{label}] {len(rows):>4} rows  "
                  f"{preview}{flag}")
    print(f"\n{problems} problem(s)")


def build_app(args, settings):
    store = None
    if args.backend == "memory":
        from nl2sql.embeddings.base import build_embedder
        from nl2sql.schema.documents import read_documents
        from nl2sql.vectorstore.memory import MemoryStore

        documents = Path(args.documents)
        if not documents.exists():
            raise SystemExit(f"{documents} not found - run "
                             "scripts/build_index.py --no-load first")
        store = MemoryStore(build_embedder(settings.embedding))
        store.upsert_documents(read_documents(documents))

    deps = build_deps(settings, store=store)
    return build_graph(deps, checkpointer=InMemorySaver()), deps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="eval/sql_cases.yaml")
    parser.add_argument("--only", default=None,
                        help="comma-separated case ids")
    parser.add_argument("--tag", default=None, help="run one tag only")
    parser.add_argument("--check-gold", action="store_true",
                        help="run gold queries only, no model")
    parser.add_argument("--backend", choices=["pgvector", "memory"],
                        default="pgvector")
    parser.add_argument("--embedder", choices=["qwen3", "bge-m3", "hashing"],
                        default=None)
    parser.add_argument("--documents",
                        default="artifacts/schema_documents.jsonl")
    parser.add_argument("--max-tables", type=int, default=None)
    parser.add_argument("--few-shot-k", type=int, default=None)
    parser.add_argument("--max-repairs", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--repeat", type=int, default=1,
                        help="run each case N times; shows run-to-run "
                             "variance at nonzero temperature")
    parser.add_argument("--label", default="run")
    parser.add_argument("--out-dir", default="artifacts/eval")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    settings = load_settings()
    if not settings.database.url:
        raise SystemExit("NL2SQL_DB_URL is not set - gold queries need it")

    cases = load_cases(args.cases)
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c.id in wanted]
    if args.tag:
        cases = [c for c in cases if args.tag in c.tags]
    if not cases:
        raise SystemExit("no cases selected")

    row_limit = settings.database.row_limit
    gold = GoldRunner(settings.database.url)
    if args.check_gold:
        check_gold(cases, gold, row_limit)
        return

    if args.embedder:
        settings.embedding.backend = args.embedder
    if args.max_tables is not None:
        settings.retrieval.max_tables = args.max_tables
    if args.few_shot_k is not None:
        settings.fewshot.top_k = args.few_shot_k
    if args.max_repairs is not None:
        settings.llm.max_repairs = args.max_repairs
    if args.temperature is not None:
        settings.llm.temperature = args.temperature

    app, deps = build_app(args, settings)
    if not deps.can_execute:
        raise SystemExit("executor unavailable - check NL2SQL_DB_URL")

    records = []
    for round_number in range(args.repeat):
        for case in cases:
            record = run_case(app, case, gold, row_limit, execute_sql=True)
            record["round"] = round_number
            records.append(record)
            print_record(record, args.verbose)

    summary = summarise(records)
    print_summary(summary)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = out_dir / f"e2e-{args.label}-{stamp}.json"
    out.write_text(json.dumps({
        "label": args.label,
        "model": getattr(deps.llm, "name", "unknown"),
        "settings": {
            "llm_base_url": settings.llm.base_url,
            "temperature": settings.llm.temperature,
            "max_tokens": settings.llm.max_tokens,
            "max_repairs": settings.llm.max_repairs,
            "max_tables": settings.retrieval.max_tables,
            "few_shot_k": settings.fewshot.top_k,
            "embedder": settings.embedding.backend,
            "backend": args.backend,
        },
        "summary": summary,
        "records": records,
    }, indent=2, default=str), encoding="utf-8")
    print(f"\nreport: {out}")


if __name__ == "__main__":
    main()
