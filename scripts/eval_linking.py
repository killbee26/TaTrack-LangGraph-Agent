"""
eval_linking.py
===============
Score schema linking against labelled cases, and grid-search the retrieval
constants rather than guessing them.

    python scripts/eval_linking.py                    # current settings
    python scripts/eval_linking.py --verbose          # every case
    python scripts/eval_linking.py --grid             # search the space
    python scripts/eval_linking.py --backend memory --embedder hashing

Why this exists
---------------
The retrieval constants were tuned by hand three times against two questions
that pull in opposite directions - one wanting few tables, one wanting many.
That is how you overfit. Fifteen labelled cases turn "does 0.4 look right"
into a number, and the grid evaluates every combination against all of them
at once.

It has already earned its place twice. It caught a per-modality
normalisation change that felt principled and measured worse (5/15 against
10/15), and it found that four failures shared one cause - `projects`
missing - which led to associative-endpoint closure and fixed all four.

The objective is a guess about your model
-----------------------------------------
Recall dominates, because a missing table makes a correct query impossible.
But an earlier version of this scorer treated extra tables as nearly free
and drove tuning toward 7.5 tables per query - and that broke generation
outright on a 4B model, which stopped emitting SQL at all. So the score now
penalises oversized prompts.

That penalty is calibrated from one observation on one model. It is the
best available guess, not a measurement. Confirm any chosen configuration
end to end with `scripts/ask.py` before trusting it.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

import yaml
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.config import RetrievalSettings, load_settings
from nl2sql.embeddings.base import build_embedder
from nl2sql.retrieval.linker import SchemaLinker
from nl2sql.schema.dictionary import DataDictionary
from nl2sql.schema.documents import DocumentBuilder, read_documents
from nl2sql.schema.profile import read_profile

#: Rough prompt cost of one CREATE TABLE block including column comments.
TOKENS_PER_TABLE = 320

#: Table count beyond which small models start failing to produce SQL.
#: Observed, not theoretical: on Gemma 3n E4B an 8-table DDL caused three
#: consecutive generations with no SELECT, while the same question with 4
#: tables succeeded first try.
PROMPT_TABLE_BUDGET = 5


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    required: list[str] = Field(default_factory=list)
    allowed: list[str] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)
    notes: str = ""


class CaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case: Case
    got: list[str]
    missing: list[str]
    noise: list[str]
    forbidden_hits: list[str]

    @property
    def recall(self) -> float:
        if not self.case.required:
            return 1.0
        found = len(self.case.required) - len(self.missing)
        return found / len(self.case.required)

    @property
    def precision(self) -> float:
        if not self.got:
            return 0.0
        good = sum(1 for t in self.got
                   if t in self.case.required or t in self.case.allowed)
        return good / len(self.got)

    @property
    def perfect(self) -> bool:
        return not self.missing and not self.forbidden_hits


def load_cases(path: str) -> list[Case]:
    raw = yaml.safe_load(Path(path).read_text()) or []
    return [Case.model_validate(entry) for entry in raw]


def score(linker: SchemaLinker, cases: Sequence[Case]) -> list[CaseResult]:
    results = []
    for case in cases:
        got = linker.link(case.question).tables
        got_set = set(got)
        results.append(CaseResult(
            case=case,
            got=got,
            missing=sorted(set(case.required) - got_set),
            noise=sorted(got_set - set(case.required) - set(case.allowed)),
            forbidden_hits=sorted(got_set & set(case.forbidden)),
        ))
    return results


def summarise(results: Sequence[CaseResult]) -> dict:
    n = len(results) or 1
    recall = sum(r.recall for r in results) / n
    precision = sum(r.precision for r in results) / n
    avg_tables = sum(len(r.got) for r in results) / n

    overrun = max(0.0, avg_tables - PROMPT_TABLE_BUDGET)
    size_penalty = min(0.35, overrun * 0.07)
    return {
        "cases": len(results),
        "perfect": sum(1 for r in results if r.perfect),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "combined": round((3 * recall + precision) / 4 - size_penalty, 4),
        "size_penalty": round(size_penalty, 4),
        "forbidden_hits": sum(len(r.forbidden_hits) for r in results),
        "avg_tables": round(avg_tables, 2),
        "est_schema_tokens": int(avg_tables * TOKENS_PER_TABLE),
    }


def report(results: Sequence[CaseResult], verbose: bool = False) -> None:
    for result in results:
        if result.perfect and not verbose:
            continue
        print(f"[{'PASS' if result.perfect else 'FAIL'}] {result.case.question}")
        print(f"       got:       {result.got}")
        if result.missing:
            print(f"       MISSING:   {result.missing}")
        if result.forbidden_hits:
            print(f"       FORBIDDEN: {result.forbidden_hits}")
        if result.noise and verbose:
            print(f"       noise:     {result.noise}")
        print()


def build_store(settings, args):
    embedder = build_embedder(settings.embedding)
    if args.backend == "pgvector":
        from nl2sql.vectorstore.pgvector import PgVectorStore
        return PgVectorStore(settings.vector, embedder)

    from nl2sql.vectorstore.memory import MemoryStore
    store = MemoryStore(embedder)
    documents_path = Path(args.documents)
    if documents_path.exists():
        docs = read_documents(documents_path)
    else:
        dictionary = DataDictionary.load(settings.dictionary_glob)
        profile = (read_profile(settings.profile_path)
                   if Path(settings.profile_path).exists() else None)
        docs = DocumentBuilder(dictionary, profile).build_all()
    store.upsert_documents(docs)
    return store


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["pgvector", "memory"],
                        default="pgvector")
    parser.add_argument("--embedder", choices=["qwen3", "bge-m3", "hashing"],
                        default=None)
    parser.add_argument("--cases", default="eval/linking_cases.yaml")
    parser.add_argument("--documents", default="artifacts/schema_documents.jsonl")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR, format="%(message)s")

    settings = load_settings()
    if args.embedder:
        settings.embedding.backend = args.embedder

    dictionary = DataDictionary.load(settings.dictionary_glob)
    store = build_store(settings, args)
    cases = load_cases(args.cases)
    print(f"{len(cases)} cases, embedder={settings.embedding.backend}, "
          f"backend={args.backend}, {store.count()} documents\n")

    if not args.grid:
        results = score(SchemaLinker(dictionary, store, settings.retrieval),
                        cases)
        report(results, verbose=args.verbose)
        stats = summarise(results)
        print("=== current settings ===")
        for key, value in stats.items():
            print(f"  {key:20s} {value}")
        if args.output:
            Path(args.output).write_text(json.dumps({
                "summary": stats,
                "cases": [r.model_dump() for r in results],
            }, indent=2, default=str))
            print(f"\nWrote {args.output}")
        return

    decays = [0.25, 0.5]
    bands = [0.4, 0.55, 0.7, 0.85]
    caps = [4, 5, 6, 8]
    gates = [0.5, 1.01]           # 1.01 disables closure
    #: How strongly a column hit promotes its parent table. Worth searching
    #: rather than assuming: it interacts with `column_hit_decay`, and the
    #: shipped 0.6 was never measured against anything.
    col_weights = [0.4, 0.6, 0.8]

    rows = []
    combinations = list(itertools.product(decays, bands, caps, gates,
                                          col_weights))
    print(f"grid: {len(combinations)} combinations\n")
    for decay, band, cap, gate, weight in combinations:
        tuned = settings.retrieval.model_copy(update={
            "column_hit_decay": decay,
            "score_range_band": band,
            "max_tables": cap,
            "associative_closure_min_ratio": gate,
            "column_hit_weight": weight,
        })
        stats = summarise(score(SchemaLinker(dictionary, store, tuned), cases))
        rows.append(((decay, band, cap, gate, weight), stats))

    rows.sort(key=lambda row: (-row[1]["combined"], row[1]["avg_tables"]))
    print(f"{'decay':>6} {'band':>6} {'cap':>4} {'gate':>5} {'colw':>5} | "
          f"{'recall':>7} {'prec':>7} {'comb':>7} {'perfect':>8} "
          f"{'tables':>7} {'tokens':>7}")
    print("-" * 94)
    for (decay, band, cap, gate, weight), stats in rows[:15]:
        print(f"{decay:>6} {band:>6} {cap:>4} {gate:>5} {weight:>5} | "
              f"{stats['recall']:>7.3f} {stats['precision']:>7.3f} "
              f"{stats['combined']:>7.3f} "
              f"{stats['perfect']:>4}/{stats['cases']:<3} "
              f"{stats['avg_tables']:>7.2f} {stats['est_schema_tokens']:>7}")

    params, best = rows[0]
    print(f"\nbest: decay={params[0]} band={params[1]} cap={params[2]} "
          f"gate={params[3]} column_hit_weight={params[4]}")
    print("      export as NL2SQL_RETRIEVAL_COLUMN_HIT_DECAY, "
          "_SCORE_RANGE_BAND, _MAX_TABLES,")
    print("      _ASSOCIATIVE_CLOSURE_MIN_RATIO, _COLUMN_HIT_WEIGHT")
    print(f"      recall={best['recall']:.3f} "
          f"perfect={best['perfect']}/{best['cases']} "
          f"tokens~{best['est_schema_tokens']}")

    failed = best["cases"] - best["perfect"]
    if failed >= 4:
        print(f"\n{failed} cases fail even at the best settings - more than")
        print("parameter tuning explains. Rerun without --grid and look at")
        print("what the failures have in COMMON; change the mechanism, not")
        print("the numbers. (Four cases missing the same table is how")
        print("associative-endpoint closure was found.)")
    elif failed:
        print(f"\n{failed} case(s) still fail. Check whether those labels are")
        print("right before tuning further, and confirm end to end with")
        print("scripts/ask.py - this scorer's objective is a guess about your")
        print("model's behaviour, not a measurement of it.")


if __name__ == "__main__":
    main()