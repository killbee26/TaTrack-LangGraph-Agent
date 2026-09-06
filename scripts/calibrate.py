"""
calibrate.py
============
Measure the actual similarity distribution of the example store, so the
few-shot threshold comes from data rather than from a number that was
authored for a different embedder.

    python scripts/calibrate.py
    python scripts/calibrate.py --questions questions.txt

Why the default cannot be trusted
---------------------------------
The plan this was built from specified cosine >= 0.82. That is a
hosted-embedding number. RRF-fused scores over a small library land around
0.02-0.04, so 0.82 would never fire and every question would fall back to
baseline examples - silently, since a fallback looks like a normal answer.

Run this after any embedder change. Read the per-question table, decide by
eye which top matches are CORRECT, and set the threshold below the lowest of
those but above the best WRONG one. If no such gap exists, the library needs
more examples rather than a better threshold.
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.config import load_settings
from nl2sql.embeddings.base import build_embedder
from nl2sql.fewshot.library import ExampleLibrary
from nl2sql.fewshot.normalizer import Normalizer
from nl2sql.fewshot.retriever import FewShotRetriever
from nl2sql.schema.dictionary import DataDictionary
from nl2sql.schema.documents import DocumentBuilder, read_documents
from nl2sql.schema.profile import read_profile

DEFAULT_QUESTIONS = [
    "candidates with 5+ years of python",
    "how many candidates are hired across all searches",
    "give me count of cxo level contacts",
    "candidates from Bengaluru top 10",
    "who is in the final interview stage",
    "python developers not at Google",
    "most experienced java developer",
    "candidates added in the last week",
    "my open tasks",
    "how many public postings are open",
    "which clients have the most candidates",
    "candidates who speak French",
]


def histogram(scores: list[float], bins: int = 10) -> str:
    if not scores:
        return "(no scores)"
    low, high = min(scores), max(scores)
    if high <= low:
        return f"all scores at {low:.4f}"
    width = (high - low) / bins
    lines = []
    for i in range(bins):
        left, right = low + i * width, low + (i + 1) * width
        count = sum(1 for s in scores
                    if left <= s < right or (i == bins - 1 and s == right))
        lines.append(f"  {left:.4f} - {right:.4f}  {'#' * min(40, count)} "
                     f"({count})")
    return "\n".join(lines)


def describe(values: list[float]) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "n": len(values),
        "min": round(min(values), 5),
        "p10": round(ordered[len(ordered) // 10], 5),
        "median": round(statistics.median(values), 5),
        "mean": round(statistics.mean(values), 5),
        "p90": round(ordered[-max(1, len(ordered) // 10)], 5),
        "max": round(max(values), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["pgvector", "memory"],
                        default="pgvector")
    parser.add_argument("--embedder", choices=["qwen3", "bge-m3", "hashing"],
                        default=None)
    parser.add_argument("--questions", default=None,
                        help="one per line; omit for a built-in set")
    parser.add_argument("--out", default="artifacts/calibration.json")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    settings = load_settings()
    if args.embedder:
        settings.embedding.backend = args.embedder

    dictionary = DataDictionary.load(settings.dictionary_glob)
    documents_path = Path("artifacts/schema_documents.jsonl")
    if documents_path.exists():
        docs = read_documents(documents_path)
    else:
        profile = (read_profile(settings.profile_path)
                   if Path(settings.profile_path).exists() else None)
        docs = DocumentBuilder(dictionary, profile).build_all()

    embedder = build_embedder(settings.embedding)
    if args.backend == "pgvector":
        from nl2sql.vectorstore.pgvector import PgVectorStore
        store = PgVectorStore(settings.vector, embedder)
    else:
        from nl2sql.vectorstore.memory import MemoryStore
        store = MemoryStore(embedder)
        store.upsert_documents(docs)

    library = ExampleLibrary.load(settings.fewshot.library_glob)
    normalizer = Normalizer(dictionary, docs)
    retriever = FewShotRetriever(library, normalizer, store, settings.fewshot,
                                 settings.embedding)
    # Index if the store holds no examples. On the pgvector path this used
    # to be skipped entirely, so calibration silently measured the baseline
    # fallback - every question scoring exactly 0.0 with the same top hit.
    if not store.documents_of_kind("example"):
        print("Store holds no examples; indexing them now.")
        retriever.index()

    questions = (
        [line.strip() for line in Path(args.questions).read_text().splitlines()
         if line.strip() and not line.startswith("#")]
        if args.questions else DEFAULT_QUESTIONS)

    print(f"{len(questions)} questions, {len(library.examples)} examples, "
          f"embedder={embedder.name}\n")

    top_scores: list[float] = []
    all_scores: list[float] = []
    per_question = []
    for question in questions:
        # threshold=0 so nothing is filtered - we want the raw distribution.
        hits = retriever.retrieve(question, top_k=args.top_k, threshold=0.0)
        scores = [h.score for h in hits]
        if scores:
            top_scores.append(scores[0])
            all_scores.extend(scores)
        per_question.append({
            "question": question,
            "top_hit": hits[0].example.id if hits else None,
            "top_score": scores[0] if scores else None,
            "hits": [{"id": h.example.id, "score": round(h.score, 5)}
                     for h in hits],
        })

    summary = {
        "embedder": embedder.name,
        "examples": len(library.examples),
        "top_score_stats": describe(top_scores),
        "all_hit_stats": describe(all_scores),
        "current_threshold": settings.fewshot.threshold,
        "per_question": per_question,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))

    print("=== top-hit distribution ===")
    print(histogram(top_scores))
    print("\n=== top-hit stats ===")
    for key, value in summary["top_score_stats"].items():
        print(f"  {key:8s} {value}")

    print("\nper question:")
    for entry in per_question:
        score = (f"{entry['top_score']:.5f}" if entry["top_score"] is not None
                 else "   -   ")
        print(f"  {score}  {entry['top_hit'] or '(none)':40s} "
              f"{entry['question']}")

    print(f"\nCurrent threshold: {settings.fewshot.threshold}")
    print("Set NL2SQL_FEWSHOT_THRESHOLD below the lowest score whose top hit "
          "you judge CORRECT,")
    print("but above the best one you judge WRONG. If there is no such gap, "
          "the library needs")
    print("more examples rather than a different number.")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()