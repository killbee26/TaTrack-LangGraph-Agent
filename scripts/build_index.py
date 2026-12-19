"""
build_index.py
==============
Build the document corpus from the dictionary and load it into the vector
store.

    # Everything, into Postgres
    python scripts/build_index.py

    # Rebuild documents only, no database
    python scripts/build_index.py --no-load

    # Cheap check with no model download
    python scripts/build_index.py --embedder hashing --backend memory --no-load

Order of operations matters
---------------------------
Documents are inserted BEFORE the HNSW index is built. Building the index on
an empty table and inserting into it is markedly slower than the reverse,
and on a corpus this size that difference is most of the build time.

Dimension is fixed before the model loads
-----------------------------------------
The pgvector column is `vector(N)` where N comes from settings, not from the
loaded model. That is deliberate: the table can be created before the
embedder is constructed, and a mismatch is caught at construction with a
clear message rather than at insert time - after the whole corpus has been
embedded.
"""

from __future__ import annotations

import argparse
import glob
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.config import load_settings
from nl2sql.embeddings.base import HashingEmbedder, build_embedder
from nl2sql.schema.dictionary import DataDictionary, load_reference_schema
from nl2sql.schema.documents import DocumentBuilder, write_documents
from nl2sql.schema.profile import read_profile


def _index_examples(settings, store, embedder, dictionary, docs) -> None:
    """Embed the authored example library into the store."""
    from nl2sql.fewshot.library import ExampleLibrary
    from nl2sql.fewshot.normalizer import Normalizer
    from nl2sql.fewshot.retriever import FewShotRetriever

    if not glob.glob(settings.fewshot.library_glob):
        print(f"No examples matched {settings.fewshot.library_glob} - "
              "generation will work from schema alone.")
        return

    library = ExampleLibrary.load(settings.fewshot.library_glob)
    normalizer = Normalizer(dictionary, docs)
    report = library.validate_against(dictionary, normalizer)
    if not report.ok:
        print("Example library failed validation:")
        print(report.render())
        sys.exit(1)

    retriever = FewShotRetriever(library, normalizer, store,
                                 settings.fewshot, settings.embedding)
    count = retriever.index()
    print(f"Indexed {count} examples  {library.stats()['by_complexity']}")


def _load_examples(settings, store, dictionary, docs) -> None:
    """Index the example library into the same store as the schema.

    This belongs here rather than only in `build_deps()`. It was missing,
    and the symptom was baffling: `calibrate.py` reported a similarity of
    exactly 0.0000 for all twelve questions with the same example returned
    every time. That was the baseline fallback firing, because the store
    held no example documents at all - the API worked (build_deps indexes
    them at startup) while every offline tool that reads the persisted
    store saw an empty library.

    Persisting them also means the API no longer has to re-embed fifteen
    examples on every process start.
    """
    from pathlib import Path

    from nl2sql.fewshot.library import ExampleLibrary
    from nl2sql.fewshot.normalizer import Normalizer
    from nl2sql.fewshot.retriever import FewShotRetriever

    if not list(Path().glob(settings.fewshot.library_glob)):
        print(f"No examples matched {settings.fewshot.library_glob} - "
              "the model will work from schema alone.")
        return

    library = ExampleLibrary.load(settings.fewshot.library_glob)
    normalizer = Normalizer(dictionary, [d for d in docs
                                         if d.kind.value == "value"])
    report = library.validate_against(dictionary, normalizer)
    if not report.ok:
        print("Example library failed validation:")
        print(report.render())
        sys.exit(1)

    retriever = FewShotRetriever(library, normalizer, store,
                                 settings.fewshot, settings.embedding)
    count = retriever.index()
    print(f"Indexed {count} examples: {library.stats()}")
    for warning in report.warnings[:3]:
        print(f"  WARN  {warning.splitlines()[0]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["pgvector", "memory"],
                        default="pgvector")
    parser.add_argument("--embedder", choices=["qwen3", "bge-m3", "hashing"],
                        default=None, help="overrides settings")
    parser.add_argument("--documents", default="artifacts/schema_documents.jsonl")
    parser.add_argument("--no-load", action="store_true",
                        help="write documents but do not touch the store")
    parser.add_argument("--lenient", action="store_true",
                        help="downgrade unknown dictionary keys to warnings")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    settings = load_settings()
    if args.embedder:
        settings.embedding.backend = args.embedder
        # Settings clears instruction prefixes itself for symmetric
        # backends - no need to do it here.

    # --- dictionary ----------------------------------------------------
    dictionary = DataDictionary.load(settings.dictionary_glob,
                                     strict=not args.lenient)
    print("Dictionary:", dictionary.stats())
    for warning in dictionary.parse_warnings:
        print(f"  WARN  {warning}")

    if not args.skip_validation:
        physical = load_reference_schema(settings.reference_schema)
        report = dictionary.validate_against(physical)
        print("Validation:")
        print(report.render())
        if not report.ok:
            print("\nRefusing to build: the dictionary describes columns the "
                  "database does not have. Embedding those would put "
                  "hallucinated schema into retrieval, which is the exact "
                  "failure this design exists to prevent.")
            sys.exit(1)
        # Same as build_deps(), so table documents carry the same
        # "Always apply" predicates the prompt will.
        added = dictionary.apply_global_default_filters(physical)
        print(f"Global default filters added to {len(added)} table(s)")

    # --- documents -----------------------------------------------------
    profile = None
    if Path(settings.profile_path).exists():
        profile = read_profile(settings.profile_path)
        print(f"Using profile {settings.profile_path}")
    else:
        print(f"No profile at {settings.profile_path} - value documents will "
              "be skipped. Run scripts/profile_db.py to enable them.")

    docs = DocumentBuilder(dictionary, profile).build_all()
    written = write_documents(docs, args.documents)
    by_kind: dict[str, int] = {}
    for doc in docs:
        by_kind[doc.kind.value] = by_kind.get(doc.kind.value, 0) + 1
    print(f"Wrote {written} documents -> {args.documents}  {by_kind}")

    if args.no_load:
        return

    # --- store ---------------------------------------------------------
    embedder = build_embedder(settings.embedding)
    if isinstance(embedder, HashingEmbedder) and settings.embedding.backend != "hashing":
        print("\nWARNING: fell back to the hashing embedder. Retrieval "
              "quality will be poor. Install sentence-transformers.")

    if args.backend == "memory":
        from nl2sql.vectorstore.memory import MemoryStore
        store = MemoryStore(embedder)
        store.upsert_documents(docs)
        _load_examples(settings, store, dictionary, docs)
        print("In-memory store built:", store.stats())
        print("(nothing persisted - use --backend pgvector to keep it)")
        return

    from nl2sql.vectorstore.pgvector import PgVectorStore
    store = PgVectorStore(settings.vector, embedder)
    store.create_schema()
    store.upsert_documents(docs)

    # Index the EXAMPLE library into the same store.
    #
    # This was missing, and the symptom was baffling: calibrate.py returned
    # a score of exactly 0.0000 for all twelve questions with the same top
    # hit every time. That is the baseline fallback firing on every
    # question, because example retrieval found nothing to retrieve.
    #
    # The API happened to work anyway - build_deps() calls
    # FewShotRetriever.index() at startup - which is why this went
    # unnoticed. But it meant every process start re-embedded the library,
    # and any script reading the store directly saw no examples at all.
    _index_examples(settings, store, embedder, dictionary, docs)

    # Vector index AFTER loading - see module docstring.
    store.create_vector_index()
    print("Loaded:", store.stats())


if __name__ == "__main__":
    main()