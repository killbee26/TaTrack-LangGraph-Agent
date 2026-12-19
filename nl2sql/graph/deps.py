"""
deps.py
=======
Everything a node needs that is NOT state.

Why these are not in the state model
------------------------------------
State gets checkpointed, so every field in it must be JSON-serialisable. A
loaded embedding model, a database engine, and an HTTP client are none of
those. Putting them in state would either fail at serialisation or, worse,
quietly serialise something useless and hand the next node a broken handle.

So state carries data and `Deps` carries capability. Nodes receive both, and
the split is enforced by the fact that `PipelineState` simply has no field
to put an engine in.

Construction cost
-----------------
Building this loads the dictionary, the embedding model, and the document
corpus - seconds on a warm cache, minutes on a cold one. It happens ONCE at
graph construction, not per request. An API serving many questions builds it
at startup and shares it; the objects it holds are read-only after
construction, so sharing is safe.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..config import Settings
from ..fewshot.library import ExampleLibrary
from ..fewshot.normalizer import Normalizer
from ..fewshot.retriever import FewShotRetriever
from ..generate.executor import SqlExecutor
from ..generate.llm import LLM, build_llm
from ..generate.validator import SqlValidator
from ..retrieval.linker import SchemaLinker
from ..schema.dictionary import DataDictionary, load_reference_schema
from ..models import DocKind
from ..vectorstore.base import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class Deps:
    """Live objects shared by every node."""

    settings: Settings
    dictionary: DataDictionary
    store: VectorStore
    linker: SchemaLinker
    normalizer: Normalizer
    llm: LLM
    validator: SqlValidator
    few_shot: Optional[FewShotRetriever] = None
    executor: Optional[SqlExecutor] = None

    @property
    def can_execute(self) -> bool:
        return self.executor is not None


def build_deps(settings: Optional[Settings] = None,
               store: Optional[VectorStore] = None,
               llm: Optional[LLM] = None,
               executor: Optional[SqlExecutor] = None,
               validate_schema: bool = True,
               ) -> Deps:
    """Construct the container.

    Every collaborator can be passed in, which is what makes the graph
    testable: a `ScriptedLLM` and a `MemoryStore` give a full end-to-end run
    with no server, no database, and no model download.

    A missing database URL is NOT an error. The executor stays None and the
    graph stops after validation - which is the right default for reviewing
    generated SQL before pointing it at real data.
    """
    settings = settings or Settings()

    dictionary = DataDictionary.load(settings.dictionary_glob)
    logger.info("Dictionary: %s", dictionary.stats())

    # Validate against the real schema at STARTUP, not only at index-build
    # time. Without this the service happily boots on a dictionary that
    # describes columns the database no longer has - it embeds them,
    # retrieves them, and puts them in the mini-DDL, which is exactly the
    # hallucination the reference file exists to prevent. Editing the YAML
    # and restarting without rebuilding is an easy way to reach that state.
    if validate_schema:
        reference = Path(settings.reference_schema)
        if reference.exists():
            physical = load_reference_schema(reference)
            report = dictionary.validate_against(physical)
            if not report.ok:
                raise ValueError(
                    f"The dictionary does not match {reference}:\n"
                    + report.render()
                    + "\n\nRegenerate the reference with "
                      "scripts/dump_schema.py if the database changed, or fix "
                      "the dictionary. Pass validate_schema=False only if you "
                      "know the reference is stale."
                )
            logger.info("Schema validation: %d warnings, %d tables ignored",
                        len(report.warnings), len(report.ignored))
            added = dictionary.apply_global_default_filters(physical)
            logger.info("Global default filters added to %d table(s)",
                        len(added))
        else:
            logger.warning(
                "No reference schema at %s - the dictionary is UNVALIDATED. "
                "Run scripts/dump_schema.py so column drift is caught at "
                "startup rather than surfacing as a wrong answer.",
                reference)

    # --- store ---------------------------------------------------------
    if store is None:
        from ..embeddings.base import build_embedder
        from ..vectorstore.pgvector import PgVectorStore
        store = PgVectorStore(settings.vector, build_embedder(settings.embedding))
        if store.count() == 0:
            raise RuntimeError(
                "The vector store is empty. Run scripts/build_index.py before "
                "starting the graph - an empty store retrieves nothing and "
                "every question would be answered against no schema at all.")

    linker = SchemaLinker(dictionary, store, settings.retrieval)

    # Value literals come from the STORE, which is the same corpus retrieval
    # searches. Reading them from artifacts/schema_documents.jsonl instead
    # would be a second copy with nothing keeping the two in sync - rebuild
    # the index without rewriting the file and the normaliser starts masking
    # literals that retrieval still treats as schema-anchored, with no error
    # anywhere. One source of truth is worth the extra query.
    value_docs = store.documents_of_kind(DocKind.VALUE.value)
    if not value_docs:
        logger.warning(
            "The store holds no value documents, so literals like 'Hired' "
            "cannot be matched and will be masked as user input. Run "
            "scripts/profile_db.py then scripts/build_index.py.")
    normalizer = Normalizer(dictionary, value_docs)

    # --- few-shot ------------------------------------------------------
    few_shot: Optional[FewShotRetriever] = None
    library_paths = list(Path().glob(settings.fewshot.library_glob))
    if library_paths:
        library = ExampleLibrary.load(settings.fewshot.library_glob)
        report = library.validate_against(dictionary, normalizer)
        if not report.ok:
            raise ValueError("Example library failed validation:\n"
                             + report.render())
        if report.warnings:
            logger.info("Example library loaded with %d warning(s)",
                        len(report.warnings))
        few_shot = FewShotRetriever(library, normalizer, store,
                                    settings.fewshot, settings.embedding)
        few_shot.index()
        logger.info("Few-shot library: %s", library.stats())
    else:
        logger.warning("No examples matched %s - the model will work from "
                       "schema alone.", settings.fewshot.library_glob)

    # --- execution -----------------------------------------------------
    if executor is None and settings.database.url:
        from sqlalchemy import create_engine
        engine = create_engine(settings.database.url,
                               pool_pre_ping=settings.database.pool_pre_ping)
        executor = SqlExecutor(engine, settings.database)
    elif executor is None:
        logger.info("No database URL configured - the graph will validate "
                    "but not execute.")

    return Deps(
        settings=settings,
        dictionary=dictionary,
        store=store,
        linker=linker,
        normalizer=normalizer,
        llm=llm or build_llm(settings.llm),
        validator=SqlValidator(dictionary, dialect=dictionary.dialect),
        few_shot=few_shot,
        executor=executor,
    )