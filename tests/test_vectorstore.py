"""
test_vectorstore.py
===================
Two suites.

The MemoryStore tests always run and cover the contract both backends must
honour: filters before ranking, RRF fusion, upsert semantics.

The PgVectorStore tests run only when a Postgres is reachable. They are
SKIPPED with a reason rather than silently passing, because a test that
quietly does nothing is worse than no test - it reads as coverage.

To run them:

    createdb nl2sql_test
    psql -d nl2sql_test -c 'CREATE EXTENSION IF NOT EXISTS vector'
    NL2SQL_TEST_PG_DSN=postgresql://localhost/nl2sql_test pytest tests/

Both backends are checked against the SAME corpus and the same query in
`test_backends_agree_on_ordering`, because the whole point of the shared
interface is that eval numbers measured on one transfer to the other. If
they diverge, the tuned constants in config.py stop meaning anything.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.config import EmbeddingSettings, VectorStoreSettings
from nl2sql.embeddings.base import HashingEmbedder
from nl2sql.models import DocKind, SchemaDoc
from nl2sql.vectorstore.base import fuse_rrf
from nl2sql.vectorstore.memory import MemoryStore, tokenize

TEST_DSN = os.getenv("NL2SQL_TEST_PG_DSN")
requires_postgres = pytest.mark.skipif(
    not TEST_DSN,
    reason="set NL2SQL_TEST_PG_DSN to run pgvector integration tests",
)


def _docs() -> list[SchemaDoc]:
    return [
        SchemaDoc(id="table::candidates", kind=DocKind.TABLE,
                  text="Table: candidates. The master record for every person.",
                  table="candidates", entity="candidate",
                  keywords=["people", "contacts"]),
        SchemaDoc(id="table::projects", kind=DocKind.TABLE,
                  text="Table: projects. Job openings and internal searches.",
                  table="projects", entity="job",
                  keywords=["searches", "postings"]),
        SchemaDoc(id="column::candidates.in_city", kind=DocKind.COLUMN,
                  text="Column: in_city. The city the candidate lives in.",
                  table="candidates", column="in_city", entity="candidate",
                  keywords=["location", "city"]),
        SchemaDoc(id="column::skill_wise_experience.experience",
                  kind=DocKind.COLUMN,
                  text="Column: experience. Years of experience in one skill.",
                  table="skill_wise_experience", column="experience",
                  entity="candidate", keywords=["years", "duration"]),
        SchemaDoc(id="value::candidate_statuses.name::Hired",
                  kind=DocKind.VALUE,
                  text="Value: 'Hired'. A pipeline stage.",
                  table="candidate_statuses", column="name",
                  entity="job", value="Hired", keywords=["hired"]),
    ]


@pytest.fixture
def store() -> MemoryStore:
    memory = MemoryStore(HashingEmbedder(EmbeddingSettings()))
    memory.upsert_documents(_docs())
    return memory


# --- tokenisation ----------------------------------------------------------

def test_tokenizer_preserves_technology_names():
    """Stemming or naive splitting destroys these, and exact identifier
    matching is the reason the lexical side exists at all."""
    tokens = tokenize("C++ and C# and node.js and Objective-C")
    # The identifiers survive intact rather than being split on punctuation.
    assert "c++" in tokens and "c#" in tokens and "node.js" in tokens
    # Hyphens DO split - 'objective-c' becomes two tokens. Acceptable: the
    # dense side carries that one, and widening the pattern to keep hyphens
    # would glue ordinary hyphenated prose into single tokens.
    assert "objective" in tokens


def test_tokenizer_lowercases():
    assert tokenize("Java JAVA java") == ["java", "java", "java"]


# --- fusion ----------------------------------------------------------------

def test_rrf_rewards_agreement():
    """A document ranked first by both modalities must beat one ranked first
    by only one."""
    fused = fuse_rrf(["a", "b"], ["a", "c"])
    assert fused["a"] > fused["b"]
    assert fused["a"] > fused["c"]


def test_rrf_absent_from_one_side_is_not_penalised():
    fused = fuse_rrf(["a"], ["b"])
    assert fused["a"] == pytest.approx(fused["b"])


def test_rrf_weight_scales_lexical_contribution():
    balanced = fuse_rrf(["x"], ["y"], lexical_weight=1.0)
    muted = fuse_rrf(["x"], ["y"], lexical_weight=0.5)
    assert muted["y"] < balanced["y"]
    assert muted["x"] == balanced["x"]


# --- memory store ----------------------------------------------------------

def test_indexes_and_counts(store):
    assert store.count() == 5
    assert store.stats()["by_kind"] == {"table": 2, "column": 2, "value": 1}


def test_search_returns_hits_with_provenance(store):
    hits = store.search("candidates city", top_k=3)
    assert hits
    assert any(h.dense_rank for h in hits)
    assert all(h.doc is not None for h in hits)


def test_filter_by_kind_applies_before_ranking(store):
    hits = store.search("candidates", top_k=10, kinds=["table"])
    assert hits and all(h.doc.kind is DocKind.TABLE for h in hits)


def test_filter_by_table(store):
    hits = store.search("experience", top_k=10,
                        tables=["skill_wise_experience"])
    assert hits and all(h.doc.table == "skill_wise_experience" for h in hits)


def test_filter_by_entity(store):
    hits = store.search("anything", top_k=10, entities=["job"])
    assert all(h.doc.entity == "job" for h in hits)


def test_filter_matching_nothing_returns_empty(store):
    assert store.search("candidates", top_k=5, tables=["no_such_table"]) == []


def test_empty_query_returns_empty(store):
    assert store.search("", top_k=5) == []
    assert store.search("   ", top_k=5) == []


def test_top_k_is_respected(store):
    assert len(store.search("candidates city experience", top_k=2)) <= 2


def test_upsert_replaces_by_id(store):
    changed = SchemaDoc(id="table::candidates", kind=DocKind.TABLE,
                        text="Table: candidates. COMPLETELY REWRITTEN.",
                        table="candidates")
    store.upsert_documents([changed])
    assert store.count() == 5
    hit = next(h for h in store.search("rewritten", top_k=5)
               if h.doc_id == "table::candidates")
    assert "REWRITTEN" in hit.doc.text


def test_lexical_side_ignores_documents_sharing_no_term(store):
    """A zero BM25 score means no shared term. Ranking it anyway would give
    fusion credit for being least-bad."""
    hits = store.search("hired", top_k=5)
    lexical = [h for h in hits if h.lexical_rank is not None]
    assert all(h.lexical_score > 0 for h in lexical)


def test_documents_are_embedded_with_the_document_method():
    """Embedding the corpus with embed_query would work silently on a
    symmetric model and break retrieval on an asymmetric one."""
    calls = {"documents": 0, "queries": 0}

    class Spy(HashingEmbedder):
        def embed_documents(self, texts):
            calls["documents"] += 1
            return super().embed_documents(texts)

        def embed_query(self, text, instruction=None):
            calls["queries"] += 1
            return super().embed_query(text, instruction)

    memory = MemoryStore(Spy(EmbeddingSettings()))
    memory.upsert_documents(_docs())
    assert calls == {"documents": 1, "queries": 0}
    memory.search("anything")
    assert calls["queries"] == 1


# --- pgvector integration --------------------------------------------------

@pytest.fixture
def pg_store():
    from nl2sql.vectorstore.pgvector import PgVectorStore

    settings = VectorStoreSettings(dsn=TEST_DSN, schema_name="nl2sql_test")
    store = PgVectorStore(settings, HashingEmbedder(EmbeddingSettings()),
                          collection="docs_test")
    store.drop()
    store.create_schema()
    yield store
    store.drop()


@requires_postgres
def test_pg_round_trip(pg_store):
    assert pg_store.upsert_documents(_docs()) == 5
    assert pg_store.count() == 5


@requires_postgres
def test_pg_search_and_filter(pg_store):
    pg_store.upsert_documents(_docs())
    hits = pg_store.search("candidates city", top_k=3)
    assert hits and all(h.doc is not None for h in hits)
    tables_only = pg_store.search("candidates", top_k=10, kinds=["table"])
    assert all(h.doc.kind is DocKind.TABLE for h in tables_only)


@requires_postgres
def test_pg_upsert_is_idempotent(pg_store):
    pg_store.upsert_documents(_docs())
    pg_store.upsert_documents(_docs())
    assert pg_store.count() == 5


@requires_postgres
def test_pg_hnsw_index_builds(pg_store):
    pg_store.upsert_documents(_docs())
    pg_store.create_vector_index()
    assert pg_store.search("candidates", top_k=2)


@requires_postgres
def test_backends_agree_on_ordering(pg_store):
    """The shared interface only means something if the two backends rank
    the same corpus the same way. If they diverge, eval numbers measured on
    MemoryStore stop predicting production behaviour."""
    docs = _docs()
    pg_store.upsert_documents(docs)
    memory = MemoryStore(HashingEmbedder(EmbeddingSettings()))
    memory.upsert_documents(docs)

    query = "candidates city"
    pg_top = [h.doc_id for h in pg_store.search(query, top_k=3)]
    memory_top = [h.doc_id for h in memory.search(query, top_k=3)]
    # Exact order can differ - Postgres full-text and BM25 are not the same
    # scorer - but the top result should agree on a clear query.
    assert pg_top[0] == memory_top[0], (pg_top, memory_top)


# --- single source of truth ------------------------------------------------

def test_documents_of_kind_filters(store):
    values = store.documents_of_kind("value")
    assert len(values) == 1 and values[0].value == "Hired"
    assert len(store.documents_of_kind("table")) == 2
    assert store.documents_of_kind("nope") == []


def test_normalizer_sources_literals_from_the_store(store):
    """The normaliser must read value literals from the SAME corpus
    retrieval searches. Reading a separate JSONL means two copies with
    nothing keeping them in sync - rebuild the index without rewriting the
    file and the normaliser masks literals retrieval treats as anchored."""
    from nl2sql.fewshot.normalizer import Normalizer
    from nl2sql.schema.dictionary import DataDictionary

    dictionary = DataDictionary.load("context/data_dictionary.*.yaml")
    normalizer = Normalizer(dictionary, store.documents_of_kind("value"))
    assert "hired" in normalizer.schema_literals
    # And it survives a round trip through masking.
    assert "Hired" in normalizer.normalize("count of Hired candidates").text


@requires_postgres
def test_pg_documents_of_kind(pg_store):
    pg_store.upsert_documents(_docs())
    values = pg_store.documents_of_kind("value")
    assert len(values) == 1 and values[0].value == "Hired"