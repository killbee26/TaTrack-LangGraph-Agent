"""
pgvector.py
===========
Postgres + pgvector store for schema documents and examples.

Postgres holds ONLY embeddings. MySQL remains the database questions are
answered against. The two never join; keeping them separate means an index
rebuild cannot touch business data, and the vector store can be dropped and
recreated freely.

Hybrid retrieval, server-side
-----------------------------
The previous implementation ran BM25 in Python via rank_bm25. Here the
lexical side is Postgres full-text search over a generated `tsvector`
column, fused with the vector side using Reciprocal Rank Fusion in a single
SQL statement.

Doing the fusion in SQL rather than Python is not about scale at 463
documents - it is about correctness. Two ranked lists computed in one
transaction against one snapshot cannot drift out of sync, and the fusion
logic lives next to the data it ranks rather than in a module that has to
re-read the corpus to stay current.

Lexical matching is NOT optional in this domain. Skill and company names are
proper nouns; dense embeddings blur Java against JavaScript and TCS against
TCS Ltd precisely where precision matters most. Full-text search carries the
exact-match signal that rescues those queries.

Schema
------
One table per collection, both with the same shape:

    id            text primary key
    kind          text            -- table | column | value | example
    table_name    text            -- filterable
    column_name   text
    entity        text
    payload       jsonb           -- the full SchemaDoc or Example
    content       text            -- what was embedded
    keywords      text            -- synonyms, sample values
    embedding     vector(N)
    tsv           tsvector generated from content + keywords

Filters (`kind`, `table_name`, `entity`) are applied BEFORE ranking, so a
column-only search does not have to outrank table documents to be seen.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from .. import observability as obs
from ..config import VectorStoreSettings
from ..embeddings.base import Embedder
from ..models import DocKind, Hit, SchemaDoc
from .base import RRF_K, VectorStore

logger = logging.getLogger(__name__)


_CREATE_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS {schema};

CREATE TABLE IF NOT EXISTS {schema}.{table} (
    id           text PRIMARY KEY,
    kind         text NOT NULL,
    table_name   text,
    column_name  text,
    entity       text,
    payload      jsonb NOT NULL,
    content      text NOT NULL,
    keywords     text NOT NULL DEFAULT '',
    embedding    vector({dim}) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (
                     to_tsvector('simple', coalesce(content, '') || ' ' ||
                                           coalesce(keywords, ''))
                 ) STORED
);

-- 'simple' rather than 'english' on purpose: we do NOT want stemming here.
-- English stemming would collapse 'skills' and 'skill' (helpful) but also
-- mangle identifiers and technology names, and it strips tokens like 'C'
-- from 'C#'. Exact identifier matching matters more than morphology.

CREATE INDEX IF NOT EXISTS {table}_tsv_idx
    ON {schema}.{table} USING GIN (tsv);
CREATE INDEX IF NOT EXISTS {table}_kind_idx
    ON {schema}.{table} (kind);
CREATE INDEX IF NOT EXISTS {table}_table_idx
    ON {schema}.{table} (table_name);
"""

_CREATE_HNSW = """
CREATE INDEX IF NOT EXISTS {table}_embedding_idx
    ON {schema}.{table} USING hnsw (embedding vector_cosine_ops)
    WITH (m = {m}, ef_construction = {efc});
"""

#: Hybrid search. Two CTEs rank independently, a FULL OUTER JOIN unions
#: them, and RRF combines. Documents absent from one side contribute nothing
#: from it rather than a penalty, which is the property that makes RRF
#: robust to the two scales being incomparable.
_SEARCH_SQL = """
WITH filtered AS (
    SELECT * FROM {schema}.{table}
    WHERE (%(kinds)s::text[]   IS NULL OR kind       = ANY(%(kinds)s))
      AND (%(tables)s::text[]  IS NULL OR table_name = ANY(%(tables)s))
      AND (%(entities)s::text[] IS NULL OR entity    = ANY(%(entities)s))
),
dense AS (
    SELECT id,
           1 - (embedding <=> %(query_vec)s::vector) AS score,
           ROW_NUMBER() OVER (ORDER BY embedding <=> %(query_vec)s::vector) AS rank
    FROM filtered
    ORDER BY embedding <=> %(query_vec)s::vector
    LIMIT %(candidates)s
),
lexical AS (
    SELECT id,
           ts_rank_cd(tsv, query) AS score,
           ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, query) DESC) AS rank
    FROM filtered, websearch_to_tsquery('simple', %(query_text)s) AS query
    WHERE tsv @@ query
    ORDER BY score DESC
    LIMIT %(candidates)s
)
SELECT f.id, f.payload,
       COALESCE(1.0 / (%(rrf_k)s + d.rank), 0.0)
     + COALESCE(%(bm25_weight)s / (%(rrf_k)s + l.rank), 0.0) AS fused,
       d.rank AS dense_rank, l.rank AS lexical_rank,
       d.score AS dense_score, l.score AS lexical_score
FROM filtered f
LEFT JOIN dense   d ON d.id = f.id
LEFT JOIN lexical l ON l.id = f.id
WHERE d.id IS NOT NULL OR l.id IS NOT NULL
ORDER BY fused DESC
LIMIT %(top_k)s;
"""


class PgVectorStore(VectorStore):
    """Hybrid dense + full-text store over one collection."""

    def __init__(self, settings: VectorStoreSettings, embedder: Embedder,
                 collection: Optional[str] = None):
        self.settings = settings
        self.embedder = embedder
        self.collection = collection or settings.schema_collection

    # ------------------------------------------------------------------

    @contextmanager
    def _connect(self):
        import psycopg2
        from pgvector.psycopg2 import register_vector

        connection = psycopg2.connect(self.settings.dsn)
        try:
            register_vector(connection)
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _fmt(self, template: str, **extra) -> str:
        return template.format(
            schema=self.settings.schema_name,
            table=self.collection,
            dim=self.embedder.dimension,
            **extra,
        )

    # ------------------------------------------------------------------
    # Schema management
    # ------------------------------------------------------------------

    def create_schema(self) -> None:
        """Create the table and its indexes. Safe to call repeatedly."""
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(self._fmt(_CREATE_SQL))
        logger.info("Created %s.%s (dim=%d)", self.settings.schema_name,
                    self.collection, self.embedder.dimension)

    def create_vector_index(self) -> None:
        """Build the HNSW index.

        Deliberately separate from `create_schema` and called AFTER loading.
        Building HNSW on an empty table then inserting is markedly slower
        than inserting then building, and on a small corpus the difference
        is the whole build time.
        """
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(self._fmt(
                    _CREATE_HNSW,
                    m=self.settings.hnsw_m,
                    efc=self.settings.hnsw_ef_construction,
                ))
        logger.info("Built HNSW index on %s", self.collection)

    def drop(self) -> None:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"DROP TABLE IF EXISTS "
                    f"{self.settings.schema_name}.{self.collection};"
                )

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def upsert_documents(self, docs: Sequence[SchemaDoc],
                         prune: bool = True,
                         batch_size: int = 128) -> int:
        """Embed and store. Existing ids are replaced.

        Documents are embedded with `embed_documents` - never `embed_query`.
        On an asymmetric model the two produce different spaces, and mixing
        them yields a store that returns plausible-looking nonsense.
        """
        if not docs:
            return 0
        from psycopg2.extras import execute_values

        texts = [doc.embedding_text() for doc in docs]
        logger.info("Embedding %d documents with %s", len(texts), self.embedder.name)
        vectors = self.embedder.embed_documents(texts)

        rows = []
        for doc, vector in zip(docs, vectors):
            rows.append((
                doc.id,
                doc.kind.value if isinstance(doc.kind, DocKind) else str(doc.kind),
                doc.table,
                doc.column,
                doc.entity,
                json.dumps(doc.model_dump(mode="json")),
                doc.text,
                " ".join(doc.keywords),
                vector.tolist(),
            ))

        sql = (
            f"INSERT INTO {self.settings.schema_name}.{self.collection} "
            "(id, kind, table_name, column_name, entity, payload, content, "
            " keywords, embedding) VALUES %s "
            "ON CONFLICT (id) DO UPDATE SET "
            "  kind = EXCLUDED.kind, table_name = EXCLUDED.table_name, "
            "  column_name = EXCLUDED.column_name, entity = EXCLUDED.entity, "
            "  payload = EXCLUDED.payload, content = EXCLUDED.content, "
            "  keywords = EXCLUDED.keywords, embedding = EXCLUDED.embedding"
        )
        kinds = sorted({row[1] for row in rows})
        ids = [row[0] for row in rows]

        with self._connect() as connection:
            with connection.cursor() as cursor:
                execute_values(cursor, sql, rows, page_size=batch_size)

                if prune:
                    # Delete documents of the same KINDS that are no longer
                    # produced. Scoped by kind so rebuilding the schema does
                    # not wipe the example library sharing this collection.
                    cursor.execute(
                        f"DELETE FROM "
                        f"{self.settings.schema_name}.{self.collection} "
                        "WHERE kind = ANY(%(kinds)s) "
                        "AND NOT (id = ANY(%(ids)s))",
                        {"kinds": kinds, "ids": ids})
                    removed = cursor.rowcount or 0
                    if removed:
                        logger.info(
                            "Pruned %d stale document(s) of kind(s) %s - they "
                            "were in the store but are no longer produced by "
                            "the dictionary.", removed, ", ".join(kinds))

        logger.info("Upserted %d rows into %s", len(rows), self.collection)
        return len(rows)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 20,
               kinds: Optional[Sequence[str]] = None,
               tables: Optional[Sequence[str]] = None,
               entities: Optional[Sequence[str]] = None,
               instruction: Optional[str] = None,
               rrf_k: int = RRF_K,
               bm25_weight: float = 1.0,
               candidates: Optional[int] = None) -> list[Hit]:
        """Hybrid search with metadata filters applied before ranking."""
        if not query or not query.strip():
            return []

        with obs.span("store.search", collection=self.collection,
                      kinds=",".join(kinds) if kinds else "all",
                      top_k=top_k) as sp:
            return self._search(query, top_k, kinds, tables, entities,
                                instruction, rrf_k, bm25_weight, candidates, sp)

    def _search(self, query, top_k, kinds, tables, entities, instruction,
                rrf_k, bm25_weight, candidates, sp=None) -> list[Hit]:
        # Embedding is a separate span: it is the one part of retrieval
        # that costs real time (~200ms on CPU) and it is easy to mistake
        # for database latency when the two are measured together.
        with obs.span("embed.query"):
            vector = self.embedder.embed_query(query, instruction=instruction)
        params = {
            "query_vec": vector.tolist(),
            "query_text": query,
            "kinds": list(kinds) if kinds else None,
            "tables": list(tables) if tables else None,
            "entities": list(entities) if entities else None,
            "top_k": top_k,
            # Rank a wider pool than we return, so a document ranked poorly
            # by one modality can still be rescued by the other.
            "candidates": candidates or max(top_k * 5, 50),
            "rrf_k": rrf_k,
            "bm25_weight": bm25_weight,
        }

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"SET LOCAL hnsw.ef_search = {self.settings.hnsw_ef_search};"
                )
                cursor.execute(self._fmt(_SEARCH_SQL), params)
                fetched = cursor.fetchall()

        obs.set_attributes(sp, hits=len(fetched))

        hits: list[Hit] = []
        for row in fetched:
            doc_id, payload, fused, d_rank, l_rank, d_score, l_score = row
            hits.append(Hit(
                doc_id=doc_id,
                score=float(fused),
                dense_rank=int(d_rank) if d_rank is not None else None,
                lexical_rank=int(l_rank) if l_rank is not None else None,
                dense_score=float(d_score) if d_score is not None else None,
                lexical_score=float(l_score) if l_score is not None else None,
                doc=SchemaDoc.model_validate(payload),
            ))
        return hits

    # ------------------------------------------------------------------

    def documents_of_kind(self, kind: str) -> list[SchemaDoc]:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"SELECT payload FROM "
                    f"{self.settings.schema_name}.{self.collection} "
                    "WHERE kind = %(kind)s",
                    {"kind": kind})
                rows = cursor.fetchall()
        return [SchemaDoc.model_validate(row[0]) for row in rows]

    def count(self) -> int:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"SELECT COUNT(*) FROM "
                    f"{self.settings.schema_name}.{self.collection};"
                )
                return int(cursor.fetchone()[0])

    def stats(self) -> dict[str, Any]:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"SELECT kind, COUNT(*) FROM "
                    f"{self.settings.schema_name}.{self.collection} "
                    "GROUP BY kind ORDER BY 2 DESC;"
                )
                by_kind = {row[0]: int(row[1]) for row in cursor.fetchall()}
        return {
            "collection": self.collection,
            "embedder": self.embedder.name,
            "dimension": self.embedder.dimension,
            "total": sum(by_kind.values()),
            "by_kind": by_kind,
        }