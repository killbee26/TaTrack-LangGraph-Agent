"""
memory.py
=========
In-process store. Same interface and same fusion arithmetic as the pgvector
backend, so results are comparable and the eval numbers transfer.

Purpose
-------
Tests and CI. The whole suite runs offline in about a second, which is what
makes the eval harness cheap enough to run on every change - and running it
on every change is what caught three separate wrong theories about how
retrieval scoring should work. A suite requiring a database gets run less,
and a suite run less catches less.

Also useful for a first pass on a new machine: build the corpus, check the
counts, sanity-check a few questions, all before setting up Postgres.

BM25 implemented here rather than imported
------------------------------------------
`rank_bm25` was a dependency in v1 and is dropped in v2, because the real
store now does lexical matching in Postgres. Keeping the package just for
the test double would mean a production dependency that production does not
use. The implementation below is the standard Okapi formula and fits in
thirty lines.

Tokenisation keeps `+`, `#`, and `.` so `C++`, `C#`, and `node.js` survive
as single tokens, and does NOT stem. Stemming would collapse skills/skill
(mildly helpful) while mangling identifiers and stripping the `C` from `C#`
(actively harmful). Exact identifier matching is the whole reason the
lexical side exists in this domain - dense embeddings blur Java against
JavaScript precisely where precision matters.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict
from typing import Optional, Sequence

import numpy as np

from ..embeddings.base import Embedder
from ..models import Hit, SchemaDoc
from .base import RRF_K, VectorStore, fuse_rrf

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9+#.]+")

#: Okapi BM25 parameters. Standard values; the corpus is too small and too
#: uniform in length for tuning them to matter.
_BM25_K1 = 1.5
_BM25_B = 0.75


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


class _BM25:
    """Okapi BM25 over a fixed corpus."""

    def __init__(self, corpus: Sequence[Sequence[str]]):
        self.corpus = [list(doc) for doc in corpus]
        self.doc_count = len(self.corpus)
        self.doc_lengths = [len(doc) for doc in self.corpus]
        self.avg_length = (sum(self.doc_lengths) / self.doc_count
                           if self.doc_count else 0.0)
        self.term_frequencies = [Counter(doc) for doc in self.corpus]

        document_frequency: dict[str, int] = defaultdict(int)
        for frequencies in self.term_frequencies:
            for term in frequencies:
                document_frequency[term] += 1

        # Standard BM25 IDF with the +0.5 smoothing, floored at a small
        # positive value. Without the floor, a term appearing in more than
        # half the corpus gets NEGATIVE idf and actively penalises documents
        # containing it - which for a schema corpus means common words like
        # "candidate" would push the candidates table DOWN.
        self.idf: dict[str, float] = {}
        for term, frequency in document_frequency.items():
            value = math.log(
                (self.doc_count - frequency + 0.5) / (frequency + 0.5) + 1.0)
            self.idf[term] = max(value, 1e-6)

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        out = np.zeros(self.doc_count, dtype=np.float32)
        if not self.doc_count or not self.avg_length:
            return out
        for index, frequencies in enumerate(self.term_frequencies):
            length = self.doc_lengths[index]
            total = 0.0
            for term in query_tokens:
                frequency = frequencies.get(term)
                if not frequency:
                    continue
                denominator = frequency + _BM25_K1 * (
                    1 - _BM25_B + _BM25_B * length / self.avg_length)
                total += self.idf.get(term, 0.0) * frequency * (_BM25_K1 + 1) / denominator
            out[index] = total
        return out


class MemoryStore(VectorStore):
    """Dense + BM25 over an in-process corpus."""

    def __init__(self, embedder: Embedder, collection: str = "memory"):
        self.embedder = embedder
        self.collection = collection
        self.docs: list[SchemaDoc] = []
        self._vectors: Optional[np.ndarray] = None
        self._bm25: Optional[_BM25] = None
        self._index_of: dict[str, int] = {}

    # ------------------------------------------------------------------

    def create_schema(self) -> None:
        """No-op. Present so callers can treat both stores identically."""
        return None

    def upsert_documents(self, docs: Sequence[SchemaDoc]) -> int:
        """Replace the corpus.

        Deliberately a full rebuild rather than an incremental update:
        schema drift should trigger a complete rebuild so retrieval always
        reflects current dictionary state, and at this corpus size the
        rebuild costs less than reasoning about staleness.
        """
        by_id = {doc.id: doc for doc in self.docs}
        by_id.update({doc.id: doc for doc in docs})
        self.docs = list(by_id.values())

        if not self.docs:
            self._vectors = np.zeros((0, self.embedder.dimension), dtype=np.float32)
            self._bm25 = _BM25([])
            self._index_of = {}
            return 0

        texts = [doc.embedding_text() for doc in self.docs]
        # Document method, never the query method - see base.py.
        self._vectors = self.embedder.embed_documents(texts)

        corpus = [tokenize(text) + tokenize(" ".join(doc.keywords))
                  for text, doc in zip(texts, self.docs)]
        self._bm25 = _BM25(corpus)
        self._index_of = {doc.id: i for i, doc in enumerate(self.docs)}
        return len(self.docs)

    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 20,
               kinds: Optional[Sequence[str]] = None,
               tables: Optional[Sequence[str]] = None,
               entities: Optional[Sequence[str]] = None,
               instruction: Optional[str] = None,
               rrf_k: int = RRF_K,
               bm25_weight: float = 1.0) -> list[Hit]:
        if not self.docs or self._vectors is None or self._bm25 is None:
            return []
        if not query or not query.strip():
            return []

        candidates = self._filter(kinds, tables, entities)
        if not candidates:
            return []
        candidate_set = set(candidates)

        query_vector = self.embedder.embed_query(query, instruction=instruction)
        dense_scores = self._vectors @ query_vector
        lexical_scores = self._bm25.scores(tokenize(query))

        dense_ranked = self._rank(candidate_set, dense_scores)
        # A zero BM25 score means the document shares no query term. Ranking
        # it anyway would give it fusion credit for being least-bad, so those
        # are dropped from the lexical list entirely.
        lexical_ranked = self._rank(candidate_set, lexical_scores,
                                    minimum=1e-9)

        fused = fuse_rrf(
            [self.docs[i].id for i in dense_ranked],
            [self.docs[i].id for i in lexical_ranked],
            rrf_k=rrf_k, lexical_weight=bm25_weight,
        )
        dense_rank_of = {self.docs[i].id: r
                         for r, i in enumerate(dense_ranked, start=1)}
        lexical_rank_of = {self.docs[i].id: r
                           for r, i in enumerate(lexical_ranked, start=1)}

        ordered = sorted(fused.items(), key=lambda item: -item[1])[:top_k]
        hits: list[Hit] = []
        for doc_id, score in ordered:
            index = self._index_of[doc_id]
            hits.append(Hit(
                doc_id=doc_id,
                score=float(score),
                dense_rank=dense_rank_of.get(doc_id),
                lexical_rank=lexical_rank_of.get(doc_id),
                dense_score=float(dense_scores[index]),
                lexical_score=float(lexical_scores[index]),
                doc=self.docs[index],
            ))
        return hits

    # ------------------------------------------------------------------

    def _filter(self, kinds, tables, entities) -> list[int]:
        if not (kinds or tables or entities):
            return list(range(len(self.docs)))
        kind_set = {str(k) for k in kinds} if kinds else None
        table_set = set(tables) if tables else None
        entity_set = set(entities) if entities else None

        keep = []
        for index, doc in enumerate(self.docs):
            if kind_set and doc.kind.value not in kind_set:
                continue
            if table_set and doc.table not in table_set:
                continue
            if entity_set and doc.entity not in entity_set:
                continue
            keep.append(index)
        return keep

    @staticmethod
    def _rank(candidates: set[int], scores: np.ndarray,
              minimum: Optional[float] = None) -> list[int]:
        order = np.argsort(-scores)
        ranked = []
        for index in order:
            index = int(index)
            if index not in candidates:
                continue
            if minimum is not None and scores[index] < minimum:
                continue
            ranked.append(index)
        return ranked

    # ------------------------------------------------------------------

    def documents_of_kind(self, kind: str) -> list[SchemaDoc]:
        return [doc for doc in self.docs if doc.kind.value == kind]

    def count(self) -> int:
        return len(self.docs)

    def stats(self) -> dict:
        by_kind: dict[str, int] = defaultdict(int)
        for doc in self.docs:
            by_kind[doc.kind.value] += 1
        return {
            "collection": self.collection,
            "embedder": self.embedder.name,
            "dimension": self.embedder.dimension,
            "total": len(self.docs),
            "by_kind": dict(by_kind),
        }