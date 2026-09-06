"""
base.py
=======
The interface both stores implement, so nothing downstream knows or cares
which one is behind it.

Why an interface at all when there is a real database
-----------------------------------------------------
The test suite. Every test in this project runs offline in under a second,
and that property is worth protecting: it is what makes the eval harness
cheap enough to run on every change, which is what caught three separate
wrong theories about retrieval scoring. A suite that needs Postgres running
gets run less often, and a suite that gets run less often stops catching
things.

So `MemoryStore` exists for tests and CI, `PgVectorStore` for real use, and
the linker is written against this interface. The important constraint is
that both must produce COMPARABLE scores - same RRF formula, same fusion
constant - or eval numbers measured on one will not transfer to the other,
and the tuned constants in `config.py` become meaningless.

Fusion
------
Reciprocal Rank Fusion with k=60. Each modality contributes 1/(k + rank);
a document absent from one side contributes nothing from it rather than
taking a penalty. That is what makes RRF robust when the two score scales
are incomparable - and cosine similarity against ts_rank_cd genuinely is.

One consequence worth knowing, because it caused a wrong turn: RRF scores
are structurally confined to a narrow band. With k=60 and two modalities
the maximum is 2/61 = 0.033 and anything ranked below ~20 is under 0.025.
Those differences are mostly noise, so thresholds expressed as a fraction
of the top score behave badly, and normalising the range AMPLIFIES the
noise. Rank order is the signal; magnitude mostly is not.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence

from ..models import Hit, SchemaDoc

#: Fusion constant from Cormack et al. Shared by every store so scores stay
#: comparable across backends.
RRF_K = 60


class VectorStore(ABC):
    """Hybrid dense + lexical retrieval over one collection."""

    @abstractmethod
    def create_schema(self) -> None:
        """Prepare storage. Idempotent."""

    @abstractmethod
    def upsert_documents(self, docs: Sequence[SchemaDoc]) -> int:
        """Embed and store, replacing any existing document with the same id.

        Implementations MUST embed with the embedder's document method, not
        its query method. On an asymmetric model the two produce different
        spaces, and mixing them yields a store that looks fine and retrieves
        nonsense.
        """

    @abstractmethod
    def search(self, query: str, top_k: int = 20,
               kinds: Optional[Sequence[str]] = None,
               tables: Optional[Sequence[str]] = None,
               entities: Optional[Sequence[str]] = None,
               instruction: Optional[str] = None,
               rrf_k: int = RRF_K,
               bm25_weight: float = 1.0) -> list[Hit]:
        """Fused search.

        Filters apply BEFORE ranking, not after. A column-only search should
        not have to outrank table documents to be seen - and post-filtering
        a top-k list silently returns fewer results than asked for.
        """

    @abstractmethod
    def documents_of_kind(self, kind: str) -> list[SchemaDoc]:
        """Every document of one kind, unranked.

        Exists so the normaliser can source its schema-anchored literals
        from the SAME corpus retrieval searches. Reading them from a
        separate JSONL file instead means two copies with nothing keeping
        them in sync: rebuild the index without rewriting the file and the
        normaliser masks literals retrieval treats as anchored, silently.
        """

    @abstractmethod
    def count(self) -> int:
        ...

    @abstractmethod
    def stats(self) -> dict:
        ...


def fuse_rrf(dense_ranked: Sequence[str], lexical_ranked: Sequence[str],
             rrf_k: int = RRF_K, lexical_weight: float = 1.0) -> dict[str, float]:
    """Reciprocal Rank Fusion over two ranked id lists.

    Extracted so both stores use exactly the same arithmetic. Duplicating
    this - once in Python and once in SQL - is how two backends drift into
    producing different orderings for the same corpus.
    """
    fused: dict[str, float] = {}
    for rank, doc_id in enumerate(dense_ranked, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    for rank, doc_id in enumerate(lexical_ranked, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + lexical_weight / (rrf_k + rank)
    return fused