"""
retriever.py
============
Retrieves examples for a question and formats them for the prompt.

    normalize -> search -> filter by table overlap -> threshold -> format

Table overlap
-------------
Examples sharing at least one table with the schema linker's output are
preferred; others are only used to backfill. On a small library, lexical
overlap between unrelated questions is high, and this filter is most of the
precision.

The overlap check happens in Python rather than in the store because an
example touches SEVERAL tables while the store's filter column holds one.
At library sizes measured in tens, filtering after retrieval costs nothing.

Threshold and fallback
----------------------
Below the similarity cutoff we fall back to a configured baseline set,
because a bad example actively misleads: the model copies its shape.
Generic-but-correct beats specific-but-wrong.

The threshold is a CALIBRATED value, not a principle. The plan this was
built from specified cosine >= 0.82, which is a hosted-embedding number;
RRF-fused scores over a 15-example corpus land around 0.02-0.04, so 0.82
would never fire. Run `scripts/calibrate.py` after changing the embedder and
set it from the distribution you actually observe.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from ..config import EmbeddingSettings, FewShotSettings
from ..models import DocKind, Example, ExampleHit, FewShotBlock
from ..vectorstore.base import VectorStore
from .library import ExampleLibrary
from .normalizer import Normalizer

logger = logging.getLogger(__name__)

#: Header telling the model these are examples, not the task. Without an
#: explicit signal a model will sometimes answer the last example instead of
#: the question, and the conventions listed here are the ones that were
#: learned from real wrong answers.
PROMPT_HEADER = (
    "Here are examples of well-formed queries against this schema. Follow "
    "the same conventions - explicit SELECT lists, LOWER() on text "
    "comparisons, CAST on stored-as-text numerics, COUNT(DISTINCT id) when "
    "counting people, deleted_at IS NULL. Do not copy literals from an "
    "example; substitute the user's values."
)


class FewShotRetriever:
    """Example retrieval and prompt-block assembly."""

    def __init__(self, library: ExampleLibrary, normalizer: Normalizer,
                 store: VectorStore,
                 settings: Optional[FewShotSettings] = None,
                 embedding: Optional[EmbeddingSettings] = None):
        self.library = library
        self.normalizer = normalizer
        self.store = store
        self.settings = settings or FewShotSettings()
        self.embedding = embedding or EmbeddingSettings()
        self._by_id = {e.id: e for e in library.examples}

    # ------------------------------------------------------------------

    def index(self) -> int:
        """Embed the library into the store."""
        docs = self.library.to_documents(self.normalizer)
        return self.store.upsert_documents(docs)

    # ------------------------------------------------------------------

    def retrieve(self, question: str,
                 linked_tables: Optional[Sequence[str]] = None,
                 top_k: Optional[int] = None,
                 threshold: Optional[float] = None) -> list[ExampleHit]:
        top_k = top_k if top_k is not None else self.settings.top_k
        threshold = (threshold if threshold is not None
                     else self.settings.threshold)
        if top_k <= 0 or not question.strip():
            return []

        normalized = self.normalizer.normalize(question).text
        if not normalized:
            return []

        # Search the normalised form, with the example-specific instruction:
        # the task is "find a similar question", not "find schema".
        raw = self.store.search(
            normalized,
            top_k=max(top_k * 4, 20),
            kinds=[DocKind.EXAMPLE.value],
            instruction=self.embedding.example_query_instruction,
        )

        hits: list[ExampleHit] = []
        for hit in raw:
            example = self._example_from(hit)
            if example is not None:
                hits.append(ExampleHit(
                    example=example,
                    score=hit.score,
                    dense_score=hit.dense_score or 0.0,
                    lexical_score=hit.lexical_score or 0.0,
                ))

        wanted = set(linked_tables or [])
        if wanted:
            preferred = [h for h in hits if set(h.example.tables) & wanted]
            others = [h for h in hits if not set(h.example.tables) & wanted]
        else:
            preferred, others = hits, []

        above = [h for h in preferred if h.score >= threshold]
        if len(above) >= self.settings.fallback_min_examples:
            return above[:top_k]

        # Backfill: baselines first, then anything preferred, then the rest.
        chosen = list(above)
        seen = {h.example.id for h in chosen}
        baselines = [ExampleHit(example=self._by_id[i], score=0.0)
                     for i in self.settings.baseline_ids if i in self._by_id]
        for candidate in baselines + preferred + others:
            if len(chosen) >= top_k:
                break
            if candidate.example.id in seen:
                continue
            chosen.append(candidate)
            seen.add(candidate.example.id)
        return chosen

    def _example_from(self, hit) -> Optional[Example]:
        if hit.doc is None:
            return None
        payload = (hit.doc.metadata or {}).get("example")
        if payload:
            return Example.model_validate(payload)
        # Fall back to the in-memory library when the store round-tripped
        # without metadata.
        return self._by_id.get(hit.doc_id.removeprefix("example::"))

    # ------------------------------------------------------------------

    def build_block(self, question: str,
                    linked_tables: Optional[Sequence[str]] = None,
                    top_k: Optional[int] = None,
                    threshold: Optional[float] = None) -> FewShotBlock:
        effective = (threshold if threshold is not None
                     else self.settings.threshold)
        hits = self.retrieve(question, linked_tables, top_k, threshold)
        if not hits:
            return FewShotBlock(prompt_block="", hits=[], threshold=effective)

        blocks = [hit.example.render() for hit in hits]
        return FewShotBlock(
            prompt_block=PROMPT_HEADER + "\n\n" + "\n\n---\n\n".join(blocks),
            hits=hits,
            used_baseline=any(h.score < effective for h in hits),
            threshold=effective,
        )