"""
embeddings.py
=============
Embedding backends, with a distinction the previous implementation did not
make: QUERIES and DOCUMENTS are embedded differently.

Symmetric vs asymmetric
-----------------------
BGE-m3 is symmetric - the same encoder, no prompting, both sides. That is
fine when the two sides look alike, and this task is exactly the case where
they do not: a five-word colloquial question ("hired candidates across all
searches") against two hundred words of structured schema prose. Several of
the retrieval failures in this project traced to that register gap.

Qwen3-Embedding is trained for asymmetric retrieval. Documents are embedded
plainly; queries carry a one-line task instruction describing what is being
looked for. The instruction is a trained-for input, not a prompt hack, and
prefixing a model that was NOT trained for it makes things worse - which is
why `Settings` refuses that combination at construction.

The interface therefore has two methods, `embed_documents` and
`embed_query`, and callers must use the right one. A store that embeds its
corpus with `embed_query` will appear to work and quietly retrieve badly.

Normalisation
-------------
All backends return L2-normalised float32. That lets pgvector's cosine
operator and a plain dot product agree, and keeps score ranges comparable
across backends.
"""

from __future__ import annotations

import hashlib
import logging
import re
from abc import ABC, abstractmethod
from typing import Optional, Sequence

import numpy as np

from ..config import EmbeddingSettings

logger = logging.getLogger(__name__)


class Embedder(ABC):
    """Two-sided embedding interface."""

    name: str = "abstract"
    dimension: int = 0

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed corpus text. No instruction prefix, ever."""

    @abstractmethod
    def embed_query(self, text: str, instruction: Optional[str] = None) -> np.ndarray:
        """Embed one question. May carry a task instruction."""

    @staticmethod
    def _l2(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Qwen3-Embedding
# ---------------------------------------------------------------------------

class Qwen3Embedder(Embedder):
    """Qwen/Qwen3-Embedding-* via sentence-transformers.

    The 0.6B variant is 1024-dimensional, the same as BGE-m3, which means
    swapping between them needs no pgvector migration. That is worth
    preserving if you experiment.

    Instruction format follows the model card: queries are wrapped as

        Instruct: {task}\\nQuery: {text}

    and documents are passed through untouched. Getting this backwards - or
    applying the wrapper to both sides - collapses the asymmetry the model
    was trained to exploit.
    """

    def __init__(self, settings: EmbeddingSettings):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for the qwen3 backend:\n"
                "  pip install 'sentence-transformers>=3.0'"
            ) from exc

        self.settings = settings
        self.name = f"qwen3:{settings.model_name}"
        device = settings.device or _auto_device()
        logger.info("Loading %s on %s", settings.model_name, device)
        self._model = SentenceTransformer(settings.model_name, device=device)

        # Prefer the current API name, fall back for older versions rather
        # than emitting a FutureWarning on every run.
        getter = (getattr(self._model, "get_embedding_dimension", None)
                  or getattr(self._model, "get_sentence_embedding_dimension"))
        self.dimension = int(getter())

        # Cap the sequence window. Left at the model default of 32768,
        # sentence-transformers allocates attention for that length
        # regardless of actual input, and a batch of 16 becomes a multi-GB
        # allocation. See EmbeddingSettings.max_seq_length.
        model_default = getattr(self._model, "max_seq_length", None)
        if model_default and model_default > settings.max_seq_length:
            logger.info("Capping max_seq_length %d -> %d (documents here "
                        "reach ~600 tokens; the default allocates for %dx "
                        "that)", model_default, settings.max_seq_length,
                        model_default // settings.max_seq_length)
            self._model.max_seq_length = settings.max_seq_length
        self.max_seq_length = getattr(self._model, "max_seq_length",
                                      settings.max_seq_length)

        if self.dimension != settings.dimension:
            raise ValueError(
                f"{settings.model_name} produces {self.dimension}-dim vectors "
                f"but settings declare {settings.dimension}. The pgvector "
                f"column is created from the declared value, so fix "
                f"NL2SQL_EMBED_DIMENSION before building the index - a "
                f"mismatch fails at insert time, after the whole corpus has "
                f"been embedded."
            )

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        # Warn rather than silently truncate. The tail of a table document
        # holds its sample values and caveats, so losing it degrades
        # retrieval in a way that is invisible from the outside.
        limit = self.max_seq_length * 4  # ~4 chars per token
        over = sum(1 for text in texts if len(text) > limit)
        if over:
            longest = max(len(text) for text in texts)
            logger.warning(
                "%d document(s) exceed the %d-token window and will be "
                "truncated (longest is ~%d tokens). Raise "
                "NL2SQL_EMBED_MAX_SEQ_LENGTH - the end of a table document "
                "is where its sample values and caveats live.",
                over, self.max_seq_length, longest // 4)

        vectors = self._model.encode(
            list(texts),
            batch_size=self.settings.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 200,
        )
        return vectors.astype(np.float32, copy=False)

    def embed_query(self, text: str, instruction: Optional[str] = None) -> np.ndarray:
        task = instruction if instruction is not None else self.settings.query_instruction
        prompt = f"Instruct: {task}\nQuery: {text}" if task else text
        vector = self._model.encode(
            [prompt],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]
        return vector.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# BGE-m3 (symmetric)
# ---------------------------------------------------------------------------

class BGEM3Embedder(Embedder):
    """Kept so a switch back is one config change, and so results from the
    existing eval runs stay reproducible.

    `embed_query` ignores any instruction it is handed. That is not an
    oversight: BGE-m3 was not trained on instruction prefixes and adding one
    measurably hurts. Silently ignoring is safer than silently degrading.
    """

    def __init__(self, settings: EmbeddingSettings):
        from sentence_transformers import SentenceTransformer

        self.settings = settings
        self.name = "bge-m3"
        device = settings.device or _auto_device()
        self._model = SentenceTransformer("BAAI/bge-m3", device=device)
        getter = (getattr(self._model, "get_embedding_dimension", None)
                  or getattr(self._model, "get_sentence_embedding_dimension"))
        self.dimension = int(getter())

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._model.encode(
            list(texts), batch_size=self.settings.batch_size,
            normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=len(texts) > 200,
        ).astype(np.float32, copy=False)

    def embed_query(self, text: str, instruction: Optional[str] = None) -> np.ndarray:
        if instruction:
            logger.debug("Ignoring instruction prefix: BGE-m3 is symmetric.")
        return self._model.encode(
            [text], normalize_embeddings=True, convert_to_numpy=True,
        )[0].astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Hashing stub
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9+#.]+")


class HashingEmbedder(Embedder):
    """Deterministic, dependency-free, and bad at retrieval - on purpose.

    Exists so the test suite, CI, and a fresh clone all work without a 1GB
    download or a GPU. The code paths are identical, so wiring bugs surface
    here; only ranking quality differs. Every test in this project runs on
    it, which is why the suite finishes in under a second.
    """

    def __init__(self, settings: Optional[EmbeddingSettings] = None,
                 dimension: int = 1024):
        self.name = "hashing"
        self.dimension = settings.dimension if settings else dimension

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in _TOKEN.findall((text or "").lower()):
                digest = hashlib.blake2s(token.encode(), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dimension
                out[row, bucket] += 1.0 if digest[4] & 1 else -1.0
        return self._l2(out)

    def embed_query(self, text: str, instruction: Optional[str] = None) -> np.ndarray:
        # Instruction deliberately dropped - it would add tokens that appear
        # in no document and dilute the signal.
        return self.embed_documents([text])[0]


# ---------------------------------------------------------------------------

def _auto_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def build_embedder(settings: EmbeddingSettings) -> Embedder:
    """Construct the configured backend, falling back to hashing with a loud
    warning when the model libraries are absent."""
    backend = settings.backend
    try:
        if backend == "qwen3":
            return Qwen3Embedder(settings)
        if backend == "bge-m3":
            return BGEM3Embedder(settings)
    except ImportError as exc:
        logger.warning(
            "Backend %r unavailable (%s); falling back to hashing. Retrieval "
            "quality will be poor - install sentence-transformers for real "
            "embeddings.", backend, exc,
        )
        return HashingEmbedder(settings)
    return HashingEmbedder(settings)