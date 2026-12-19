"""
llm.py
======
Client for the LM Studio OpenAI-compatible endpoint, plus a scripted stub so
the suite runs with no server.

Model auto-discovery
--------------------
LM Studio's model string changes whenever a different GGUF is loaded, and
hardcoding it means the pipeline breaks silently on the next swap. The
client calls `GET /v1/models` on first use unless a name was supplied.

Two very different reasons a response stops early
-------------------------------------------------
`finish_reason == "length"` covers both, and confusing them costs an
afternoon:

  OUR CAP        the completion reached `max_tokens`. Raise it.
  CONTEXT FULL   the SERVER's n_ctx filled. Raising `max_tokens` does
                 nothing whatsoever; the model must be reloaded with a
                 larger context, or the prompt shortened.

The tell is arithmetic: a run reporting prompt 3486 + completion 610 with a
5000-token cap has hit a 4096 context window, not the cap. This client does
that subtraction and says which one happened, because the original error
message blamed the cap and sent me raising a limit that was never the
constraint.

Reasoning preambles
-------------------
Models differ in how they mark deliberation - Qwen and DeepSeek emit
`<think>` blocks, Gemma writes plain prose with no marker at all. Tagged
blocks are stripped because they frequently contain DRAFT SQL, and
validating the model's discarded first attempt instead of its answer is a
confusing way to fail. Untagged prose is handled by the fence and SELECT
searches, which simply find nothing in it.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Iterator, Optional

from .. import observability as obs
from ..config import LLMSettings

logger = logging.getLogger(__name__)


class TruncatedCompletion(RuntimeError):
    """The model stopped because it ran out of room.

    Carries the partial text: usually reasoning prose, which is itself the
    evidence that the budget rather than the prompt is the problem.
    """

    def __init__(self, message: str, partial: str = "",
                 context_exhausted: bool = False):
        super().__init__(message)
        self.partial = partial
        self.context_exhausted = context_exhausted


class LLM(ABC):
    name: str = "abstract"

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        ...

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield completion text incrementally.

        Default implementation falls back to a single chunk from
        `complete()`, so any LLM implementation gets a working (if
        non-incremental) stream for free. Only `LMStudioClient` overrides
        this with real token-by-token output.
        """
        yield self.complete(system, user)


class LMStudioClient(LLM):
    """Minimal OpenAI-compatible chat client.

    urllib rather than the `openai` package: two HTTP calls do not justify a
    dependency whose breaking changes we would then have to track.
    """

    def __init__(self, settings: Optional[LLMSettings] = None):
        self.settings = settings or LLMSettings()
        self._model = self.settings.model

    @property
    def name(self) -> str:
        return f"lmstudio:{self._model or 'auto'}"

    # ------------------------------------------------------------------

    def discover_model(self) -> str:
        if self._model:
            return self._model
        url = f"{self.settings.base_url.rstrip('/')}/models"
        try:
            with urllib.request.urlopen(url,
                                        timeout=self.settings.timeout_s) as response:
                payload = json.loads(response.read())
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach LM Studio at {url}. Is the server running "
                f"with a model loaded? Underlying error: {exc}") from exc

        models = payload.get("data") or []
        if not models:
            raise RuntimeError(
                f"LM Studio at {self.settings.base_url} reports no loaded "
                "models. Load one in the UI first.")
        self._model = models[0]["id"]
        logger.info("Discovered LM Studio model: %s", self._model)
        return self._model

    def complete(self, system: str, user: str) -> str:
        with obs.span("llm.complete", **obs.prompt_attr(system, user)) as sp:
            return self._complete(system, user, sp)

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield completion text as it arrives, via SSE from LM Studio.

        Used for summarisation, where the point of streaming is perceived
        latency on a call the user is actively watching - unlike SQL
        generation, whose output is unusable until the whole statement
        exists, a natural-language summary is readable as it forms.

        Deliberately NOT wired into the repair loop or `complete()`: the
        validator needs the full SQL text before it can check anything, so
        streaming that path would add complexity for no visible benefit.
        """
        with obs.span("llm.stream", **obs.prompt_attr(system, user)) as sp:
            yield from self._stream(system, user, sp)

    def _stream(self, system: str, user: str, sp: Any = None) -> Iterator[str]:
        model = self.discover_model()
        body = json.dumps({
            "model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "stream": True,
        }).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = (
                f"Bearer {self.settings.api_key.get_secret_value()}")

        request = urllib.request.Request(
            f"{self.settings.base_url.rstrip('/')}/chat/completions",
            data=body, headers=headers, method="POST")

        completion_chars = 0
        finish_reason = None
        try:
            with urllib.request.urlopen(
                    request, timeout=self.settings.timeout_s) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[len("data:"):].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        # A malformed line should not kill an otherwise
                        # good stream - skip it and keep reading.
                        logger.debug("Unparseable stream chunk: %r", payload)
                        continue

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {}).get("content", "")
                    finish_reason = choices[0].get("finish_reason") or finish_reason
                    if delta:
                        completion_chars += len(delta)
                        yield delta
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"LM Studio returned HTTP {exc.code}: "
                               f"{detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach LM Studio at "
                               f"{self.settings.base_url}: {exc}") from exc

        obs.set_attributes(sp, model=model, completion_chars=completion_chars,
                           finish_reason=finish_reason)
        if finish_reason == "length":
            # Streaming truncation is reported after the fact, not raised -
            # the caller has already received and likely displayed the
            # partial text, and raising here would discard it. Whether that
            # is acceptable is the caller's call, made via the attribute
            # above and the summariser's own length check.
            logger.warning("Streamed completion hit finish_reason=length "
                           "(%d chars). It may be cut off mid-sentence.",
                           completion_chars)

    def _complete(self, system: str, user: str, sp: Any = None) -> str:
        model = self.discover_model()
        body = json.dumps({
            "model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "stream": False,
        }).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = (
                f"Bearer {self.settings.api_key.get_secret_value()}")

        request = urllib.request.Request(
            f"{self.settings.base_url.rstrip('/')}/chat/completions",
            data=body, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(request,
                                        timeout=self.settings.timeout_s) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"LM Studio returned HTTP {exc.code}: "
                               f"{detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach LM Studio at "
                               f"{self.settings.base_url}: {exc}") from exc

        choices = payload.get("choices") or []
        if not choices:
            raise RuntimeError(f"LM Studio returned no choices: {payload}")

        choice = choices[0]
        content = choice.get("message", {}).get("content", "") or ""

        usage = payload.get("usage") or {}
        obs.set_attributes(
            sp, model=model,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            finish_reason=choice.get("finish_reason"),
            # Chars rather than the text: a completion is SQL plus possibly
            # reasoning prose, and the SQL is already attached by the node
            # span under the send_sql control.
            completion_chars=len(content))

        if choice.get("finish_reason") == "length":
            raise self._truncation_error(payload, content)
        return content

    def _truncation_error(self, payload: dict,
                          content: str) -> TruncatedCompletion:
        usage = payload.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        detail = (f"prompt {prompt_tokens} + completion {completion_tokens} "
                  "tokens" if prompt_tokens is not None
                  else "token counts unavailable")

        # Within a few tokens of our cap means the cap bound; well short of
        # it means the server's context window did.
        hit_cap = (completion_tokens is not None
                   and completion_tokens >= self.settings.max_tokens - 8)

        if hit_cap:
            remedy = (f"The completion reached our own "
                      f"{self.settings.max_tokens}-token cap. Raise "
                      "NL2SQL_LLM_MAX_TOKENS.")
            exhausted = False
        else:
            total = ((prompt_tokens or 0) + (completion_tokens or 0)) or None
            remedy = (
                f"The completion stopped well short of our "
                f"{self.settings.max_tokens}-token cap"
                + (f", at {total} tokens total" if total else "")
                + ". That means the SERVER's context window filled, not our "
                "cap - raising max_tokens will not help. Reload the model in "
                "LM Studio with a larger context length (8192 or more), or "
                "shorten the prompt via NL2SQL_RETRIEVAL_MAX_TABLES and "
                "NL2SQL_FEWSHOT_TOP_K.")
            exhausted = True

        return TruncatedCompletion(f"Response was cut off ({detail}). {remedy}",
                                   partial=content, context_exhausted=exhausted)


class ScriptedLLM(LLM):
    """Returns pre-set completions in order. For tests and dry runs.

    Once the script runs out it repeats the last entry rather than raising,
    because that is what a stuck model looks like - and bounding that is the
    retry cap's job, not the stub's.
    """

    def __init__(self, responses: Optional[list[str]] = None,
                 raises: Optional[list[Optional[Exception]]] = None):
        self.responses = responses or []
        self.raises = raises or []
        self.calls: list[tuple[str, str]] = []
        self.name = "scripted"

    def complete(self, system: str, user: str) -> str:
        index = len(self.calls)
        self.calls.append((system, user))
        if index < len(self.raises) and self.raises[index] is not None:
            raise self.raises[index]
        if not self.responses:
            return ""
        return self.responses[min(index, len(self.responses) - 1)]

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield the scripted response word-by-word, so tests can assert on
        incremental behaviour (partial output, cancellation mid-stream)
        without a real server."""
        text = self.complete(system, user)
        if not text:
            return
        words = text.split(" ")
        for i, word in enumerate(words):
            yield word if i == len(words) - 1 else word + " "


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.I)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.I)


def extract_sql(completion: str) -> str:
    """Pull the SQL out of a model response.

    Handles the shapes seen in practice: a fenced block, a bare statement
    surrounded by prose, and either of those behind a `<think>` preamble.
    """
    if not completion:
        return ""

    text = _THINK.sub("", completion).strip()

    fences = _FENCE.findall(text)
    if fences:
        # Last fence wins: when a model explains and then restates, the
        # final block is the answer.
        return fences[-1].strip().rstrip(";").strip()

    # `\b(SELECT|WITH)\b` was the obvious pattern and it is wrong: "WITH"
    # case-insensitively matches the English word "with", which appears in
    # almost every prose response a model gives - "I'll help you with
    # that", "candidates with python". The result was a fake statement like
    # "with that. Let me think about the schema first." being extracted,
    # sent to the validator, rejected, and costing a full repair attempt.
    #
    # SELECT must be followed by whitespace and something. WITH must look
    # like a CTE - an identifier then AS - which prose never does.
    match = re.search(r"\bSELECT\s+\S|\bWITH\s+\w+\s+AS\s*\(",
                      text, re.I)
    if not match:
        return ""
    candidate = text[match.start():]
    semicolon = candidate.find(";")
    if semicolon != -1:
        candidate = candidate[:semicolon]
    return candidate.strip()


def build_llm(settings: Optional[LLMSettings] = None) -> LLM:
    return LMStudioClient(settings)