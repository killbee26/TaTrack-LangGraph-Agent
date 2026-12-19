"""
test_api.py
===========
Tests for the HTTP surface, offline via a scripted model and an in-memory
store.

The contract worth pinning: a PIPELINE failure is a 200 carrying a
diagnosis, while a genuine bug is a 500. Returning 500 for a hallucinated
column would discard the error message and read as an outage.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nl2sql.api as api
from nl2sql.config import (EmbeddingSettings, FewShotSettings, LLMSettings,
                           Settings)
from nl2sql.embeddings.base import HashingEmbedder
from nl2sql.generate.llm import ScriptedLLM
from nl2sql.graph.build import build_graph
from nl2sql.graph.deps import build_deps
from nl2sql.schema.dictionary import DataDictionary
from nl2sql.schema.documents import DocumentBuilder
from nl2sql.vectorstore.memory import MemoryStore

GOOD = "```sql\nSELECT c.id FROM candidates c WHERE c.deleted_at IS NULL\n```"
DELETE = "```sql\nDELETE FROM candidates\n```"


def _wire(responses, checkpointing=False):
    """Populate the module runtime directly, standing in for lifespan."""
    settings = Settings(
        embedding=EmbeddingSettings(backend="hashing", query_instruction=""),
        fewshot=FewShotSettings(threshold=0.02),
        llm=LLMSettings(max_repairs=1),
    )
    dictionary = DataDictionary.load(settings.dictionary_glob)
    store = MemoryStore(HashingEmbedder(settings.embedding))
    store.upsert_documents(DocumentBuilder(dictionary).build_all())

    deps = build_deps(settings, store=store, llm=ScriptedLLM(responses))
    checkpointer = None
    if checkpointing:
        from langgraph.checkpoint.memory import InMemorySaver
        checkpointer = InMemorySaver()

    api._runtime.settings = settings
    api._runtime.deps = deps
    api._runtime.app = build_graph(deps, checkpointer=checkpointer)
    api._runtime.checkpointing = checkpointing
    return TestClient(api.app)


@pytest.fixture
def client():
    return _wire([GOOD])


# --- health ----------------------------------------------------------------

def test_health_reports_degradation_honestly(client):
    """A degraded service is useful; pretending it is healthy is not.

    Asserts the CONTRACT - that /health enumerates what is degraded and
    says so in `status` - rather than which specific thing is degraded.
    An earlier version asserted the "no database configured" message, which
    made the test depend on whether the developer had NL2SQL_DB_URL set.
    """
    body = client.get("/health").json()
    assert body["status"] == "degraded"
    assert body["tables"] > 20 and body["documents"] > 100
    assert body["degraded"], "status is degraded but nothing was named"
    # The fixture forces the hashing embedder, so this one is guaranteed by
    # the test setup rather than by the machine.
    assert any("hashing" in item for item in body["degraded"])


def test_health_counts_examples(client):
    assert client.get("/health").json()["examples"] >= 10


# --- ask -------------------------------------------------------------------

def test_ask_returns_sql(client):
    body = client.post("/ask", json={"question": "candidates in Pune",
                                     "execute": False}).json()
    assert body["ok"] and body["sql"].startswith("SELECT")
    assert body["tables"] and body["attempts"] == 1


def test_pipeline_failure_is_200_with_a_diagnosis():
    """A hallucinated column or a refused statement is a normal outcome, not
    a transport fault. A 500 would lose the message."""
    client = _wire([DELETE])
    response = client.post("/ask", json={"question": "delete everyone",
                                         "execute": False})
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    assert body["failure_kind"] == "fatal_validation"
    assert "not allowed" in body["error"]


def test_empty_question_rejected(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_unknown_field_rejected(client):
    """extra='forbid' on the request model: a misspelled field should fail
    loudly rather than be silently ignored."""
    assert client.post("/ask", json={"question": "q",
                                     "thred_id": "typo"}).status_code == 422


def test_warnings_surface(client_factory=None):
    client = _wire(["```sql\nSELECT * FROM candidates\n```"])
    body = client.post("/ask", json={"question": "everything",
                                     "execute": False}).json()
    assert any("SELECT *" in w for w in body["warnings"])


# --- threads ---------------------------------------------------------------

def test_threads_404_equivalent_without_checkpointing(client):
    assert client.get("/threads/anything").status_code == 503


def test_history_accumulates_on_a_thread():
    client = _wire([GOOD], checkpointing=True)
    for question in ("first", "second"):
        client.post("/ask", json={"question": question, "execute": False,
                                  "thread_id": "convo"})
    turns = client.get("/threads/convo").json()["turns"]
    assert len(turns) == 2
    assert turns[0]["question"] == "first"


def test_threads_are_isolated():
    client = _wire([GOOD], checkpointing=True)
    client.post("/ask", json={"question": "alpha", "execute": False,
                              "thread_id": "a"})
    client.post("/ask", json={"question": "beta", "execute": False,
                              "thread_id": "b"})
    assert len(client.get("/threads/a").json()["turns"]) == 1
    assert client.get("/threads/b").json()["turns"][0]["question"] == "beta"


# --- diagnostics -----------------------------------------------------------

def test_schema_link_needs_no_model(client):
    """The fastest way to diagnose a wrong answer: if the tables are wrong,
    nothing the model does afterwards can save it."""
    body = client.get("/schema/link",
                      params={"question": "candidates with python"}).json()
    assert body["tables"] and "CREATE TABLE" in body["ddl"]
    assert body["estimated_tokens"] > 0


def test_graph_endpoint_renders(client):
    mermaid = client.get("/graph").json()["mermaid"]
    for name in ("normalize", "generate", "validate", "execute", "finalize"):
        assert name in mermaid


# --- streaming chat endpoint -------------------------------------------

def test_chat_endpoint_streams_sse(client):
    """A real HTTP round trip through /api/chat, not just the generator
    function in isolation - proves the route wiring, headers, and
    streaming response type all work together."""
    body = {"id": "http-thread", "messages": [
        {"role": "user", "parts": [{"type": "text", "text": "candidates in Pune"}]}
    ]}
    with client.stream("POST", "/api/chat", json=body) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers.get("x-vercel-ai-ui-message-stream") == "v1"
        lines = [line for line in response.iter_lines() if line.startswith("data:")]
    assert lines, "no SSE data lines were received"
    import json
    # The last line is the [DONE] sentinel the reference SDK's own writer
    # appends after `finish` - not JSON, so the real chunk to check is the
    # second-to-last.
    assert lines[-1].strip() == "data: [DONE]"
    first = json.loads(lines[0][len("data:"):].strip())
    last_chunk = json.loads(lines[-2][len("data:"):].strip())
    assert first["type"] == "start"
    assert last_chunk["type"] == "finish"


def test_chat_endpoint_rejects_a_message_with_no_text():
    client = _wire([GOOD])
    body = {"id": "empty", "messages": [
        {"role": "user", "parts": [{"type": "text", "text": ""}]}
    ]}
    response = client.post("/api/chat", json=body)
    assert response.status_code == 422


def test_chat_endpoint_extracts_the_latest_user_message():
    """AI SDK sends the full history; only the newest user turn should
    drive this request - older turns are already in our own checkpoint."""
    from nl2sql.api import ChatRequest
    request = ChatRequest.model_validate({
        "id": "t", "messages": [
            {"role": "user", "parts": [{"type": "text", "text": "first question"}]},
            {"role": "assistant", "parts": [{"type": "text", "text": "an answer"}]},
            {"role": "user", "parts": [{"type": "text", "text": "second question"}]},
        ]})
    assert request.latest_user_text() == "second question"


def test_chat_request_falls_back_to_plain_content_field():
    """Some clients send {role, content} rather than the parts array."""
    from nl2sql.api import ChatRequest
    request = ChatRequest.model_validate({
        "id": "t", "messages": [{"role": "user", "content": "a plain question"}]})
    assert request.latest_user_text() == "a plain question"