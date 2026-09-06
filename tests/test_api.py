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