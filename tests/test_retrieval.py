"""
test_retrieval.py
=================
Tests for the linker. Each of the graph-traversal tests pins a mechanism
that was added because a specific failure demanded it, so a regression here
means re-learning something the hard way.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.config import EmbeddingSettings, RetrievalSettings
from nl2sql.embeddings.base import HashingEmbedder
from nl2sql.models import DocKind
from nl2sql.retrieval.linker import SchemaLinker
from nl2sql.schema.dictionary import DataDictionary
from nl2sql.schema.documents import DocumentBuilder
from nl2sql.vectorstore.memory import MemoryStore


@pytest.fixture(scope="module")
def dictionary():
    return DataDictionary.load("context/data_dictionary.*.yaml", strict=True)


@pytest.fixture(scope="module")
def store(dictionary):
    memory = MemoryStore(HashingEmbedder(EmbeddingSettings()))
    memory.upsert_documents(DocumentBuilder(dictionary).build_all())
    return memory


@pytest.fixture
def linker(dictionary, store):
    return SchemaLinker(dictionary, store, RetrievalSettings())


# --- basics ----------------------------------------------------------------

def test_link_produces_ddl(linker):
    result = linker.link("candidates with python")
    assert result.tables and "CREATE TABLE" in result.ddl


def test_respects_max_tables(dictionary, store):
    tuned = RetrievalSettings(max_tables=2)
    result = SchemaLinker(dictionary, store, tuned).link("candidates and jobs")
    assert len(result.tables) <= 2


def test_empty_question_yields_nothing(linker):
    assert linker.link("").tables == []


def test_keys_come_first_in_column_pruning(linker):
    result = linker.link("candidates in Bengaluru")
    for table, columns in result.columns.items():
        if columns:
            spec = linker.dictionary.tables[table]
            assert spec.columns[columns[0]].role.value == "key", (table, columns[:3])


def test_ddl_carries_cast_hint(linker):
    """The highest-value hint in the DDL: without it the model compares
    '10' < '5' as text and the filter silently returns wrong rows."""
    result = linker.link("total years of experience")
    if "ai_total_experience" in result.columns.get("candidates", []):
        assert "CAST(ai_total_experience" in result.ddl


def test_prompt_context_composes(linker):
    context = linker.link("open jobs").to_prompt_context()
    assert "CREATE TABLE" in context


def test_estimated_tokens_tracks_table_count(dictionary, store):
    """Prompt size is the constraint that broke generation on a 4B model,
    so the linker must be able to report it."""
    question = "candidates with 5+ years of python experience"
    small = SchemaLinker(dictionary, store,
                         RetrievalSettings(max_tables=1)).link(question)
    large = SchemaLinker(dictionary, store,
                         RetrievalSettings(max_tables=6)).link(question)
    assert len(large.tables) > len(small.tables)
    assert large.estimated_tokens() > small.estimated_tokens()


# --- graph traversal -------------------------------------------------------

def test_junction_is_added_for_many_to_many(linker):
    """Junction documents are never built, so retrieval can never surface
    them. This is the deterministic step that supplies what semantics
    cannot."""
    scores = {"candidates": 1.0, "languages": 0.9}
    out = linker._add_junctions(dict(scores))
    assert "candidate_language" in out


def test_associative_endpoints_detected(linker):
    endpoints = linker._associative_endpoints("candidate_project")
    assert set(endpoints) == {"candidates", "projects"}


def test_plain_entity_is_not_associative(linker):
    assert linker._associative_endpoints("candidates") == []


def test_endpoint_closure_pulls_in_projects(linker):
    """Four eval cases failed with `projects` missing while
    `candidate_project` was present. A dangling associative table is
    unjoinable - the model sees project_id with nothing to join it to."""
    out = linker._add_associative_endpoints({"candidate_project": 1.0})
    assert "projects" in out and "candidates" in out


def test_endpoint_closure_is_gated_by_score(dictionary, store):
    """Unconditional closure pushed the average DDL to 7.5 tables and broke
    generation on a 4B model. A marginally-retrieved associative table must
    not drag its endpoints in."""
    tuned = RetrievalSettings(associative_closure_min_ratio=0.5)
    linker = SchemaLinker(dictionary, store, tuned)
    out = linker._add_associative_endpoints(
        {"candidates": 1.0, "candidate_project": 0.1})
    assert "projects" not in out


def test_lookup_tables_are_followed(linker):
    """Without candidate_statuses the word 'hired' cannot resolve to a
    literal."""
    out = linker._add_lookups({"candidate_project": 1.0})
    assert "candidate_statuses" in out


def test_lookup_detection_excludes_business_tables(linker):
    assert linker._is_lookup("candidate_statuses")
    assert not linker._is_lookup("candidates")
    assert not linker._is_lookup("projects")


def test_disconnected_component_is_dropped(linker):
    """`tracks` has no join path to candidates. Including both hands the
    model two tables it cannot combine."""
    out = linker._keep_best_component(
        {"candidates": 1.0, "candidate_project": 0.8, "tracks": 0.2})
    assert "tracks" not in out


def test_best_component_wins_not_the_top_table(linker):
    """An earlier version anchored on the top-scoring table, which deleted
    the right answer whenever the anchor was wrong - on 'what searches have
    I saved', candidates outscored tracks and tracks was pruned."""
    out = linker._keep_best_component({"tracks": 1.0, "candidates": 0.2})
    assert "tracks" in out


# --- scoring ---------------------------------------------------------------

def test_decay_stops_wide_tables_winning_on_volume(dictionary, store):
    """candidates has ~30 columns and collected ten hits summing to 0.29;
    skill_wise_experience has three and reached 0.07 despite ranking FIRST
    at table level."""
    from nl2sql.models import Hit, SchemaDoc

    def column_hit(table: str, name: str, score: float) -> Hit:
        return Hit(doc_id=f"column::{table}.{name}", score=score,
                   doc=SchemaDoc(id=f"column::{table}.{name}",
                                 kind=DocKind.COLUMN, text="", table=table,
                                 column=name))

    wide = [column_hit("candidates", f"c{i}", 0.03) for i in range(10)]
    narrow = [column_hit("skill_wise_experience", "experience", 0.03)]

    steep = SchemaLinker(dictionary, store,
                         RetrievalSettings(column_hit_decay=0.25))
    scores = steep._score_tables([], wide + narrow, [])
    # Ten hits must not be worth ten times one hit.
    assert scores["candidates"] < 3 * scores["skill_wise_experience"]


def test_range_band_keeps_everything_when_scores_tie(linker):
    tied = {"a": 0.5, "b": 0.5, "c": 0.5}
    assert linker._apply_range_band(dict(tied)) == tied


def test_range_band_never_empties_the_set(linker):
    assert linker._apply_range_band({"a": 1.0, "b": 0.0})


# --- join hints ------------------------------------------------------------

def test_join_hints_use_fk_direction(linker):
    """The FK for clients lives on projects. A model told only 'join clients
    and projects' produced `clients.id = projects.id` - runs, returns rows,
    wrong."""
    hints = linker._collect_join_hints(["projects", "clients"])
    assert any("projects.client_id = clients.id" in h for h in hints)


def test_join_hints_skip_absent_tables(linker):
    hints = linker._collect_join_hints(["candidates"])
    assert not any("projects" in h for h in hints)