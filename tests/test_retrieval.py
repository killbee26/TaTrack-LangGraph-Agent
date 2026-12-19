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
    business = [t for t in result.tables if not dictionary.is_lookup(t)]
    assert len(business) <= 2
    assert len(result.tables) <= 2 + tuned.max_lookup_tables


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


def test_lookups_do_not_take_business_table_slots(dictionary, store):
    """A two-column `client_statuses` used to outscore `clients` for the
    last slot, leaving the model nothing to join to."""
    linker = SchemaLinker(dictionary, store, RetrievalSettings(max_tables=2))
    tables = linker._top_tables(
        {"projects": 0.8, "project_statuses": 0.7, "clients": 0.5})
    # projects references project_statuses, so it rides along outside the
    # two-table budget instead of taking clients' slot.
    assert tables == ["projects", "clients", "project_statuses"]


def test_unreferenced_lookup_is_dropped_unless_it_leads(dictionary, store):
    linker = SchemaLinker(dictionary, store, RetrievalSettings(max_tables=1))
    assert "candidate_statuses" not in linker._top_tables(
        {"candidates": 0.9, "candidate_statuses": 0.5})
    # Scoring above every business table means it IS the subject.
    assert "candidate_statuses" in linker._top_tables(
        {"candidates": 0.4, "candidate_statuses": 0.9})


def test_lookup_score_credits_the_table_referencing_it(linker):
    """'Stage' hits candidate_statuses; the stage lives on candidate_project."""
    out = linker._credit_lookup_referrers(
        {"pipeline": 0.078, "candidate_statuses": 0.078,
         "candidate_project": 0.058})
    assert out["candidate_project"] > out["pipeline"]


def test_weaker_lookup_passes_no_credit(linker):
    """A stray `candidate_statuses` hit lifted `candidate_project` over both
    skill tables on "how many candidates know python"."""
    out = linker._credit_lookup_referrers(
        {"candidate_project": 0.050, "candidate_statuses": 0.025})
    assert out["candidate_project"] == 0.050


def test_traversal_tables_do_not_outrank_retrieved_ones(dictionary, store):
    """`projects`, pulled in at 0.95x a weak `candidate_project`, used to
    take the slot `skill_wise_experience` had earned."""
    linker = SchemaLinker(dictionary, store, RetrievalSettings(max_tables=2))
    scores = {"candidates": 0.063, "candidate_project": 0.062,
              "projects": 0.059, "skill_wise_experience": 0.053}
    added = {"projects": ("candidate_project",)}
    tables = linker._top_tables(scores, (), added)
    # candidate_project needs projects; the pair does not fit beside two
    # tables, so both give way to the next retrieved table.
    assert tables[:2] == ["candidates", "skill_wise_experience"]
    assert "projects" not in tables


def test_associative_table_brings_its_endpoint(dictionary, store):
    linker = SchemaLinker(dictionary, store, RetrievalSettings(max_tables=3))
    tables = linker._top_tables(
        {"candidates": 0.06, "candidate_project": 0.05, "projects": 0.04},
        (), {"projects": ("candidate_project",)})
    assert tables[:3] == ["candidates", "candidate_project", "projects"]


def test_junction_to_a_ranked_lookup_is_bundled(dictionary, store):
    """`languages` is a lookup; its junction must still come along."""
    linker = SchemaLinker(dictionary, store, RetrievalSettings(max_tables=2))
    tables = linker._top_tables(
        {"candidates": 0.09, "languages": 0.08, "candidate_language": 0.07,
         "tags": 0.01, "candidate_tag": 0.009},
        (), {"candidate_language": ("candidates", "languages"),
             "candidate_tag": ("candidates", "tags")})
    assert "candidate_language" in tables and "languages" in tables
    assert "candidate_tag" not in tables


def test_pinned_tables_survive_linking(linker):
    out = linker.link("break that down by client",
                      pinned=["projects", "project_statuses"])
    assert "projects" in out.tables and "project_statuses" in out.tables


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