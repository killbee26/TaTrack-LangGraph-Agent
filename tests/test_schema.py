"""
test_schema.py
==============
Tests for the schema folder: dictionary loading and merging, validation,
join graph construction, and document emission.

The Level C tests are the ones worth keeping honest. An early build emitted
560 value documents because free-text columns happened to show few distinct
values in a sample; the corpus filled with people's names. These pin the
gate that stopped it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.models import ColumnRole, DocKind
from nl2sql.schema.dictionary import DataDictionary, load_reference_schema
from nl2sql.schema.documents import DocumentBuilder
from nl2sql.schema.profile import _detect_type, _NUMERIC


@pytest.fixture(scope="module")
def dictionary():
    return DataDictionary.load("context/data_dictionary.*.yaml", strict=True)


@pytest.fixture(scope="module")
def physical():
    return load_reference_schema("reference/physical_schema.json")


# --- loading ---------------------------------------------------------------

def test_strict_load_succeeds(dictionary):
    assert len(dictionary.tables) > 20


def test_unknown_key_is_fatal_in_strict_mode(tmp_path):
    (tmp_path / "d.yaml").write_text(yaml.safe_dump({
        "tables": {"t": {"columns": {"c": {"role": "primary",
                                           "not_a_real_key": 1}}}}}))
    with pytest.raises(ValueError, match="unknown key"):
        DataDictionary.load(str(tmp_path / "*.yaml"), strict=True)


def test_unknown_key_is_a_warning_in_lenient_mode(tmp_path):
    (tmp_path / "d.yaml").write_text(yaml.safe_dump({
        "tables": {"t": {"columns": {"c": {"role": "primary",
                                           "not_a_real_key": 1}}}}}))
    loaded = DataDictionary.load(str(tmp_path / "*.yaml"), strict=False)
    assert any("not_a_real_key" in w for w in loaded.parse_warnings)
    assert "c" in loaded.tables["t"].columns


def test_all_problems_reported_together(tmp_path):
    """Failing on the first typo means one fix per run across six files."""
    (tmp_path / "d.yaml").write_text(yaml.safe_dump({
        "tables": {
            "t1": {"columns": {"a": {"bogus_one": 1}}},
            "t2": {"columns": {"b": {"bogus_two": 2}}},
        }}))
    with pytest.raises(ValueError) as exc:
        DataDictionary.load(str(tmp_path / "*.yaml"), strict=True)
    assert "bogus_one" in str(exc.value) and "bogus_two" in str(exc.value)


def test_column_level_merge_across_fragments(tmp_path):
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({
        "tables": {"t": {"description": "base",
                         "columns": {"c": {"role": "primary",
                                           "label": "See"}}}}}))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({
        "tables": {"t": {"columns": {"c": {"high_cardinality": True}}}}}))
    loaded = DataDictionary.load(str(tmp_path / "*.yaml"), strict=True)
    column = loaded.tables["t"].columns["c"]
    # The second fragment adds a flag without erasing the first's fields.
    assert column.high_cardinality and column.label == "See"
    assert loaded.tables["t"].description == "base"


def test_duplicate_entity_across_fragments_is_an_error(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.yaml").write_text(
            yaml.safe_dump({"entities": {"candidate": {"label": "C"}}}))
    with pytest.raises(ValueError, match="already defined"):
        DataDictionary.load(str(tmp_path / "*.yaml"))


def test_credential_columns_forced_to_system(tmp_path):
    (tmp_path / "d.yaml").write_text(yaml.safe_dump({
        "system_column_patterns": [r".*password.*"],
        "tables": {"users": {"columns": {
            "password_hash": {"role": "primary"}}}}}))
    loaded = DataDictionary.load(str(tmp_path / "*.yaml"), strict=True)
    column = loaded.tables["users"].columns["password_hash"]
    # Author said primary; the pattern overrides. Credentials must never be
    # embeddable regardless of what the YAML claims.
    assert column.role is ColumnRole.SYSTEM
    assert not column.embeddable


# --- validation ------------------------------------------------------------

def test_real_dictionary_validates_clean(dictionary, physical):
    report = dictionary.validate_against(physical)
    assert report.ok, report.errors[:5]


def test_missing_column_is_an_error(dictionary, physical):
    trimmed = {"tables": {"candidates": {"columns": {"id": {}}}}}
    report = dictionary.validate_against(trimmed)
    assert not report.ok


def test_global_soft_delete_filter_reaches_every_table_with_the_column(physical):
    """`global_default_filters` used to be loaded and never applied, so
    `contacts` and `users` were queried with deleted rows included."""
    dictionary = DataDictionary.load("context/data_dictionary.*.yaml")
    dictionary.apply_global_default_filters(physical)
    assert "contacts.deleted_at IS NULL" in dictionary.tables["contacts"].default_filters
    # No deleted_at column, so no predicate.
    assert not any("deleted_at" in f for f in
                   dictionary.tables["skill_wise_experience"].default_filters)


def test_global_filters_do_not_duplicate_authored_ones(physical):
    dictionary = DataDictionary.load("context/data_dictionary.*.yaml")
    dictionary.apply_global_default_filters(physical)
    dictionary.apply_global_default_filters(physical)
    filters = dictionary.tables["candidates"].default_filters
    assert sum("candidates.deleted_at" in f for f in filters) == 1


# --- join graph ------------------------------------------------------------

def test_references_produce_graph_edges(dictionary):
    """The bug this guards: `references` was invisible to the graph, leaving
    candidate_project with zero edges and breaking every candidate-job join."""
    graph = dictionary.join_graph()
    edges = graph.get("candidate_project", [])
    targets = {e.to for e in edges}
    assert {"candidates", "projects"} <= targets


def test_join_predicate_direction_is_explicit(dictionary):
    graph = dictionary.join_graph()
    edge = next(e for e in graph["candidate_project"] if e.to == "projects")
    # Must be the FK-bearing side, not `projects.id = candidate_project.id`.
    assert edge.via == "candidate_project.project_id = projects.id"


def test_junction_between_finds_associative_table(dictionary):
    assert dictionary.junction_between("candidates", "projects") == "candidate_project"


def test_junction_between_rejects_a_mere_co_referencer(dictionary):
    """`tasks` holds FKs to candidates AND projects but is a to-do list, not
    a bridge. Without the name check it was returned as the junction."""
    assert dictionary.junction_between("candidates", "projects") != "tasks"


def test_unrelated_tables_have_no_junction(dictionary):
    assert dictionary.junction_between("candidates", "clients") is None


# --- documents -------------------------------------------------------------

def test_builds_table_and_column_docs(dictionary):
    docs = DocumentBuilder(dictionary).build_all()
    kinds = {k: sum(1 for d in docs if d.kind is k) for k in DocKind}
    assert kinds[DocKind.TABLE] > 20
    assert kinds[DocKind.COLUMN] > 100


def test_pure_junctions_get_no_document(dictionary):
    docs = DocumentBuilder(dictionary).build_all()
    tables_with_docs = {d.table for d in docs if d.kind is DocKind.TABLE}
    for name, table in dictionary.tables.items():
        if table.is_junction:
            assert name not in tables_with_docs


def test_no_value_docs_without_a_profile(dictionary):
    docs = DocumentBuilder(dictionary, profile=None).build_all()
    assert not [d for d in docs if d.kind is DocKind.VALUE]


def test_value_docs_emitted_for_closed_enums(dictionary):
    profile = {"tables": {"candidate_statuses": {"row_count": 8, "columns": {
        "name": {"distinct_count": 4, "detected_type": "text",
                 "samples": ["Hired", "Rejected", "Screening", "Offered"]}}}}}
    docs = DocumentBuilder(dictionary, profile).build_all()
    values = [d for d in docs if d.kind is DocKind.VALUE]
    assert {d.value for d in values} == {"Hired", "Rejected", "Screening", "Offered"}


def test_free_text_columns_never_emit_value_docs(dictionary):
    """The 560-document bug: a small sample of first names looked enumerable
    and filled the corpus with people."""
    profile = {"tables": {"candidates": {"row_count": 500, "columns": {
        "in_first_name": {"distinct_count": 5, "detected_type": "text",
                          "samples": ["Priya", "Rahul", "Sarah", "Wei", "Ana"]}}}}}
    docs = DocumentBuilder(dictionary, profile).build_all()
    assert not [d for d in docs if d.kind is DocKind.VALUE]


def test_cast_hint_appears_in_column_doc(dictionary):
    docs = DocumentBuilder(dictionary).build_all()
    doc = next(d for d in docs
               if d.id == "column::candidates.ai_total_experience")
    assert "CAST(" in doc.text


# --- profiler helpers ------------------------------------------------------

def test_numeric_pattern_rejects_trailing_text():
    """'7 years' must not read as numeric: MySQL's CAST returns 7 silently,
    so a filter appears to work while miscounting."""
    assert _NUMERIC.match("7.5")
    assert not _NUMERIC.match("7 years")
    assert not _NUMERIC.match("SW1A 1AA")


def test_detect_type():
    assert _detect_type(["0", "1"]) == "boolean"
    assert _detect_type(["1", "2.5"]) == "number"
    assert _detect_type(["2025-01-01"]) == "date"
    assert _detect_type(["Hired", "Rejected"]) == "text"
    assert _detect_type([]) == "unknown"


# --- startup validation ----------------------------------------------------

def test_deps_refuse_to_boot_on_schema_drift(tmp_path):
    """The runtime path must validate too, not just the index build. Editing
    the dictionary and restarting without rebuilding would otherwise serve a
    dictionary describing columns the database no longer has - embedding
    them, retrieving them, and putting them in the mini-DDL."""
    import json

    from nl2sql.config import (EmbeddingSettings, FewShotSettings, Settings)
    from nl2sql.embeddings.base import HashingEmbedder
    from nl2sql.generate.llm import ScriptedLLM
    from nl2sql.graph.deps import build_deps
    from nl2sql.schema.documents import DocumentBuilder
    from nl2sql.vectorstore.memory import MemoryStore

    settings = Settings(
        embedding=EmbeddingSettings(backend="hashing", query_instruction=""),
        fewshot=FewShotSettings(threshold=0.02))
    dictionary = DataDictionary.load(settings.dictionary_glob)
    store = MemoryStore(HashingEmbedder(settings.embedding))
    store.upsert_documents(DocumentBuilder(dictionary).build_all())

    reference = json.loads(Path(settings.reference_schema).read_text())
    del reference["tables"]["candidates"]["columns"]["ai_total_experience"]
    drifted = tmp_path / "drifted.json"
    drifted.write_text(json.dumps(reference))
    settings = settings.model_copy(update={"reference_schema": str(drifted)})

    with pytest.raises(ValueError, match="does not match"):
        build_deps(settings, store=store, llm=ScriptedLLM(["x"]))

    # The escape hatch exists for a knowingly stale reference.
    build_deps(settings, store=store, llm=ScriptedLLM(["x"]),
               validate_schema=False)


def test_missing_reference_warns_but_boots(tmp_path, caplog):
    """A missing reference is a warning, not a hard failure: a first run on
    a new machine should not be blocked before dump_schema.py exists."""
    from nl2sql.config import (EmbeddingSettings, FewShotSettings, Settings)
    from nl2sql.embeddings.base import HashingEmbedder
    from nl2sql.generate.llm import ScriptedLLM
    from nl2sql.graph.deps import build_deps
    from nl2sql.schema.documents import DocumentBuilder
    from nl2sql.vectorstore.memory import MemoryStore

    settings = Settings(
        embedding=EmbeddingSettings(backend="hashing", query_instruction=""),
        fewshot=FewShotSettings(threshold=0.02),
        reference_schema=str(tmp_path / "absent.json"))
    dictionary = DataDictionary.load(settings.dictionary_glob)
    store = MemoryStore(HashingEmbedder(settings.embedding))
    store.upsert_documents(DocumentBuilder(dictionary).build_all())

    with caplog.at_level("WARNING"):
        build_deps(settings, store=store, llm=ScriptedLLM(["x"]))
    assert any("UNVALIDATED" in record.message for record in caplog.records)


def test_every_annotation_in_the_package_resolves():
    """Guards the class of bug that shipped as Optional["SchemaSettings"].

    With `from __future__ import annotations`, a type referring to a name
    imported only inside a function body runs fine - the annotation is never
    evaluated - but it is invisible to type checkers and breaks anything
    calling get_type_hints(), which includes FastAPI and Pydantic when they
    introspect a signature. Cheap to check, easy to reintroduce.
    """
    import importlib
    import pkgutil
    import typing

    import nl2sql

    unresolvable = []
    for module_info in pkgutil.walk_packages(nl2sql.__path__, "nl2sql."):
        module = importlib.import_module(module_info.name)
        for attribute in dir(module):
            obj = getattr(module, attribute)
            if not callable(obj):
                continue
            if getattr(obj, "__module__", None) != module_info.name:
                continue
            targets = [obj]
            if isinstance(obj, type):
                targets = [getattr(obj, a) for a in vars(obj)
                           if callable(getattr(obj, a, None))]
            for target in targets:
                try:
                    typing.get_type_hints(target)
                except Exception as exc:
                    unresolvable.append(
                        f"{module_info.name}."
                        f"{getattr(target, '__qualname__', target)}: {exc}")

    assert not unresolvable, "unresolvable annotations:\n" + "\n".join(unresolvable)


def test_long_text_samples_are_truncated(dictionary):
    """A "sample" from a long-text column is the whole cell.

    Seven documents blew past the 1024-token window on the real database,
    the largest at ~23,000 tokens - a full resume from
    candidates.resume_extract embedded as an example value. Useless for
    retrieval, drowns the column description in the same vector, and copies
    candidate resumes into the vector store.
    """
    huge = "Senior Backend Engineer. " * 800   # ~20k chars
    profile = {"tables": {"candidates": {"row_count": 100, "columns": {
        "resume_extract": {"distinct_count": 2, "detected_type": "text",
                           "samples": [huge, huge]}}}}}
    docs = DocumentBuilder(dictionary, profile).build_all()
    doc = next(d for d in docs if d.id == "column::candidates.resume_extract")
    assert len(doc.embedding_text()) < 2000
    assert huge[:300] not in doc.text


def test_over_long_values_never_become_value_documents(dictionary):
    """A value document exists to give the model an EXACT literal. A
    truncated one is worse than none: it produces SQL comparing against a
    string that matches nothing."""
    profile = {"tables": {"candidate_statuses": {"row_count": 5, "columns": {
        "name": {"distinct_count": 3, "detected_type": "text",
                 "samples": ["Hired", "x" * 5000, "Rejected"]}}}}}
    docs = DocumentBuilder(dictionary, profile).build_all()
    values = {d.value for d in docs if d.kind is DocKind.VALUE}
    assert values == {"Hired", "Rejected"}
    assert not any(v and len(v) > 200 for v in values)


def test_sample_cap_is_configurable(dictionary):
    from nl2sql.config import SchemaSettings

    profile = {"tables": {"candidates": {"row_count": 10, "columns": {
        "in_summary": {"distinct_count": 1, "detected_type": "text",
                       "samples": ["y" * 500]}}}}}
    tight = DocumentBuilder(dictionary, profile,
                            SchemaSettings(max_sample_value_chars=32))
    doc = next(d for d in tight.build_all()
               if d.id == "column::candidates.in_summary")
    assert "y" * 33 not in doc.text


def test_entity_synonyms_go_only_to_the_root_table(dictionary):
    """Unioning entity synonyms onto every table in the entity was the
    largest single source of retrieval noise.

    The `candidate` entity carries "candidate, contact, applicant, person,
    people, resume, cv, talent, lead", and 24 tables declare
    `entity: candidate`. So `notes`, `tracks`, `states` and `task_types`
    all advertised themselves as matching the word "candidates" - a table
    of US states claimed to match "resume". Every question in this domain
    contains "candidates", so two dozen tables competed on every query.
    """
    builder = DocumentBuilder(dictionary)
    entity = dictionary.entities["candidate"]
    inherited = set(entity.synonyms)

    root = builder.build_table_doc(dictionary.tables[entity.root_table])
    assert inherited <= set(root.keywords), "the root table must inherit them"

    for name in ("notes", "states", "tracks"):
        doc = builder.build_table_doc(dictionary.tables[name])
        leaked = inherited & set(doc.keywords) - set(dictionary.tables[name].synonyms)
        assert not leaked, f"{name} inherited {sorted(leaked)}"


def test_child_tables_keep_their_own_synonyms(dictionary):
    """The narrowing must not strip the specific vocabulary that makes a
    child table findable - 'years per skill', 'speaks', 'fluent in'."""
    builder = DocumentBuilder(dictionary)
    for name in ("skill_wise_experience", "languages", "qualifications"):
        table = dictionary.tables[name]
        doc = builder.build_table_doc(table)
        assert set(table.synonyms) <= set(doc.keywords), name