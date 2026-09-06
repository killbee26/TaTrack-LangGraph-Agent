"""
test_fewshot.py
===============
Tests for the few-shot layer.

The symmetry test is the important one. In v1 the store embedded the
AUTHORED `normalized:` field while queries went through the normaliser, so
the two sides spoke different vocabularies - an author writing
`{skill_a} and {skill_b}` against a computed `{skill} and {skill}` meant the
example that should have matched exactly matched only approximately. Here
that cannot happen, and this suite pins it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.config import EmbeddingSettings, FewShotSettings
from nl2sql.embeddings.base import HashingEmbedder
from nl2sql.fewshot.library import ExampleLibrary
from nl2sql.fewshot.normalizer import Normalizer
from nl2sql.fewshot.retriever import FewShotRetriever
from nl2sql.models import DocKind
from nl2sql.schema.dictionary import DataDictionary
from nl2sql.schema.documents import DocumentBuilder
from nl2sql.vectorstore.memory import MemoryStore


@pytest.fixture(scope="module")
def dictionary():
    return DataDictionary.load("context/data_dictionary.*.yaml", strict=True)


@pytest.fixture(scope="module")
def docs(dictionary):
    return DocumentBuilder(dictionary).build_all()


@pytest.fixture(scope="module")
def normalizer(dictionary, docs):
    return Normalizer(dictionary, docs)


@pytest.fixture(scope="module")
def library():
    return ExampleLibrary.load("context/examples/*.yaml")


@pytest.fixture
def retriever(library, normalizer):
    store = MemoryStore(HashingEmbedder(EmbeddingSettings()))
    fs = FewShotRetriever(library, normalizer, store,
                          FewShotSettings(threshold=0.02,
                                          baseline_ids=["skill_years_single"]))
    fs.index()
    return fs


# --- normalizer ------------------------------------------------------------

def test_masks_years(normalizer):
    result = normalizer.normalize("candidates with 5+ years of experience")
    assert "{n}+ years" in result.text
    assert result.literals["n"] == ["5"]


def test_masks_technology_case_insensitively(normalizer):
    """Users type 'java' far more often than 'Java'; a Title-Case-only pass
    would miss the common form."""
    lower = normalizer.normalize("who knows java")
    upper = normalizer.normalize("who knows Java")
    assert lower.text == upper.text == "who knows {skill}"


def test_masks_two_skills_identically(normalizer):
    result = normalizer.normalize("candidates who know both java and python")
    assert result.text == "candidates who know both {skill} and {skill}"


def test_masks_limit_and_dates(normalizer):
    assert "top {n}" in normalizer.normalize("give me the top 10").text
    assert "{date_range}" in normalizer.normalize("added in the last 5 days").text


def test_masks_known_company(normalizer):
    result = normalizer.normalize("python developers not at Google")
    assert "{company}" in result.text


def test_keeps_business_vocabulary(normalizer):
    """Masking 'searches' would discard the signal that routes the question
    to projects."""
    assert "searches" in normalizer.normalize("across all searches").text.lower()


def test_keeps_schema_anchored_literals(dictionary):
    """'Hired' is a candidate_statuses value. Masking it throws away the
    only thing pointing at that table."""
    from nl2sql.models import SchemaDoc
    value_doc = SchemaDoc(id="value::candidate_statuses.name::Hired",
                          kind=DocKind.VALUE, text="Value: 'Hired'",
                          table="candidate_statuses", column="name",
                          value="Hired")
    normalizer = Normalizer(dictionary, [value_doc])
    assert "Hired" in normalizer.normalize("count of Hired candidates").text


def test_never_mask_overrides(dictionary):
    normalizer = Normalizer(dictionary, [], never_mask=["python"])
    assert "python" in normalizer.normalize("who knows python").text


def test_empty_input(normalizer):
    assert normalizer.normalize("").text == ""
    assert normalizer.normalize("   ").text == ""


# --- library ---------------------------------------------------------------

def test_library_loads(library):
    assert len(library.examples) >= 10


def test_library_validates_against_real_dictionary(library, dictionary):
    report = library.validate_against(dictionary)
    assert report.ok, report.errors[:3]


def test_duplicate_ids_rejected(tmp_path):
    entry = [{"id": "dup", "question": "q", "thought": "t",
              "sql": "SELECT 1 FROM candidates", "tables": ["candidates"]}]
    for name in ("a", "b"):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(entry))
    with pytest.raises(ValueError, match="duplicate example id"):
        ExampleLibrary.load(str(tmp_path / "*.yaml"))


def test_missing_required_field_rejected(tmp_path):
    (tmp_path / "a.yaml").write_text(
        yaml.safe_dump([{"id": "x", "question": "q"}]))
    with pytest.raises(ValueError, match="invalid"):
        ExampleLibrary.load(str(tmp_path / "*.yaml"))


def test_unknown_table_is_an_error(dictionary, tmp_path):
    (tmp_path / "a.yaml").write_text(yaml.safe_dump([{
        "id": "x", "question": "q", "thought": "t",
        "sql": "SELECT 1 FROM nope", "tables": ["nope"]}]))
    report = ExampleLibrary.load(str(tmp_path / "*.yaml")).validate_against(dictionary)
    assert not report.ok


def test_undeclared_sql_table_warns(dictionary, tmp_path):
    """Retrieval filters by table overlap, so an omission here makes the
    example invisible for questions it would answer well."""
    (tmp_path / "a.yaml").write_text(yaml.safe_dump([{
        "id": "x", "question": "q", "thought": "t",
        "sql": "SELECT 1 FROM candidates JOIN projects ON 1=1",
        "tables": ["candidates"]}]))
    report = ExampleLibrary.load(str(tmp_path / "*.yaml")).validate_against(dictionary)
    assert any("projects" in w for w in report.warnings)


def test_by_tables_filters(library):
    matches = library.by_tables(["skill_wise_experience"])
    assert matches
    assert all("skill_wise_experience" in e.tables for e in matches)


# --- symmetry --------------------------------------------------------------

def test_documents_embed_the_computed_normalisation(library, normalizer):
    """The v1 bug: the store embedded the AUTHORED pattern while queries
    used the computed one, so the two sides spoke different vocabularies."""
    docs = library.to_documents(normalizer)
    for doc in docs:
        example_id = doc.id.removeprefix("example::")
        example = library.get(example_id)
        expected = normalizer.normalize(example.question).text or example.question
        assert doc.text == expected


def test_and_versus_or_examples_are_distinguished(retriever):
    """These two seeds differ by one word and teach opposite SQL shapes.
    If normalisation collapsed them, the model would learn the wrong one."""
    both = retriever.retrieve("candidates who know both go and rust", top_k=2)
    either = retriever.retrieve("candidates who know go or rust", top_k=2)
    assert both[0].example.id == "candidates_multiple_skills"
    assert either[0].example.id == "skills_or_across"


# --- retriever -------------------------------------------------------------

def test_index_stores_every_example(library, normalizer):
    store = MemoryStore(HashingEmbedder(EmbeddingSettings()))
    fs = FewShotRetriever(library, normalizer, store, FewShotSettings())
    assert fs.index() == len(library.examples)


def test_table_overlap_is_preferred(retriever):
    hits = retriever.retrieve("show me people",
                              linked_tables=["skill_wise_experience"], top_k=2)
    assert any("skill_wise_experience" in h.example.tables for h in hits)


def test_baseline_fallback_when_nothing_clears_threshold(retriever):
    hits = retriever.retrieve("unrelated cooking question", top_k=2,
                              threshold=99.0)
    assert hits
    assert any(h.example.id == "skill_years_single" for h in hits)


def test_empty_question_returns_nothing(retriever):
    assert retriever.retrieve("", top_k=3) == []


def test_top_k_zero_returns_nothing(retriever):
    assert retriever.retrieve("candidates", top_k=0) == []


# --- prompt block ----------------------------------------------------------

def test_block_has_question_thought_sql(retriever):
    block = retriever.build_block("candidates with 5+ years of python", top_k=2)
    assert "Question:" in block.prompt_block
    assert "Thought:" in block.prompt_block
    assert "SQL:" in block.prompt_block
    assert "---" in block.prompt_block


def test_block_header_signals_examples_not_task(retriever):
    """Without an explicit signal a model will sometimes answer the last
    example instead of the question."""
    block = retriever.build_block("candidates", top_k=1)
    assert "examples" in block.prompt_block.lower()


def test_block_reports_baseline_use(retriever):
    block = retriever.build_block("unrelated cooking question", top_k=2,
                                  threshold=99.0)
    assert block.used_baseline


def test_block_exposes_example_ids(retriever):
    block = retriever.build_block("candidates with python", top_k=2)
    assert block.example_ids and len(block.example_ids) == len(block.hits)