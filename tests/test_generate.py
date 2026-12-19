"""
test_generate.py
================
Tests for the generation layer, all offline.

The validator tests carry the most weight: it is the boundary that turns a
hallucinated column into a caught error with a suggestion rather than a
plausible wrong answer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.config import DatabaseSettings, LLMSettings
from nl2sql.generate.executor import (SqlExecutor, _clean_error, _error_code,
                                      is_repairable)
from nl2sql.generate.llm import ScriptedLLM, extract_sql
from nl2sql.generate.prompt import (build_generation_prompt,
                                    build_repair_prompt)
from nl2sql.generate.validator import SqlValidator
from nl2sql.schema.dictionary import DataDictionary


@pytest.fixture(scope="module")
def dictionary():
    return DataDictionary.load("context/data_dictionary.*.yaml", strict=True)


@pytest.fixture(scope="module")
def validator(dictionary):
    return SqlValidator(dictionary)


@pytest.fixture
def executor():
    return SqlExecutor(engine=None,
                       settings=DatabaseSettings(row_limit=500,
                                                 timeout_ms=5000))


# --- extraction ------------------------------------------------------------

def test_extract_fenced():
    assert extract_sql("text\n```sql\nSELECT 1 FROM t\n```\nmore") == "SELECT 1 FROM t"


def test_extract_strips_think_block():
    """Reasoning blocks often contain DRAFT SQL. Validating the model's
    discarded first attempt instead of its answer is a confusing failure."""
    raw = "<think>maybe SELECT wrong FROM nope</think>\n```sql\nSELECT 1 FROM t\n```"
    assert extract_sql(raw) == "SELECT 1 FROM t"


def test_extract_last_fence_wins():
    raw = "```sql\nSELECT 1 FROM a\n```\nactually:\n```sql\nSELECT 2 FROM b\n```"
    assert extract_sql(raw) == "SELECT 2 FROM b"


def test_extract_bare_statement():
    assert extract_sql("Here: SELECT a FROM b WHERE x=1;").startswith("SELECT a")


def test_extract_returns_empty_on_prose():
    assert extract_sql("I'm not sure how to answer that.") == ""


def test_extract_does_not_match_the_english_word_with():
    """`\\b(SELECT|WITH)\\b` case-insensitively matches "with", which
    appears in almost every prose reply a model gives. The result was a
    fake statement - "with that. Let me think about the schema first." -
    extracted, validated, rejected, and costing a whole repair attempt at
    ~20 seconds each."""
    for prose in ("I'll help you with that. Let me think first.",
                  "Let me work with the schema you provided.",
                  "Candidates with python are in skill_wise_experience."):
        assert extract_sql(prose) == "", prose


def test_extract_still_finds_a_real_cte():
    sql = extract_sql(
        "WITH recent AS (SELECT id FROM candidates) SELECT id FROM recent")
    assert sql.startswith("WITH recent AS")


# --- scripted llm ----------------------------------------------------------

def test_scripted_llm_returns_in_order():
    llm = ScriptedLLM(responses=["one", "two"])
    assert llm.complete("s", "u") == "one"
    assert llm.complete("s", "u") == "two"


def test_scripted_llm_repeats_last_when_exhausted():
    """A stuck model is exactly this shape; bounding it is the retry cap's
    job, not the stub's."""
    llm = ScriptedLLM(responses=["only"])
    assert [llm.complete("s", "u") for _ in range(3)] == ["only"] * 3


def test_scripted_llm_can_raise():
    llm = ScriptedLLM(responses=["ok"], raises=[RuntimeError("boom")])
    with pytest.raises(RuntimeError, match="boom"):
        llm.complete("s", "u")


# --- validator: structural -------------------------------------------------

def test_accepts_valid_sql(validator):
    result = validator.validate(
        "SELECT c.id FROM candidates c WHERE c.deleted_at IS NULL")
    assert result.ok, result.errors


def test_rejects_delete_as_fatal(validator):
    result = validator.validate("DELETE FROM candidates WHERE id = 1")
    assert not result.ok and result.fatal


def test_rejects_multiple_statements_as_fatal(validator):
    result = validator.validate("SELECT 1 FROM candidates; DROP TABLE candidates")
    assert not result.ok and result.fatal


def test_rejects_into_outfile(validator):
    result = validator.validate("SELECT id FROM candidates INTO OUTFILE '/tmp/x'")
    assert not result.ok


def test_empty_sql_is_fatal(validator):
    assert validator.validate("").fatal


# --- validator: references -------------------------------------------------

def test_unknown_column_suggests_the_real_one(validator):
    """The suggestion is what makes the repair likely to succeed rather than
    guess again."""
    result = validator.validate("SELECT c.first_name FROM candidates c")
    assert not result.ok
    assert "in_first_name" in result.error_text()


def test_unknown_table_rejected(validator):
    result = validator.validate("SELECT x.id FROM candidate_profiles x")
    assert not result.ok


def test_resolves_table_aliases(validator):
    sql = ("SELECT cp.candidate_id, p.name FROM candidate_project cp "
           "JOIN projects p ON p.id = cp.project_id "
           "WHERE p.deleted_at IS NULL")
    assert validator.validate(sql).ok


def test_cte_columns_are_not_checked(validator):
    sql = ("WITH recent AS (SELECT candidate_id FROM candidate_project) "
           "SELECT r.candidate_id FROM recent r")
    assert validator.validate(sql).ok


def test_derived_table_columns_are_not_checked(validator):
    assert validator.validate(
        "SELECT t.n FROM (SELECT COUNT(*) AS n FROM candidates "
        "WHERE deleted_at IS NULL) t").ok


def test_unqualified_bad_column_is_caught(validator):
    assert not validator.validate("SELECT nonexistent_thing FROM skills").ok


def test_select_alias_reuse_is_allowed(validator):
    sql = ("SELECT COUNT(*) AS n FROM candidates c "
           "WHERE c.deleted_at IS NULL ORDER BY n DESC")
    assert validator.validate(sql).ok


def test_bare_column_is_not_self_certifying(validator):
    """Using alias_or_name here would let every unqualified column vouch for
    itself and silently defeat the whole check."""
    assert not validator.validate("SELECT made_up_column FROM candidates").ok


def test_correlated_subquery_accepted(validator):
    sql = ("SELECT c.id FROM candidates c WHERE c.deleted_at IS NULL "
           "AND EXISTS (SELECT 1 FROM skill_wise_experience swe "
           "WHERE swe.candidate_id = c.id)")
    assert validator.validate(sql).ok, "outer alias in a subquery must resolve"


# --- validator: advisory ---------------------------------------------------

def test_warns_on_select_star(validator):
    result = validator.validate("SELECT * FROM candidates")
    assert any("SELECT *" in w for w in result.warnings)


def test_missing_soft_delete_is_a_repairable_error(validator):
    """A warning let the model drop it run to run - wrong counts, no error."""
    result = validator.validate("SELECT c.id FROM candidates c")
    assert not result.ok and not result.fatal
    assert any("c.deleted_at IS NULL" in e for e in result.errors)


def test_soft_delete_is_checked_per_table(validator):
    """One filter used to satisfy the whole query."""
    result = validator.validate(
        "SELECT c.id FROM candidates c JOIN experiences e "
        "ON e.candidate_id = c.id WHERE c.deleted_at IS NULL")
    assert not result.ok
    assert any("e.deleted_at" in e for e in result.errors)


def test_soft_delete_inside_subquery_and_left_join_on(validator):
    sql = ("SELECT c.id FROM candidates c "
           "LEFT JOIN experiences e ON e.candidate_id = c.id "
           "AND e.deleted_at IS NULL "
           "WHERE c.deleted_at IS NULL AND EXISTS ("
           "SELECT 1 FROM certifications ce WHERE ce.candidate_id = c.id "
           "AND ce.deleted_at IS NULL)")
    assert validator.validate(sql).ok


def test_lookups_are_exempt_from_soft_delete(validator):
    sql = ("SELECT cs.name, COUNT(*) FROM candidate_project cp "
           "JOIN candidate_statuses cs ON cs.id = cp.candidate_status_id "
           "GROUP BY cs.name")
    assert validator.validate(sql).ok


def test_asking_for_deleted_rows_is_allowed(validator):
    assert validator.validate(
        "SELECT c.id FROM candidates c WHERE c.deleted_at IS NOT NULL").ok


def test_warns_on_uncast_text_numeric(validator):
    result = validator.validate(
        "SELECT c.id FROM candidates c "
        "WHERE c.ai_total_experience > 5 AND c.deleted_at IS NULL")
    assert any("CAST" in w for w in result.warnings)


def test_no_cast_warning_when_cast_present(validator):
    result = validator.validate(
        "SELECT c.id FROM candidates c WHERE c.deleted_at IS NULL "
        "AND CAST(c.ai_total_experience AS DECIMAL(20,4)) > 5")
    assert not any("CAST" in w for w in result.warnings)


# --- prompts ---------------------------------------------------------------

def test_question_goes_last():
    """Models weight the tail heavily; the task belongs there so the model
    does not drift into answering an example."""
    prompt = build_generation_prompt("how many candidates", "DDL", "EXAMPLES")
    assert prompt.user.rstrip().endswith("Write the SQL.")
    assert prompt.user.index("=== SCHEMA ===") < prompt.user.index("=== QUESTION ===")


def test_examples_section_omitted_when_empty():
    assert "=== EXAMPLES ===" not in build_generation_prompt("q", "s", "").user


def test_history_sits_after_the_examples():
    """Position is load-bearing. With history ahead of the examples,
    "now only the ones in Bengaluru" produced a standalone city query
    copied verbatim from the candidates_from_city example - models weight
    the tail, and the example was nearer it."""
    prompt = build_generation_prompt("now only the ones in Pune", "DDL",
                                     "EXAMPLES", history_context="EARLIER")
    assert prompt.user.index("EXAMPLES") < prompt.user.index("EARLIER")
    assert prompt.user.index("EARLIER") < prompt.user.index("=== QUESTION ===")


def test_follow_up_gets_a_directive_closing_instruction():
    """The last line is the most attended to, so that is where a follow-up
    is told to modify the previous query rather than start over."""
    prompt = build_generation_prompt("now only the ones in Pune", "DDL", "EX",
                                     history_context="EARLIER")
    assert "CONTINUES the previous one" in prompt.user
    assert prompt.user.rstrip().endswith("Write the SQL.")


def test_standalone_question_gets_no_continuation_instruction():
    prompt = build_generation_prompt("candidates with 5 years of java", "DDL",
                                     "EX", history_context="EARLIER")
    assert "CONTINUES the previous one" not in prompt.user


def test_no_continuation_instruction_without_history():
    prompt = build_generation_prompt("now only the ones in Pune", "DDL", "EX")
    assert "CONTINUES the previous one" not in prompt.user


def test_follow_up_cue_detection():
    from nl2sql.generate.prompt import looks_like_follow_up

    for question in ("now only the ones in Bengaluru", "and just the ones in Pune",
                     "what about London", "of those who knows python",
                     "same but for clients", "excluding contractors"):
        assert looks_like_follow_up(question), question
    for question in ("give me count of cxo level contacts",
                     "candidates with 5+ years of java",
                     "who is in the final interview stage"):
        assert not looks_like_follow_up(question), question


def test_repair_prompt_carries_error_and_sql():
    prompt = build_repair_prompt("q", "s", "SELECT bad FROM t",
                                 "Unknown column 'bad'")
    assert "Unknown column 'bad'" in prompt.user
    assert "SELECT bad FROM t" in prompt.user


def test_repair_prompt_forbids_loosening_filters():
    """Otherwise the model drops filters until something returns, turning
    'no matches' into a confident wrong list."""
    prompt = build_repair_prompt("q", "s", "sql", "err")
    assert "zero rows is a correct query" in prompt.system


def test_repair_prompt_omits_examples():
    prompt = build_repair_prompt("q", "schema", "sql", "err")
    assert "=== EXAMPLES ===" not in prompt.user


def test_token_estimate_grows_with_content():
    small = build_generation_prompt("q", "x")
    large = build_generation_prompt("q", "x" * 4000)
    assert large.estimated_tokens() > small.estimated_tokens()


# --- executor --------------------------------------------------------------

def test_limit_is_injected(executor):
    assert "LIMIT 500" in executor.prepare("SELECT c.id FROM candidates c")


def test_existing_limit_is_respected(executor):
    prepared = executor.prepare("SELECT c.id FROM candidates c LIMIT 10")
    assert "LIMIT 10" in prepared and "LIMIT 500" not in prepared


def test_timeout_hint_added(executor):
    assert "MAX_EXECUTION_TIME(5000)" in executor.prepare("SELECT 1 FROM candidates")


def test_regexp_is_not_rewritten(executor):
    """Round-tripping through sqlglot turns `x REGEXP 'p'` into
    REGEXP_LIKE(), which does not exist before MySQL 8.0.4."""
    prepared = executor.prepare(
        "SELECT c.id FROM candidates c WHERE LOWER(c.in_city) REGEXP 'pune'")
    assert "REGEXP 'pune'" in prepared
    assert "REGEXP_LIKE" not in prepared


def test_trailing_comment_cannot_swallow_the_limit(executor):
    prepared = executor.prepare("SELECT c.id FROM candidates c -- note")
    assert prepared.rstrip().endswith("LIMIT 500")


def test_write_statement_refused(executor):
    with pytest.raises(ValueError, match="non-SELECT"):
        executor.prepare("DELETE FROM candidates")


def test_error_code_extraction():
    class Wrapped(Exception):
        pass
    exc = Wrapped("(pymysql.err.OperationalError) (1054, \"Unknown column\")")
    assert _error_code(exc) == 1054


def test_clean_error_strips_sqlalchemy_noise():
    exc = Exception(
        "(pymysql.err.OperationalError) (1054, \"Unknown column 'x'\")\n"
        "[SQL: SELECT x FROM y]\n[parameters: {}]\n"
        "(Background on this error at: https://sqlalche.me/e/20/e3q8)")
    cleaned = _clean_error(exc)
    assert "Unknown column" in cleaned
    assert "[SQL:" not in cleaned and "Background" not in cleaned


def test_repairable_classification():
    assert is_repairable(1054)   # unknown column
    assert is_repairable(1064)   # syntax
    assert not is_repairable(1045)  # access denied
    assert not is_repairable(3024)  # timeout


def test_unknown_error_code_is_optimistically_repairable():
    """One wasted attempt beats losing a fixable answer."""
    assert is_repairable(9999)
    assert is_repairable(None)