"""
test_summarize.py
==================
Tests for the summarisation module.

Two properties matter most. It streams incrementally (that is the entire
point - a user watching a 3-second summary generate feels the app respond
immediately, versus waiting 3 seconds for the paragraph to appear whole).
And a generation failure never turns a successful query into a failed
response - the row count alone is always a valid fallback.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.generate.llm import ScriptedLLM
from nl2sql.generate.summarize import (
    build_summary_prompt, stream_summary, summary_text,
)

ROWS = [
    {"id": 1, "in_first_name": "Priya", "in_city": "Bengaluru"},
    {"id": 2, "in_first_name": "Rahul", "in_city": "Pune"},
]
COLUMNS = ["id", "in_first_name", "in_city"]


# --- prompt assembly ---------------------------------------------------

def test_empty_result_prompt_says_zero_rows():
    prompt = build_summary_prompt("count of hired candidates", "SELECT ...",
                                  COLUMNS, [], 0, empty=True)
    assert "ZERO rows" in prompt.user


def test_non_empty_prompt_includes_actual_row_values():
    """Grounding: the summary should be able to cite real values, not stay
    at 'here are your N results'."""
    prompt = build_summary_prompt("candidates in Bengaluru", "SELECT ...",
                                  COLUMNS, ROWS, 2, empty=False)
    assert "Priya" in prompt.user and "Bengaluru" in prompt.user


def test_prompt_flags_sampling_above_the_row_cap():
    """A model summarising 2000 rows from a sample of 40 needs to know it
    is sampling, or it states a sample fact as if it held for all 2000."""
    many = [{"id": i} for i in range(200)]
    prompt = build_summary_prompt("q", "sql", ["id"], many, 200, empty=False)
    assert "SAMPLE" in prompt.user
    assert "200" in prompt.user


def test_prompt_does_not_claim_sampling_when_it_is_not():
    prompt = build_summary_prompt("q", "sql", COLUMNS, ROWS, 2, empty=False)
    assert "SAMPLE" not in prompt.user
    assert "All rows are shown" in prompt.user


def test_row_dict_only_includes_declared_columns():
    """A row might carry extra keys the query did not select for display;
    only the declared columns should reach the prompt."""
    dirty_rows = [{"id": 1, "in_first_name": "Priya", "internal_flag": True}]
    prompt = build_summary_prompt("q", "sql", ["id", "in_first_name"],
                                  dirty_rows, 1, empty=False)
    assert "internal_flag" not in prompt.user


# --- streaming -----------------------------------------------------------

def test_stream_yields_multiple_chunks():
    """The entire point is incremental output - a single chunk defeats it."""
    llm = ScriptedLLM(["Found 2 candidates in Bengaluru and Pune."])
    chunks = list(stream_summary(llm, "q", "sql", COLUMNS, ROWS, 2, False))
    assert len(chunks) > 1
    assert "".join(chunks) == "Found 2 candidates in Bengaluru and Pune."


def test_stream_concatenates_to_the_full_text():
    llm = ScriptedLLM(["A short summary here."])
    result = summary_text(llm, "q", "sql", COLUMNS, ROWS, 2, False)
    assert result.text == "A short summary here."
    assert not result.fallback


def test_llm_failure_yields_a_fallback_not_an_exception():
    """A query that succeeded must not become a failed response because the
    sentence on top of it could not be generated."""
    llm = ScriptedLLM(responses=["unused"], raises=[RuntimeError("LM Studio down")])
    chunks = list(stream_summary(llm, "q", "sql", COLUMNS, ROWS, 2, False))
    assert chunks == ["Found 2 matching records."]


def test_fallback_pluralises_correctly():
    llm = ScriptedLLM(raises=[RuntimeError("down")])
    one = list(stream_summary(llm, "q", "s", COLUMNS, ROWS[:1], 1, False))
    assert one == ["Found 1 matching record."]


def test_fallback_on_empty_result():
    llm = ScriptedLLM(raises=[RuntimeError("down")])
    chunks = list(stream_summary(llm, "q", "s", COLUMNS, [], 0, True))
    assert chunks == ["No records matched this query."]


def test_summary_text_flags_fallback_use():
    llm = ScriptedLLM(raises=[RuntimeError("down")])
    result = summary_text(llm, "q", "s", COLUMNS, ROWS, 2, False)
    assert result.fallback is True


def test_empty_stream_from_llm_yields_nothing():
    llm = ScriptedLLM([""])
    assert list(stream_summary(llm, "q", "s", COLUMNS, ROWS, 2, False)) == []