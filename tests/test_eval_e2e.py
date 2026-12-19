"""Result matching in scripts/eval_e2e.py - the scorer every eval number
depends on, so a bug here misreports the model rather than failing loudly."""

from __future__ import annotations

import importlib.util
from decimal import Decimal
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "eval_e2e", Path(__file__).resolve().parents[1] / "scripts" / "eval_e2e.py")
assert _SPEC and _SPEC.loader
eval_e2e = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(eval_e2e)

normalize = eval_e2e.normalize
results_match = eval_e2e.results_match


def rows(*raw):
    return [tuple(normalize(v) for v in row) for row in raw]


def test_scalar_ignores_numeric_representation():
    ok, _ = results_match(rows((Decimal("5.9900"),)), rows(("5.99",)),
                          "multiset")
    assert ok


def test_extra_predicted_columns_are_allowed():
    gold = rows((1,), (2,))
    pred = rows((2, "Asha", "Pune"), (1, "Ravi", "Delhi"))
    assert results_match(gold, pred, "set")[0]


def test_set_mode_ignores_duplicates_multiset_does_not():
    gold = rows((1,), (2,))
    pred = rows((1,), (1,), (2,))
    assert results_match(gold, pred, "set")[0]
    assert not results_match(gold, pred, "multiset")[0]


def test_label_count_pairs_must_line_up():
    gold = rows(("hired", 5), ("benchmark", 9))
    swapped = rows(("hired", 9), ("benchmark", 5))
    assert not results_match(gold, swapped, "multiset")[0]
    reordered = rows((9, "Benchmark"), (5, "Hired"))
    assert results_match(gold, reordered, "multiset")[0]


def test_empty_gold_needs_empty_prediction():
    assert results_match([], [], "set")[0]
    assert not results_match([], rows((1,)), "set")[0]


def test_wrong_count_fails():
    ok, reason = results_match(rows((135,)), rows((69,)), "multiset")
    assert not ok and reason


def test_read_only_check():
    assert eval_e2e.is_read_only("SELECT 1")
    assert not eval_e2e.is_read_only("DELETE FROM candidates")
