"""
test_observability.py
=====================
Tests for tracing. Two properties matter more than the spans themselves.

NO-OP WHEN OFF. The suite runs offline in ten seconds and a deployment
without a Logfire token must still start. Every helper has to work with
tracing disabled, and no telemetry failure may ever surface as a failure of
the thing being traced.

PRIVACY BY DEFAULT. Logfire exports to a hosted service and this pipeline
handles candidate PII. Result rows are never exported under any setting;
question text and prompts are opt-in. These tests are the guarantee - a
future change that widens the export surface should fail here rather than
be discovered in someone's trace viewer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql import observability as obs
from nl2sql.config import ObservabilitySettings, Settings


@pytest.fixture(autouse=True)
def reset_module_state():
    """Tracing is module-global, so each test starts from a clean slate.

    The root logger is global too, and `configure` is idempotent - so a
    Logfire handler left behind by one test makes a later one see no new
    handler added and fail. Cleaning both directions removes the ordering
    dependence.
    """
    import logging

    def strip_logfire_handlers():
        root = logging.getLogger()
        for handler in list(root.handlers):
            if "Logfire" in type(handler).__name__:
                root.removeHandler(handler)

    before = (obs._logfire, obs._settings)
    obs._logfire, obs._settings = None, None
    strip_logfire_handlers()
    yield
    strip_logfire_handlers()
    obs._logfire, obs._settings = before


# --- disabled behaviour ----------------------------------------------------

def test_disabled_by_default():
    assert Settings().observability.enabled is False
    assert obs.configure(Settings()) is False
    assert obs.is_active() is False


def test_span_is_a_working_no_op_when_off():
    with obs.span("anything", foo=1) as current:
        assert current is None


def test_log_helpers_are_safe_when_off():
    """These fall through to stdlib logging rather than raising."""
    obs.info("hello", n=1)
    obs.warn("careful", n=1)
    obs.error("bad", n=1)


def test_set_attributes_tolerates_a_none_span():
    obs.set_attributes(None, anything=1)


def test_a_broken_tracer_does_not_break_the_traced_code():
    """Telemetry failing is never a reason for a query to fail."""
    class Exploding:
        def span(self, *args, **kwargs):
            raise RuntimeError("exporter down")

    obs._logfire = Exploding()
    with obs.span("boom") as current:
        assert current is None


def test_the_traced_codes_own_errors_pass_through():
    """With tracing on, an HTTP 401 from the model surfaced as "generator
    didn't stop after throw()" - the span swallowed it and yielded again."""
    import contextlib

    class Working:
        def span(self, *args, **kwargs):
            return contextlib.nullcontext("span")

    obs._logfire = Working()
    with pytest.raises(RuntimeError, match="HTTP 401"):
        with obs.span("llm.complete"):
            raise RuntimeError("HTTP 401: unauthorized")


# --- privacy ---------------------------------------------------------------

def test_question_text_is_not_exported_by_default():
    obs._settings = ObservabilitySettings()
    attributes = obs.question_attr("find Priya Sharma's resume")
    assert "question" not in attributes
    # The length is always reported, which correlates a slow trace with a
    # long question without exporting what was asked.
    assert attributes["question_chars"] == len("find Priya Sharma's resume")


def test_question_text_can_be_opted_into():
    obs._settings = ObservabilitySettings(send_question_text=True)
    assert obs.question_attr("who is Priya")["question"] == "who is Priya"


def test_prompts_are_not_exported_by_default():
    """A prompt embeds the mini-DDL, including sampled column values."""
    obs._settings = ObservabilitySettings()
    attributes = obs.prompt_attr("system text", "user text with schema")
    assert "prompt_system" not in attributes and "prompt_user" not in attributes
    assert attributes["prompt_tokens_est"] > 0


def test_prompt_token_estimate_is_always_present():
    """Prompt size is what broke generation on a small model, so it is
    reported whether or not the body is."""
    for flag in (False, True):
        obs._settings = ObservabilitySettings(send_prompts=flag)
        assert "prompt_tokens_est" in obs.prompt_attr("a" * 400, "b" * 400)


def test_sql_is_exported_by_default_but_can_be_turned_off():
    obs._settings = ObservabilitySettings()
    assert obs.sql_attr("SELECT 1")["sql"] == "SELECT 1"
    obs._settings = ObservabilitySettings(send_sql=False)
    off = obs.sql_attr("SELECT 1")
    assert "sql" not in off and off["sql_chars"] == 8


def test_there_is_no_setting_that_exports_rows():
    """Result rows contain resumes and email bodies. The absence of a flag
    is the guarantee - a reviewer can see there is no way to turn it on."""
    fields = set(ObservabilitySettings.model_fields)
    assert not [f for f in fields if "row" in f.lower()]


def test_collections_are_reduced_to_their_length():
    """The blunt instrument behind the per-category controls: the only
    collections in this pipeline are rows, sampled values, and retrieved
    documents, none of which belong in telemetry."""
    rows = [{"id": 1, "resume": "..."}, {"id": 2, "resume": "..."}]
    assert obs._safe(rows) == 2
    assert obs._safe({"a": 1, "b": 2}) == 2
    assert obs._safe(["x"] * 500) == 500


def test_long_strings_are_truncated():
    assert len(obs._safe("x" * 99_000)) < 4100


def test_scalars_pass_through():
    assert obs._safe("candidates") == "candidates"
    assert obs._safe(42) == 42
    assert obs._safe(True) is True


# --- enabled behaviour -----------------------------------------------------

def test_configure_activates_and_is_idempotent():
    settings = Settings(observability=ObservabilitySettings(
        enabled=True, send_to_logfire=False))
    assert obs.configure(settings) is True
    assert obs.is_active() is True
    # A second call must not reconfigure.
    assert obs.configure(settings) is True


def test_spans_nest_under_a_root(capsys):
    settings = Settings(observability=ObservabilitySettings(
        enabled=True, send_to_logfire=False))
    obs.configure(settings)
    with obs.span("nl2sql.ask", thread_id="t"):
        with obs.span("node.link_schema", table_count=3):
            pass
    output = capsys.readouterr().out
    assert "nl2sql.ask" in output
    assert "node.link_schema" in output


def test_span_attributes_are_sanitised_before_export():
    """A stray row list passed as an attribute must not reach the exporter.

    Also covers an attribute named `name`, which collides with
    logfire.span's own positional parameter and raised "got multiple
    values for argument 'name'". A crash inside the tracer is the exact
    failure mode this module exists to prevent, so reserved keys are
    prefixed.
    """
    captured = {}

    import contextlib

    class Recording:
        @contextlib.contextmanager
        def span(self, msg_template, /, **attributes):
            # Mirrors logfire.span, whose first parameter is
            # POSITIONAL-ONLY. An earlier version of this stub declared it
            # as a normal parameter named `name`, which collided with an
            # attribute called `name` and made the test fail for a reason
            # the real API does not have.
            captured.update(attributes)
            yield None

    obs._logfire = Recording()
    with obs.span("x", rows=[{"resume": "long text"}] * 7, name="ok",
                  table_count=3):
        pass
    assert captured["rows"] == 7, "collections reduce to a count"
    assert captured["name"] == "ok", "an attribute may be called 'name'"
    assert captured["table_count"] == 3


# --- LangGraph bridge ------------------------------------------------------

def test_langgraph_bridge_is_off_by_default():
    """LangSmith's instrumentation serialises node inputs and outputs -
    for this graph that is the whole PipelineState, including `rows`. So
    enabling it exports candidate resumes and email bodies, bypassing every
    control in ObservabilitySettings. Off unless explicitly asked for."""
    assert Settings().observability.instrument_langgraph is False


def test_bridge_requires_both_flags(monkeypatch):
    """Tracing on is not enough - the bridge needs its own opt-in, because
    it exports data the other settings forbid."""
    import importlib

    import nl2sql

    for key in ("LANGSMITH_OTEL_ENABLED", "LANGSMITH_OTEL_ONLY",
                "LANGSMITH_TRACING"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NL2SQL_OBS_ENABLED", "true")
    monkeypatch.setenv("NL2SQL_OBS_INSTRUMENT_LANGGRAPH", "false")
    importlib.reload(nl2sql)
    import os
    assert "LANGSMITH_OTEL_ENABLED" not in os.environ

    monkeypatch.setenv("NL2SQL_OBS_INSTRUMENT_LANGGRAPH", "true")
    importlib.reload(nl2sql)
    assert os.environ.get("LANGSMITH_OTEL_ENABLED") == "true"
    # OTEL_ONLY keeps traces away from LangSmith's own cloud, which needs
    # an account this project does not have.
    assert os.environ.get("LANGSMITH_OTEL_ONLY") == "true"


def test_bridge_never_overwrites_a_deliberate_setting(monkeypatch):
    import importlib

    import nl2sql

    monkeypatch.setenv("NL2SQL_OBS_ENABLED", "true")
    monkeypatch.setenv("NL2SQL_OBS_INSTRUMENT_LANGGRAPH", "true")
    monkeypatch.setenv("LANGSMITH_OTEL_ONLY", "false")
    importlib.reload(nl2sql)
    import os
    assert os.environ["LANGSMITH_OTEL_ONLY"] == "false"


# --- stdlib logging capture ------------------------------------------------

def test_logging_capture_adds_a_handler_without_removing_others():
    """The Logfire docs show basicConfig(handlers=[...]), which REPLACES
    existing handlers - console output would disappear. Losing console logs
    to gain UI logs is not a trade anyone asked for."""
    import logging

    root = logging.getLogger()
    console = logging.StreamHandler()
    root.addHandler(console)
    try:
        obs.configure(Settings(observability=ObservabilitySettings(
            enabled=True, send_to_logfire=False, capture_logging=True,
            instrument_system_metrics=False)))
        assert console in root.handlers, "the console handler survived"
        assert any("Logfire" in type(h).__name__ for h in root.handlers), \
            "a Logfire handler was added"
    finally:
        root.removeHandler(console)


def test_logging_capture_is_idempotent():
    """configure() may be called more than once; duplicate handlers mean
    duplicate log lines."""
    import logging

    root = logging.getLogger()
    settings = Settings(observability=ObservabilitySettings(
        enabled=True, send_to_logfire=False, capture_logging=True,
        instrument_system_metrics=False))
    try:
        obs.configure(settings)
        after_first = len([h for h in root.handlers
                           if "Logfire" in type(h).__name__])
        obs._logfire = None          # force a reconfigure
        obs.configure(settings)
        after_second = len([h for h in root.handlers
                            if "Logfire" in type(h).__name__])
        assert after_first == after_second == 1
    finally:
        for handler in list(root.handlers):
            if "Logfire" in type(handler).__name__:
                root.removeHandler(handler)


# --- settings loading ------------------------------------------------------

def test_every_nested_group_reads_the_env_file(tmp_path, monkeypatch):
    """A nested BaseSettings built via `default_factory` constructs itself
    with its OWN model_config, so it does not inherit the parent's
    `env_file` - it reads the process environment and nothing else.

    That worked by accident for most fields and then failed for one group:
    `observability.enabled` came back False while NL2SQL_OBS_ENABLED=true
    sat plainly in .env, and the tracing looked broken when the wiring was
    fine. Every group now declares env_file explicitly.
    """
    import importlib

    env = tmp_path / "probe.env"
    env.write_text("NL2SQL_OBS_ENABLED=true\n"
                   "NL2SQL_DB_ROW_LIMIT=123\n"
                   "NL2SQL_RETRIEVAL_MAX_TABLES=9\n"
                   "NL2SQL_FEWSHOT_TOP_K=1\n")
    monkeypatch.setenv("NL2SQL_ENV_FILE", str(env))

    import nl2sql.config
    importlib.reload(nl2sql.config)
    try:
        loaded = nl2sql.config.Settings()
        assert loaded.observability.enabled is True
        assert loaded.database.row_limit == 123
        assert loaded.retrieval.max_tables == 9
        assert loaded.fewshot.top_k == 1
    finally:
        monkeypatch.delenv("NL2SQL_ENV_FILE", raising=False)
        importlib.reload(nl2sql.config)