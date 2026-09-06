"""
conftest.py
===========
Makes the test suite hermetic.

The problem this solves
-----------------------
`Settings` reads `.env` and the process environment, which is correct for
the application and wrong for tests. Without isolation the suite picks up
whatever the developer happens to have configured, so a test can pass on
one machine and fail on another for reasons unrelated to the code.

That is not hypothetical: `test_health_reports_degradation_honestly`
asserted that /health reports "no database configured", which held on a
machine with no `.env` and failed on one with a real `NL2SQL_DB_URL`. The
test was fine; the ambient environment leaked in.

Worse, an un-isolated suite can reach real infrastructure. A test that
constructs `Settings()` and builds an executor would open a connection to
whatever `NL2SQL_DB_URL` points at - which on a laptop mid-setup is a
production-shaped database.

What this does
--------------
Clears every `NL2SQL_*` variable and points `env_file` at a path that does
not exist, for the whole session. Tests that want a setting pass it
explicitly, which also makes each test's assumptions visible in the test
rather than implied by the machine.

Two escape hatches remain, both opt-in and both read directly rather than
through `Settings`:

  NL2SQL_TEST_PG_DSN   enables the pgvector integration tests
  HF_HOME              honoured so a warm model cache is still found
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

#: Read before the environment is scrubbed, so integration tests can still
#: find their opt-in database.
_PRESERVED = {
    key: os.environ.get(key)
    for key in ("NL2SQL_TEST_PG_DSN", "HF_HOME", "HF_TOKEN",
                "TRANSFORMERS_CACHE")
}


@pytest.fixture(scope="session", autouse=True)
def isolate_environment():
    """Strip NL2SQL_* config for the whole session."""
    removed = {key: value for key, value in os.environ.items()
               if key.startswith("NL2SQL_")}
    for key in removed:
        del os.environ[key]

    for key, value in _PRESERVED.items():
        if value is not None:
            os.environ[key] = value

    # Point EVERY settings group at a file that cannot exist, so a `.env`
    # in the repo root is not read. Set before the config module is
    # imported, because each group captures the path into its model_config
    # at class-definition time.
    #
    # Patching only the root Settings was not enough: nested groups declare
    # their own `env_file`, which is what made `observability.enabled` read
    # from `.env` in the first place.
    missing = str(Path(__file__).parent / ".env.does-not-exist")
    os.environ["NL2SQL_ENV_FILE"] = missing

    import importlib

    import nl2sql.config
    importlib.reload(nl2sql.config)

    try:
        yield
    finally:
        os.environ.pop("NL2SQL_ENV_FILE", None)
        for key, value in removed.items():
            os.environ[key] = value
        importlib.reload(nl2sql.config)


@pytest.fixture(scope="session")
def test_pg_dsn() -> str | None:
    """The opt-in Postgres for integration tests, or None."""
    return _PRESERVED.get("NL2SQL_TEST_PG_DSN")