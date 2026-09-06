"""Diagnose why tracing is not active. Run from the repo root."""
import os, sys
sys.path.insert(0, ".")

print("=" * 62)
print("1. Is the new __init__.py in place?")
import nl2sql
print("   nl2sql.__version__ =", getattr(nl2sql, "__version__", "MISSING"))
print("   has _enable_langgraph_tracing:",
      hasattr(nl2sql, "_enable_langgraph_tracing"))

print("\n2. Is .env being read?")
from nl2sql.config import load_settings
s = load_settings()
o = s.observability
print("   NL2SQL_OBS_ENABLED (raw env) =", os.environ.get("NL2SQL_OBS_ENABLED"))
print("   settings.observability.enabled =", o.enabled)
print("   send_to_logfire =", o.send_to_logfire)
print("   capture_logging =", getattr(o, "capture_logging", "FIELD MISSING"))
print("   token set =", o.token is not None)

print("\n3. Is logfire installed?")
try:
    import logfire
    import importlib.metadata as m
    print("   logfire", m.version("logfire"))
except ImportError as e:
    print("   NOT INSTALLED:", e)

print("\n4. Does a logfire credentials file exist?")
from pathlib import Path
for p in (Path(".logfire/default.toml"), Path.home() / ".logfire/default.toml"):
    print(f"   {p}: {'yes' if p.exists() else 'no'}")

print("\n5. Does the new observability module have what it needs?")
from nl2sql import observability as obs
for name in ("configure", "span", "is_active", "_capture_stdlib_logging"):
    print(f"   {name}:", hasattr(obs, name))

print("\n6. Calling configure()...")
active = obs.configure(s)
print("   configure() returned:", active)
print("   obs.is_active():", obs.is_active())

print("\n7. Emitting a span and a log line:")
import logging
logging.getLogger("nl2sql.diag").warning("DIAG: this should appear")
with obs.span("diag.root", table_count=3):
    with obs.span("diag.child"):
        pass
print("\n(if nothing appeared between 7 and here, console export is off)")
print("=" * 62)