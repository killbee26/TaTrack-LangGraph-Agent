"""
dump_schema.py
==============
Snapshot the live database structure into `reference/physical_schema.json`.

    python scripts/dump_schema.py
    python scripts/dump_schema.py --url "mysql+pymysql://u:p@host:3306/db?sql_mode="

Why a snapshot rather than live introspection
---------------------------------------------
Validation runs at startup and at index-build time, and both need to know
what the database actually contains. Doing that by introspecting live would
mean every process start opens a connection and reads INFORMATION_SCHEMA -
slow, and it makes the API refuse to boot whenever MySQL is briefly
unreachable.

A committed snapshot also makes drift VISIBLE. Regenerating produces a diff
in version control showing exactly which columns appeared or vanished,
which is the moment to update the dictionary - rather than discovering it
later as a query that silently returns nothing.

The trade-off is that a stale snapshot validates against yesterday's
database. Re-run this after any migration; it takes seconds.

Structure only, never data
--------------------------
This reads INFORMATION_SCHEMA: table names, column names, types,
nullability, keys. It never selects a row, so no value from any column -
including credentials - can reach the file. Sampling values is the
profiler's job, and that one skips credential columns explicitly.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.config import load_settings


def dump(engine, database: str) -> dict:
    """Read structure from INFORMATION_SCHEMA."""
    from sqlalchemy import text as sa_text

    out: dict = {
        "database": database,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tables": {},
    }

    with engine.connect() as connection:
        columns = connection.execute(sa_text("""
            SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE, COLUMN_TYPE,
                   IS_NULLABLE, COLUMN_KEY, COLUMN_DEFAULT, EXTRA
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA = :db
            ORDER BY TABLE_NAME, ORDINAL_POSITION
        """), {"db": database}).fetchall()

        for row in columns:
            table_name = row[0]
            table = out["tables"].setdefault(
                table_name, {"columns": {}, "primary_key": [],
                             "foreign_keys": []})
            table["columns"][row[1]] = {
                "data_type": row[2],
                "column_type": row[3],
                "nullable": row[4] == "YES",
                "key": row[5] or "",
                "default": row[6],
                "extra": row[7] or "",
            }
            if row[5] == "PRI":
                table["primary_key"].append(row[1])

        # Declared foreign keys. Worth capturing even though the dictionary
        # records joins by hand: a diff between the two is the fastest way
        # to spot a relationship nobody documented. Note that this schema
        # relies mostly on convention rather than declared constraints, so
        # this list is usually shorter than the real relationship set - the
        # dictionary's `references` markers remain the source of truth.
        keys = connection.execute(sa_text("""
            SELECT TABLE_NAME, COLUMN_NAME,
                   REFERENCED_TABLE_NAME, REFERENCED_COLUMN_NAME
            FROM INFORMATION_SCHEMA.KEY_COLUMN_USAGE
            WHERE TABLE_SCHEMA = :db AND REFERENCED_TABLE_NAME IS NOT NULL
            ORDER BY TABLE_NAME, COLUMN_NAME
        """), {"db": database}).fetchall()

        for table_name, column, ref_table, ref_column in keys:
            if table_name in out["tables"]:
                out["tables"][table_name]["foreign_keys"].append({
                    "column": column,
                    "references": f"{ref_table}.{ref_column}",
                })

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=None, help="overrides settings")
    parser.add_argument("--out", default=None)
    parser.add_argument("--check", action="store_true",
                        help="compare against the existing file and report "
                             "drift without writing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    settings = load_settings()
    url = args.url or settings.database.url
    if not url:
        print("No database URL. Set NL2SQL_DB_URL or pass --url.",
              file=sys.stderr)
        sys.exit(1)

    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url

    engine = create_engine(url, pool_pre_ping=True)
    database = make_url(url).database
    if not database:
        print("Could not determine the database name from the URL.",
              file=sys.stderr)
        sys.exit(1)

    fresh = dump(engine, database)
    out_path = Path(args.out or settings.reference_schema)

    total_columns = sum(len(t["columns"]) for t in fresh["tables"].values())
    print(f"{len(fresh['tables'])} tables, {total_columns} columns")

    if args.check:
        if not out_path.exists():
            print(f"No existing {out_path} to compare against.")
            sys.exit(1)
        existing = json.loads(out_path.read_text())
        drift = _diff(existing, fresh)
        if not drift:
            print(f"{out_path} is up to date.")
            return
        print(f"\n{len(drift)} difference(s) against {out_path}:")
        for line in drift:
            print(f"  {line}")
        print("\nRe-run without --check to update, then review the dictionary "
              "for anything that moved.")
        sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fresh, indent=2, default=str))
    print(f"Wrote {out_path}")
    print("\nNext: python scripts/build_index.py  (validation runs there, and "
          "again at service startup)")


def _diff(old: dict, new: dict) -> list[str]:
    """Human-readable drift, ordered by how much it matters.

    A REMOVED column is the dangerous one: the dictionary may still describe
    it, so it can be embedded, retrieved, and put into a query that then
    fails or silently returns nothing.
    """
    lines: list[str] = []
    old_tables, new_tables = old.get("tables", {}), new.get("tables", {})

    for name in sorted(set(old_tables) - set(new_tables)):
        lines.append(f"REMOVED table {name}")
    for name in sorted(set(new_tables) - set(old_tables)):
        lines.append(f"added table   {name}")

    for name in sorted(set(old_tables) & set(new_tables)):
        old_columns = set(old_tables[name].get("columns", {}))
        new_columns = set(new_tables[name].get("columns", {}))
        for column in sorted(old_columns - new_columns):
            lines.append(f"REMOVED column {name}.{column}")
        for column in sorted(new_columns - old_columns):
            lines.append(f"added column   {name}.{column}")
        for column in sorted(old_columns & new_columns):
            before = old_tables[name]["columns"][column].get("column_type")
            after = new_tables[name]["columns"][column].get("column_type")
            if before != after:
                lines.append(f"type changed   {name}.{column}: "
                             f"{before} -> {after}")
    return lines


if __name__ == "__main__":
    main()