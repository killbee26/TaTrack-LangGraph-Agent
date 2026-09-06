"""
profile_db.py
=============
Sample the live database so documents can carry real values and real types.

    python scripts/profile_db.py
    python scripts/profile_db.py --url "mysql+pymysql://u:p@host:3306/db?sql_mode="

`?sql_mode=` is no longer needed. Earlier versions required it because the
sampling query compared every column to '' to drop blank strings, which is
invalid against a DATE or TIMESTAMP and failed under strict mode with
`1525 Incorrect DATE value`. Blanks are filtered in Python now.

Credential safety
-----------------
Columns matching `system_column_patterns` are skipped before any query is
built - not read and discarded, never read. The count is printed so it can
be checked against expectations; on this schema it should be 17.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nl2sql.config import load_settings
from nl2sql.schema.dictionary import DataDictionary
from nl2sql.schema.profile import DatabaseProfiler, write_profile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=None, help="overrides settings")
    parser.add_argument("--out", default=None)
    parser.add_argument("--tables", nargs="*", default=None,
                        help="limit to these tables")
    parser.add_argument("--scan-limit", type=int, default=50_000)
    parser.add_argument("--sample-limit", type=int, default=50)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    settings = load_settings()
    url = args.url or settings.database.url
    if not url:
        print("No database URL. Set NL2SQL_DB_URL or pass --url.",
              file=sys.stderr)
        sys.exit(1)
    if "sql_mode=" in url:
        print("note: the URL sets sql_mode. That workaround is no longer "
              "needed - the sampling query no longer compares typed columns "
              "to ''. Leaving it on weakens strict-mode checks for every "
              "query on this connection.", file=sys.stderr)

    from sqlalchemy import create_engine
    engine = create_engine(url, pool_pre_ping=True)

    dictionary = DataDictionary.load(settings.dictionary_glob)
    profiler = DatabaseProfiler(engine, dictionary,
                                scan_limit=args.scan_limit,
                                sample_limit=args.sample_limit)
    profile = profiler.profile(args.tables)

    out = args.out or settings.profile_path
    write_profile(profile, out)
    print(f"\nWrote {out}\n")
    print(profiler.report.render())
    print("\nNext: python scripts/build_index.py")


if __name__ == "__main__":
    main()