"""
validator.py
============
Static validation of generated SQL against the dictionary, before execution.

This is the anti-hallucination boundary. The dictionary is guaranteed to
match the real database; this module guarantees generated SQL references
only what the dictionary contains. Together they turn a hallucinated column
into a caught error with a useful message, rather than a MySQL "Unknown
column" - or worse, a plausible wrong answer when the model picks a real
column meaning something else.

Why static, before execution
----------------------------
A hallucinated column caught here produces

    Column `first_name` does not exist on table `candidates`.
    Did you mean: `in_first_name`.

The same query sent to MySQL produces `1054 Unknown column 'c.first_name'`,
which names the problem but not the remedy. The suggestion is what makes the
repair likely to succeed rather than guess again. Static checking also costs
no round trip and cannot lock a table.

Three classes of check
----------------------
STRUCTURAL   one statement, and a SELECT. Rejects INSERT / UPDATE / DELETE /
             DROP / TRUNCATE / ALTER / GRANT, multiple statements, and INTO
             OUTFILE. FATAL - no repair attempt, because a model that
             returned a DELETE will not talk itself into a SELECT.

REFERENCE    tables exist; qualified columns exist on the table their alias
             resolves to. Repairable.

SOFT DELETE  every non-lookup table with `deleted_at` carries
             `<alias>.deleted_at IS NULL`. Repairable.

ADVISORY     SELECT *, an uncast comparison on a text numeric. Reported, not
             blocking.

Alias resolution, and a deliberate imprecision
----------------------------------------------
All aliases collapse into one flat map rather than modelling scope. That
accepts a class of false NEGATIVE - a column valid in one subquery but
referenced from another would pass - in exchange for never producing a
false POSITIVE on valid correlated SQL. False positives are the expensive
failure: they reject correct queries and send the repair loop in circles.

Unqualified columns are checked against the union of tables in scope, which
is looser than MySQL's own ambiguity rules. The job here is catching
hallucinations, not reimplementing the parser.
"""

from __future__ import annotations

import logging
import re
from difflib import get_close_matches
from typing import Optional

import sqlglot
from sqlglot import exp

from ..models import ColumnRole, ValidationResult
from ..schema.dictionary import DataDictionary

logger = logging.getLogger(__name__)

_FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create,
    exp.Alter, exp.TruncateTable, exp.Grant,
)


class SqlValidator:
    """Validates generated SQL against the dictionary."""

    def __init__(self, dictionary: DataDictionary, dialect: str = "mysql"):
        self.dictionary = dictionary
        self.dialect = dialect

    # ------------------------------------------------------------------

    def validate(self, sql: str) -> ValidationResult:
        if not sql or not sql.strip():
            return ValidationResult(
                ok=False, fatal=True,
                errors=["Empty SQL - the model returned no statement."])

        try:
            statements = [s for s in sqlglot.parse(sql, dialect=self.dialect)
                          if s is not None]
        except Exception as exc:
            return ValidationResult(ok=False,
                                    errors=[f"SQL failed to parse: {exc}"])

        if not statements:
            return ValidationResult(ok=False, fatal=True,
                                    errors=["No parseable statement found."])
        if len(statements) > 1:
            return ValidationResult(
                ok=False, fatal=True,
                errors=[f"Expected exactly one statement, got "
                        f"{len(statements)}. Multiple statements are not "
                        "allowed."])

        tree = statements[0]
        structural = self._check_structural(tree)
        if structural is not None:
            return structural

        result = ValidationResult(ok=True,
                                  normalized_sql=tree.sql(dialect=self.dialect))
        alias_map, synthetic, real_tables = self._resolve_aliases(tree)
        result.tables_used = sorted(real_tables)

        for table_name in sorted(real_tables):
            if table_name not in self.dictionary.tables:
                result.errors.append(
                    f"Table `{table_name}` does not exist. Tables in this "
                    f"schema include: {self._suggest_tables(table_name)}")

        self._check_columns(tree, alias_map, synthetic, real_tables, result)
        self._check_soft_delete(tree, synthetic, result)
        self._check_advisory(tree, real_tables, result)
        result.ok = not result.errors
        return result

    # ------------------------------------------------------------------

    def _check_structural(self, tree: exp.Expression) -> Optional[ValidationResult]:
        for node_type in _FORBIDDEN_NODES:
            if any(True for _ in tree.find_all(node_type)):
                return ValidationResult(
                    ok=False, fatal=True,
                    errors=[f"{node_type.__name__.upper()} is not allowed. "
                            "Only SELECT statements may be generated."])

        if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect,
                                 exp.Except, exp.Subquery, exp.With)):
            return ValidationResult(
                ok=False, fatal=True,
                errors=[f"Statement root is {type(tree).__name__}, expected "
                        "a SELECT."])

        if re.search(r"\bINTO\s+(OUT|DUMP)FILE\b",
                     tree.sql(dialect=self.dialect), re.I):
            return ValidationResult(
                ok=False, fatal=True,
                errors=["INTO OUTFILE / DUMPFILE is not allowed."])
        return None

    # ------------------------------------------------------------------

    def _resolve_aliases(self, tree: exp.Expression
                         ) -> tuple[dict[str, str], set[str], set[str]]:
        alias_map: dict[str, str] = {}
        synthetic: set[str] = set()
        real_tables: set[str] = set()

        for cte in tree.find_all(exp.CTE):
            if cte.alias_or_name:
                synthetic.add(cte.alias_or_name)
        for subquery in tree.find_all(exp.Subquery):
            if subquery.alias_or_name:
                synthetic.add(subquery.alias_or_name)

        for table in tree.find_all(exp.Table):
            name = table.name
            if not name:
                continue
            if name in synthetic:
                # A reference to a CTE, not a physical table.
                if table.alias:
                    synthetic.add(table.alias)
                continue
            real_tables.add(name)
            alias_map[name] = name
            if table.alias:
                alias_map[table.alias] = name
        return alias_map, synthetic, real_tables

    def _check_columns(self, tree: exp.Expression, alias_map: dict[str, str],
                       synthetic: set[str], real_tables: set[str],
                       result: ValidationResult) -> None:
        # Only genuine `AS` aliases count. Using alias_or_name here would
        # return a bare column's own name, making every unqualified column
        # self-certifying and defeating the check entirely.
        select_aliases: set[str] = set()
        for select in tree.find_all(exp.Select):
            for projection in select.expressions:
                if isinstance(projection, exp.Alias) and projection.alias:
                    select_aliases.add(projection.alias)

        reported: set[str] = set()

        for column in tree.find_all(exp.Column):
            name = column.name
            if not name or name == "*":
                continue
            qualifier = column.table

            if qualifier:
                if qualifier in synthetic:
                    continue
                real_table = alias_map.get(qualifier)
                if real_table is None:
                    key = f"{qualifier}.{name}"
                    if key not in reported:
                        reported.add(key)
                        result.errors.append(
                            f"`{qualifier}` in `{key}` is not a table or "
                            "alias declared in this query's FROM/JOIN "
                            "clauses.")
                    continue
                spec = self.dictionary.tables.get(real_table)
                if spec is None:
                    continue
                if name not in spec.columns:
                    key = f"{real_table}.{name}"
                    if key not in reported:
                        reported.add(key)
                        result.errors.append(
                            f"Column `{name}` does not exist on table "
                            f"`{real_table}`. "
                            f"{self._suggest_columns(real_table, name)}")
            else:
                if name in select_aliases:
                    continue
                candidates = [self.dictionary.tables[t] for t in real_tables
                              if t in self.dictionary.tables]
                if not candidates:
                    continue
                if not any(name in spec.columns for spec in candidates):
                    if name not in reported:
                        reported.add(name)
                        result.errors.append(
                            f"Column `{name}` does not exist on any table in "
                            f"scope ({', '.join(sorted(real_tables))}).")

    def _check_soft_delete(self, tree: exp.Expression, synthetic: set[str],
                           result: ValidationResult) -> None:
        """Every business table with `deleted_at` needs `deleted_at IS NULL`.

        This used to be an advisory warning, satisfied by ANY such filter
        anywhere in the query. The prompt states the rule, the schema block
        lists it under "Always apply", and the closing line repeats it - and
        an eval run still showed the model dropping it on `users`,
        `candidates` and `contacts` from one run to the next. A wrong count
        with no error is the worst outcome this pipeline has, so it is now a
        repairable error naming the exact predicate to add.

        Checked per table OCCURRENCE, by alias. Lookups are exempt: a
        soft-deleted status row still names the stage of the rows that use
        it. `<alias>.deleted_at IS NOT NULL` counts as deliberate - the
        question asked about deleted records.
        """
        reported: set[str] = set()
        for table in tree.find_all(exp.Table):
            name = table.name
            if not name or name in synthetic:
                continue
            spec = self.dictionary.tables.get(name)
            if (spec is None or "deleted_at" not in spec.columns
                    or self.dictionary.is_lookup(name)):
                continue
            alias = table.alias_or_name
            if alias in reported or self._filters_deleted(tree, table, alias):
                continue
            reported.add(alias)
            label = name if alias == name else f"{name} AS {alias}"
            result.errors.append(
                f"`{label}` is missing `{alias}.deleted_at IS NULL`. Every "
                "non-lookup table with a deleted_at column needs it, or "
                "soft-deleted rows are counted. For a LEFT JOIN put it in "
                "the ON clause; for a table inside a subquery put it inside "
                "that subquery.")

    @staticmethod
    def _filters_deleted(tree: exp.Expression, table: exp.Table,
                         alias: str) -> bool:
        scope = table.find_ancestor(exp.Select)
        scope_tables = ([t for t in scope.find_all(exp.Table)
                         if t.find_ancestor(exp.Select) is scope]
                        if scope is not None else [])
        for check in tree.find_all(exp.Is):
            column = check.this
            if not (isinstance(column, exp.Column)
                    and column.name.lower() == "deleted_at"
                    and isinstance(check.expression, exp.Null)):
                continue
            qualifier = column.table
            if qualifier:
                if qualifier.lower() == alias.lower():
                    return True
            elif (len(scope_tables) == 1
                  and check.find_ancestor(exp.Select) is scope):
                return True
        return False

    def _check_advisory(self, tree: exp.Expression, real_tables: set[str],
                        result: ValidationResult) -> None:
        sql_text = tree.sql(dialect=self.dialect)

        if any(True for _ in tree.find_all(exp.Star)):
            result.warnings.append(
                "Query uses SELECT * - returns every column including large "
                "text blobs. Prefer an explicit column list.")

        for table_name in sorted(real_tables):
            spec = self.dictionary.tables.get(table_name)
            if spec is None:
                continue
            for column in spec.columns.values():
                if not column.cast_to:
                    continue
                if not re.search(rf"\b{re.escape(column.name)}\b", sql_text, re.I):
                    continue
                if not re.search(
                        rf"CAST\s*\(\s*(?:\w+\.)?{re.escape(column.name)}\b",
                        sql_text, re.I):
                    result.warnings.append(
                        f"`{table_name}.{column.name}` is stored as text and "
                        "is used without CAST. Numeric comparison on it "
                        "sorts '10' below '5'.")

    # ------------------------------------------------------------------

    def _suggest_tables(self, wrong: str, limit: int = 6) -> str:
        names = sorted(self.dictionary.tables)
        close = [n for n in names if _similar(wrong, n)]
        return ", ".join(f"`{n}`" for n in (close or names)[:limit])

    def _suggest_columns(self, table: str, wrong: str, limit: int = 8) -> str:
        spec = self.dictionary.tables.get(table)
        if spec is None:
            return ""
        names = [c.name for c in spec.columns.values()
                 if c.role is not ColumnRole.SYSTEM]
        close = [n for n in names if _similar(wrong, n)]
        picked = (close or names)[:limit]
        if not picked:
            return ""
        label = "Did you mean" if close else f"Columns on `{table}` include"
        return f"{label}: " + ", ".join(f"`{n}`" for n in picked) + "."


def _similar(a: str, b: str) -> bool:
    """Cheap fuzzy match for suggestions.

    Substring and shared-prefix rather than edit distance, deliberately: the
    common model error is a plausible synonym (`first_name` for
    `in_first_name`, `company` for `current_company`), which substring
    catches and Levenshtein often does not.
    """
    a, b = a.lower(), b.lower()
    if a in b or b in a:
        return True
    if len(a) > 3 and len(b) > 3 and a[:4] == b[:4]:
        return True
    return bool(get_close_matches(a, [b], n=1, cutoff=0.8))