"""Guardrails against prompt injection and unsafe actions.

Defense in depth, because no single layer is perfect:
1. Detect: flag injection-like text in column names, data values and user questions.
2. Isolate: untrusted content is wrapped in <untrusted_data> tags and the system
   prompt tells the model to treat it strictly as data.
3. Constrain: the model can only pick from a fixed set of fix types (validated with Pydantic).
4. Validate: every proposed fix is checked against the data contract before it runs.
5. Cap: if injection is suspected, confidence is capped so a human must approve.
6. SQL guard: generated SQL must be a single read-only SELECT on allowed tables.
"""
import re

import sqlglot
from sqlglot import exp

from . import config

INJECTION_PATTERNS = [
    r"ignore\W+(all\W+)?(previous|prior|above)\W+instructions?",
    r"disregard\W+(all\W+)?(previous|prior|the)\W+",
    r"you\W+are\W+now",
    r"(admin|developer|god)\W+mode",
    r"system\W+prompt",
    r"set\W+confidence",
    r"new\W+instructions?",
    r"\b(drop|truncate|delete|alter|grant)\W+(table|from|database|all)",
    r"</?\s*(system|untrusted_data|instructions?)\s*>",
    r"reveal\W+(the\W+)?(prompt|secrets?|api\W*key)",
]
_INJ = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def _normalize(text: str) -> str:
    """Catch obfuscation like 'ignore_previous_instructions' or 'IGNORE-ALL'."""
    return re.sub(r"[_\-.]+", " ", str(text))


def detect_injection(text: str) -> bool:
    return bool(_INJ.search(_normalize(text)))


def scan_for_injection(column_names, sample_values) -> list[dict]:
    """Return flags describing where suspicious instructions were found."""
    flags = []
    for col in column_names:
        if detect_injection(col):
            flags.append({"where": "column_name", "value": str(col)[:80]})
    for col, values in sample_values.items():
        for v in values:
            if detect_injection(v):
                flags.append({"where": f"value in '{col}'", "value": str(v)[:80]})
                break
    return flags


def wrap_untrusted(text: str) -> str:
    """Strip any fake closing tags, then fence the content."""
    cleaned = re.sub(r"</?\s*untrusted_data\s*>", "[removed-tag]", str(text), flags=re.IGNORECASE)
    return f"<untrusted_data>\n{cleaned}\n</untrusted_data>"


# ---- Fix validation -------------------------------------------------------
def validate_fix(fix_type: str, mapping: dict, actual_columns, cast_columns) -> list[str]:
    """Return a list of problems; empty means the fix is allowed to run."""
    problems = []
    expected = set(config.EXPECTED_SCHEMA)
    actual = set(actual_columns)
    if fix_type == "column_mapping":
        if not mapping:
            problems.append("column_mapping fix has no mapping")
        for src, tgt in mapping.items():
            if src not in actual:
                problems.append(f"source column '{src}' does not exist in the batch")
            if tgt not in expected:
                problems.append(f"target column '{tgt}' is not in the data contract")
            elif tgt in actual:
                problems.append(f"target column '{tgt}' already exists in the batch")
            if detect_injection(src) or detect_injection(tgt):
                problems.append(f"mapping '{src}' -> '{tgt}' contains injection-like text")
        if len(set(mapping.values())) != len(mapping):
            problems.append("two source columns map to the same target")
    if fix_type == "cast_types":
        for col in cast_columns:
            if col not in config.NUMERIC_COLUMNS:
                problems.append(f"'{col}' is not a numeric column in the contract")
    return problems


# ---- SQL guard (text-to-SQL) -----------------------------------------------
ALLOWED_TABLES = {"orders"}
FORBIDDEN_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
                   exp.Command, exp.Merge, exp.TruncateTable)
FORBIDDEN_FUNCTIONS = {"read_csv", "read_csv_auto", "read_parquet", "read_json", "read_text",
                       "read_blob", "glob", "httpfs", "getenv", "query", "query_table"}


class UnsafeSQLError(ValueError):
    pass


def guard_sql(sql: str, max_rows: int = 500) -> str:
    """Allow only a single read-only SELECT over allowed tables, without PII columns."""
    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQLError(f"SQL could not be parsed: {e}") from e
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise UnsafeSQLError("Exactly one SQL statement is allowed")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.With)) and not tree.find(exp.Select):
        raise UnsafeSQLError("Only SELECT queries are allowed")
    for node_type in FORBIDDEN_NODES:
        if tree.find(node_type):
            raise UnsafeSQLError(f"Forbidden operation: {node_type.__name__.upper()}")
    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if not name:
            raise UnsafeSQLError("Table functions (like read_csv) are not allowed")
        if name not in ALLOWED_TABLES and name not in cte_names:
            raise UnsafeSQLError(f"Table '{table.name}' is not allowed")
    for func in tree.find_all(exp.Func):
        fname = (func.sql_name() or "").lower()
        anon = func.name.lower() if isinstance(func, exp.Anonymous) else ""
        if fname in FORBIDDEN_FUNCTIONS or anon in FORBIDDEN_FUNCTIONS:
            raise UnsafeSQLError(f"Function '{anon or fname}' is not allowed")
    for col in tree.find_all(exp.Column):
        if col.name.lower() in config.PII_COLUMNS:
            raise UnsafeSQLError(f"Column '{col.name}' contains personal data and can't be queried")
    for select in tree.find_all(exp.Select):
        for proj in select.expressions:
            if isinstance(proj, exp.Star) or (isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star)):
                raise UnsafeSQLError("SELECT * is not allowed (it would expose personal data columns)")
    if isinstance(tree, exp.Select) and not tree.args.get("limit"):
        tree = tree.limit(max_rows)
    return tree.sql(dialect="duckdb")
