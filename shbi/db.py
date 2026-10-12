"""DuckDB warehouse: a single file, no server, low memory."""
import json
import threading
from datetime import datetime

import duckdb
import pandas as pd

from . import config

_lock = threading.RLock()
_con = None

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS orders (
    order_id VARCHAR, order_ts TIMESTAMP, customer_name VARCHAR, customer_email VARCHAR,
    customer_phone VARCHAR, city VARCHAR, product VARCHAR, category VARCHAR,
    quantity INTEGER, unit_price DOUBLE, revenue DOUBLE, batch_file VARCHAR, loaded_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS quarantine (
    batch_file VARCHAR, reason VARCHAR, row_json VARCHAR, quarantined_at TIMESTAMP
);
CREATE SEQUENCE IF NOT EXISTS incident_seq START 1;
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER DEFAULT nextval('incident_seq'), created_at TIMESTAMP, batch_file VARCHAR,
    check_type VARCHAR, details VARCHAR, root_cause VARCHAR, fix_type VARCHAR,
    fix_json VARCHAR, confidence DOUBLE, status VARCHAR, injection_flags VARCHAR,
    attempts INTEGER, llm_payload VARCHAR, used_memory BOOLEAN, latency_ms INTEGER,
    resolved_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS schema_mappings (
    source_column VARCHAR, target_column VARCHAR, created_at TIMESTAMP, incident_id INTEGER
);
"""

_JSON_FIELDS = ("fix_json", "injection_flags", "llm_payload")


def get_con():
    """One shared connection: DuckDB allows a single writer per file."""
    global _con
    if _con is None:
        _con = duckdb.connect(str(config.WAREHOUSE_PATH))
        _con.execute(SCHEMA_SQL)
    return _con


def query(sql: str, params=None) -> pd.DataFrame:
    with _lock:
        return get_con().execute(sql, params or []).df()


def execute(sql: str, params=None):
    with _lock:
        get_con().execute(sql, params or [])


def insert_df(table: str, df: pd.DataFrame):
    if df.empty:
        return
    with _lock:
        con = get_con()
        con.register("_tmp_df", df)
        cols = ", ".join(df.columns)
        con.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM _tmp_df")
        con.unregister("_tmp_df")


def _encode(fields: dict) -> dict:
    for k in _JSON_FIELDS:
        if k in fields and not isinstance(fields[k], str):
            fields[k] = json.dumps(fields[k], default=str)
    return fields


def log_incident(**fields) -> int:
    fields.setdefault("created_at", datetime.now())
    fields = _encode(fields)
    cols = ", ".join(fields)
    marks = ", ".join("?" for _ in fields)
    with _lock:
        row = get_con().execute(
            f"INSERT INTO incidents ({cols}) VALUES ({marks}) RETURNING id", list(fields.values())
        ).fetchone()
    return int(row[0])


def update_incident(incident_id: int, **fields):
    fields = _encode(fields)
    sets = ", ".join(f"{k} = ?" for k in fields)
    execute(f"UPDATE incidents SET {sets} WHERE id = ?", list(fields.values()) + [incident_id])


def get_incident(incident_id: int) -> dict | None:
    df = query("SELECT * FROM incidents WHERE id = ?", [incident_id])
    return None if df.empty else df.iloc[0].to_dict()


def known_mappings() -> dict:
    df = query("SELECT source_column, target_column FROM schema_mappings")
    return dict(zip(df.source_column, df.target_column))


def save_mapping(mapping: dict, incident_id: int | None):
    for src, tgt in mapping.items():
        execute(
            "INSERT INTO schema_mappings VALUES (?, ?, ?, ?)",
            [src, tgt, datetime.now(), incident_id],
        )


def reset_warehouse():
    """Used by the dashboard's reset button and by tests."""
    with _lock:
        con = get_con()
        for t in ("orders", "quarantine", "incidents", "schema_mappings"):
            con.execute(f"DELETE FROM {t}")
