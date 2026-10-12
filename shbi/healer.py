"""Healer: a fixed menu of safe, reversible fixes.

The AI only *chooses* a fix; this Python code performs it. Nothing here can drop
tables, delete data or touch the source system. Bad data is quarantined, never deleted.
"""
import json
import re
from datetime import datetime

import pandas as pd

from . import config, db
from .guardrails import detect_injection


def apply_column_mapping(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    return df.rename(columns=mapping)


def apply_known_mappings(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Mappings approved/healed earlier are applied automatically to new batches."""
    known = {s: t for s, t in db.known_mappings().items() if s in df.columns and t not in df.columns}
    return (df.rename(columns=known), known) if known else (df, {})


def _parse_number(v):
    if pd.isna(v):
        return None
    if isinstance(v, (int, float)):
        return v
    s = re.sub(r"[^\d,.\-]", "", str(v))
    if "," in s and "." not in s:          # 59,00 -> 59.00
        s = s.replace(",", ".")
    elif "," in s and "." in s:            # 1.234,56 -> 1234.56
        s = s.replace(".", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def cast_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].map(_parse_number)
    return df


def suspicious_row_mask(df: pd.DataFrame) -> pd.Series:
    """Rows whose text values contain instruction-like content (possible prompt injection)."""
    mask = pd.Series(False, index=df.index)
    text_cols = [c for c in df.columns
                 if not (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c]))]
    for col in text_cols:
        mask |= df[col].astype(str).map(detect_injection)
    return mask


def quarantine(df: pd.DataFrame, batch_file: str, reason: str):
    if df.empty:
        return
    rows = pd.DataFrame({
        "batch_file": batch_file,
        "reason": reason,
        "row_json": [json.dumps(r, default=str) for r in df.to_dict(orient="records")],
        "quarantined_at": datetime.now(),
    })
    db.insert_df("quarantine", rows)


def load_orders(df: pd.DataFrame, batch_file: str) -> int:
    out = df[list(config.EXPECTED_SCHEMA)].copy()
    out["order_ts"] = pd.to_datetime(out["order_ts"], errors="coerce")
    out["quantity"] = pd.to_numeric(out["quantity"], errors="coerce").astype("Int64")
    out["unit_price"] = pd.to_numeric(out["unit_price"], errors="coerce")
    out["revenue"] = (out["quantity"].astype(float) * out["unit_price"]).round(2)
    out["batch_file"] = batch_file
    out["loaded_at"] = datetime.now()
    db.insert_df("orders", out)
    return len(out)


def apply_fix(df: pd.DataFrame, fix_type: str, mapping: dict, cast_columns: list) -> pd.DataFrame:
    """Dispatch table: the only fixes that can ever run."""
    if fix_type == "column_mapping":
        return apply_column_mapping(df, mapping)
    if fix_type == "cast_types":
        return cast_numeric(df, cast_columns)
    if fix_type in ("quarantine_rows", "retry"):
        return df  # handled by the normal row-level quarantine / re-run
    raise ValueError(f"Fix type '{fix_type}' cannot be applied automatically")
