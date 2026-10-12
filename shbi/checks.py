"""Data quality checks.

Two kinds of problems:
- Batch-level (schema drift, type changes): the batch can't be loaded -> the AI agent diagnoses it.
- Row-level (nulls, negatives, duplicates): deterministic -> bad rows are quarantined, the rest loads.
Plus monitors (volume, revenue anomalies) that raise alerts without blocking.
"""
from dataclasses import dataclass, field

import pandas as pd

from . import config


@dataclass
class CheckResult:
    missing_columns: list = field(default_factory=list)
    unexpected_columns: list = field(default_factory=list)
    type_issues: dict = field(default_factory=dict)  # column -> share of unparseable values
    bad_row_mask: pd.Series | None = None
    row_reasons: dict = field(default_factory=dict)  # reason -> count

    @property
    def schema_ok(self) -> bool:
        return not (self.missing_columns or self.type_issues)

    def summary(self) -> str:
        parts = []
        if self.missing_columns:
            parts.append(f"Missing columns: {self.missing_columns}")
        if self.unexpected_columns:
            parts.append(f"Unexpected columns: {self.unexpected_columns}")
        for col, share in self.type_issues.items():
            parts.append(f"Column '{col}' should be numeric but {share:.0%} of values are not")
        for reason, n in self.row_reasons.items():
            parts.append(f"{n} rows: {reason}")
        return "; ".join(parts) or "All checks passed"


def check_batch(df: pd.DataFrame) -> CheckResult:
    res = CheckResult()
    expected = set(config.EXPECTED_SCHEMA)
    res.missing_columns = sorted(expected - set(df.columns))
    res.unexpected_columns = sorted(set(df.columns) - expected)

    # Type check: a column that is mostly unparseable is a schema/format change.
    for col in config.NUMERIC_COLUMNS:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            parsed = pd.to_numeric(df[col], errors="coerce")
            bad_share = float((parsed.isna() & df[col].notna()).mean())
            if bad_share > 0.5:
                res.type_issues[col] = bad_share

    if not res.schema_ok:
        return res

    # Row-level checks on a structurally valid batch.
    mask = pd.Series(False, index=df.index)
    for col in config.REQUIRED_NOT_NULL:
        m = df[col].isna()
        if m.any():
            res.row_reasons[f"null {col}"] = int(m.sum())
            mask |= m
    for col in config.NUMERIC_COLUMNS:
        num = pd.to_numeric(df[col], errors="coerce")
        m = num.notna() & (num <= 0)
        if m.any():
            res.row_reasons[f"non-positive {col}"] = int(m.sum())
            mask |= m
        m = num.isna() & df[col].notna()
        if m.any():
            res.row_reasons[f"unparseable {col}"] = int(m.sum())
            mask |= m
    dup = df.duplicated(subset=["order_id"], keep="first")
    if dup.any():
        res.row_reasons["duplicate order_id"] = int(dup.sum())
        mask |= dup
    res.bad_row_mask = mask
    return res


def volume_alert(n_rows: int, recent_counts: list[int]) -> str | None:
    """Flag a batch far smaller than usual (often a silent upstream failure)."""
    if len(recent_counts) < 5:
        return None
    avg = sum(recent_counts) / len(recent_counts)
    if n_rows < 0.5 * avg:
        return f"Batch has {n_rows} rows vs. recent average of {avg:.0f} ({n_rows / avg:.0%})"
    return None


def revenue_anomalies(daily: pd.DataFrame, contamination: float = 0.08) -> pd.DataFrame:
    """Isolation Forest on daily revenue + order count. Returns daily with an `anomaly` column."""
    daily = daily.copy()
    daily["anomaly"] = False
    if len(daily) < 10:
        return daily
    from sklearn.ensemble import IsolationForest

    features = daily[["revenue", "orders"]].to_numpy()
    model = IsolationForest(contamination=contamination, random_state=42)
    daily["anomaly"] = model.fit_predict(features) == -1
    return daily
