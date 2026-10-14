"""Analytics for the dashboard: KPIs, anomalies, AI insights and guarded text-to-SQL."""
from dataclasses import dataclass

import pandas as pd

from . import db, llm
from .checks import revenue_anomalies
from .guardrails import UnsafeSQLError, detect_injection, guard_sql
from .masking import Masker


def daily_revenue() -> pd.DataFrame:
    df = db.query("""SELECT CAST(order_ts AS DATE) AS day, SUM(revenue) AS revenue, COUNT(*) AS orders
                     FROM orders GROUP BY day ORDER BY day""")
    return revenue_anomalies(df) if not df.empty else df


def kpis() -> dict:
    row = db.query("""SELECT COALESCE(SUM(revenue), 0) AS revenue, COUNT(*) AS orders,
                             COALESCE(AVG(revenue), 0) AS aov FROM orders""").iloc[0]
    inc = db.query("""SELECT COUNT(*) AS total,
                             COUNT(*) FILTER (WHERE status IN ('auto_healed', 'quarantined')) AS auto,
                             COUNT(*) FILTER (WHERE status = 'pending_approval') AS pending,
                             COUNT(*) FILTER (WHERE status = 'alerted') AS alerted,
                             AVG(latency_ms) FILTER (WHERE check_type = 'schema') AS heal_ms
                      FROM incidents""").iloc[0]
    q = db.query("SELECT COUNT(*) AS n FROM quarantine").iloc[0]["n"]
    total = int(inc["total"])
    return {
        "revenue": float(row["revenue"]), "orders": int(row["orders"]), "aov": float(row["aov"]),
        "incidents": total, "auto_rate": (int(inc["auto"]) / total) if total else 0.0,
        "pending": int(inc["pending"]), "alerted": int(inc["alerted"]),
        "quarantined_rows": int(q),
        "avg_heal_ms": float(inc["heal_ms"]) if pd.notna(inc["heal_ms"]) else None,
    }


def insight_stats() -> dict | None:
    df = db.query("""
        WITH d AS (SELECT CAST(order_ts AS DATE) AS day, revenue, city, product FROM orders),
             mx AS (SELECT MAX(day) AS m FROM d)
        SELECT
          SUM(revenue) FILTER (WHERE day > m - 7) AS revenue_7d,
          SUM(revenue) FILTER (WHERE day <= m - 7 AND day > m - 14) AS revenue_prev_7d
        FROM d, mx""")
    if df.empty or pd.isna(df.iloc[0]["revenue_7d"]):
        return None
    r7, p7 = float(df.iloc[0]["revenue_7d"]), df.iloc[0]["revenue_prev_7d"]
    top_city = db.query("SELECT city FROM orders GROUP BY city ORDER BY SUM(revenue) DESC LIMIT 1").iloc[0, 0]
    top_product = db.query("SELECT product FROM orders GROUP BY product ORDER BY SUM(revenue) DESC LIMIT 1").iloc[0, 0]
    inc = db.query("""SELECT COUNT(*) AS n, COUNT(*) FILTER (WHERE status IN ('auto_healed','quarantined')) AS a
                      FROM incidents WHERE created_at > now() - INTERVAL 7 DAY""").iloc[0]
    return {
        "revenue_7d": r7,
        "change_pct": ((r7 / float(p7) - 1) * 100) if pd.notna(p7) and p7 else 0.0,
        "top_city": top_city, "top_product": top_product,
        "incidents_7d": int(inc["n"]), "auto_healed_7d": int(inc["a"]),
    }


def ai_insights() -> str:
    stats = insight_stats()
    if not stats:
        return "Load some data to see insights."
    return llm.summarize_insights(stats, Masker())


@dataclass
class AskResult:
    question: str
    sql: str | None = None
    data: pd.DataFrame | None = None
    chart: str = "table"
    blocked: str | None = None
    injection_suspected: bool = False
    explanation: str = ""


def ask(question: str) -> AskResult:
    """Text-to-SQL with guardrails: masked question in, guarded read-only SQL out."""
    res = AskResult(question=question, injection_suspected=detect_injection(question))
    masker = Masker()
    try:
        answer = llm.generate_sql(question, masker)
    except Exception as e:  # API error or privacy gate
        res.blocked = f"AI request failed: {type(e).__name__}"
        return res
    res.explanation, res.chart = answer.explanation, answer.chart
    if not answer.sql.strip():  # layer 1: the model itself refused (e.g. personal data requested)
        res.blocked = f"The AI declined: {answer.explanation or 'not a safe analytics question'}"
        return res
    try:
        res.sql = guard_sql(answer.sql)
    except UnsafeSQLError as e:
        res.sql = answer.sql
        res.blocked = str(e)
        return res
    res.data = db.query(res.sql)
    return res
