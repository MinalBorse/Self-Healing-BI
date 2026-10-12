"""MCP server: lets any MCP-capable AI assistant check data health and query the warehouse.

Run:  python mcp_server.py          (stdio transport, for desktop AI assistants)
Every tool goes through the same guardrails as the dashboard: guarded read-only SQL,
no personal data columns, and approvals still require a human in the dashboard.
"""
import json

from mcp.server.mcpserver import MCPServer  # mcp >= 2.0 (FastMCP was renamed to MCPServer)

from shbi import analytics, db, pipeline
from shbi.guardrails import UnsafeSQLError, guard_sql
from shbi.masking import Masker

server = MCPServer("self-healing-bi")


@server.tool(description="Summary of pipeline health: incidents, auto-heal rate, pending approvals.")
def health_summary() -> str:
    return json.dumps(analytics.kpis(), default=str)


@server.tool(description="List the most recent data incidents with their outcome.")
def list_incidents(limit: int = 10) -> str:
    df = db.query("""SELECT id, created_at, check_type, status, fix_type, confidence, root_cause
                     FROM incidents ORDER BY id DESC LIMIT ?""", [min(limit, 50)])
    m = Masker()
    df["root_cause"] = df["root_cause"].astype(str).map(m.mask_text)
    return df.to_json(orient="records", date_format="iso")


@server.tool(description="Run a read-only SQL query on the `orders` table. Personal data columns are blocked.")
def query_orders(sql: str) -> str:
    try:
        safe = guard_sql(sql, max_rows=100)
    except UnsafeSQLError as e:
        return json.dumps({"error": f"Query blocked: {e}"})
    return db.query(safe).to_json(orient="records", date_format="iso")


@server.tool(description="Process any new batches waiting in data/raw. Risky fixes still need human approval.")
def run_pipeline() -> str:
    return json.dumps(pipeline.run_pipeline(), default=str)


if __name__ == "__main__":
    server.run()
