"""Central configuration. Everything can be overridden with environment variables or .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("SHBI_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"              # new batches land here
PROCESSED_DIR = DATA_DIR / "processed"  # successfully loaded batches
PENDING_DIR = DATA_DIR / "pending"      # waiting for human approval
FAILED_DIR = DATA_DIR / "failed"        # rejected or unfixable batches
WAREHOUSE_PATH = Path(os.getenv("SHBI_WAREHOUSE", DATA_DIR / "warehouse.duckdb"))
MEMORY_DIR = Path(os.getenv("SHBI_MEMORY_DIR", DATA_DIR / "memory"))

for d in (RAW_DIR, PROCESSED_DIR, PENDING_DIR, FAILED_DIR, MEMORY_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- LLM -------------------------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # any small, cheap chat model works
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
# Mock mode: a deterministic offline "LLM" so tests, evals and CI run for free.
MOCK_LLM = os.getenv("SHBI_MOCK_LLM", "").lower() in ("1", "true", "yes") or not OPENAI_API_KEY

# ---- Healing policy --------------------------------------------------------
AUTO_HEAL_THRESHOLD = float(os.getenv("SHBI_AUTO_HEAL", 0.9))  # >= : apply automatically
APPROVAL_THRESHOLD = float(os.getenv("SHBI_APPROVAL", 0.6))    # >= : ask a human
MAX_HEAL_ATTEMPTS = 2
# Suspected prompt injection never auto-heals: it always goes to a human (see agent.decide).

# ---- Data contract ---------------------------------------------------------
EXPECTED_SCHEMA = {
    "order_id": "string",
    "order_ts": "datetime",
    "customer_name": "string",
    "customer_email": "string",
    "customer_phone": "string",
    "city": "string",
    "product": "string",
    "category": "string",
    "quantity": "int",
    "unit_price": "float",
}
NUMERIC_COLUMNS = ["quantity", "unit_price"]
REQUIRED_NOT_NULL = ["order_id", "order_ts", "product", "quantity", "unit_price"]
PII_COLUMNS = {"customer_name", "customer_email", "customer_phone"}
