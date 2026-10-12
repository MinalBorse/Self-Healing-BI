"""Synthetic e-commerce orders with realistic PII (names, emails, phones).

The PII is fake, but it lets us prove that real-looking personal data never
reaches the LLM.
"""
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

from . import config

fake = Faker()

PRODUCTS = {
    "Electronics": [("Wireless earbuds", 59.0), ("USB-C hub", 34.0), ("4K monitor", 329.0),
                    ("Mechanical keyboard", 119.0)],
    "Home": [("Coffee grinder", 79.0), ("Desk lamp", 45.0), ("Air purifier", 189.0)],
    "Sports": [("Yoga mat", 29.0), ("Running shoes", 99.0), ("Water bottle", 19.0)],
    "Books": [("Data engineering handbook", 49.0), ("Python cookbook", 39.0)],
}
CITIES = ["Berlin", "Hamburg", "Munich", "Cologne", "Frankfurt", "Hannover", "Leipzig", "Dresden"]
CITY_WEIGHTS = [0.2, 0.15, 0.15, 0.1, 0.1, 0.12, 0.09, 0.09]


def make_batch(n: int = 200, day: datetime | None = None, seed: int | None = None) -> pd.DataFrame:
    """Create one batch of orders for a given day."""
    rng = np.random.default_rng(seed)
    if seed is not None:
        Faker.seed(seed)
    day = (day or datetime.now()).replace(hour=0, minute=0, second=0, microsecond=0)
    rows = []
    for _ in range(n):
        category = rng.choice(list(PRODUCTS))
        product, base_price = PRODUCTS[category][rng.integers(len(PRODUCTS[category]))]
        name = fake.name()
        rows.append({
            "order_id": fake.uuid4()[:12],
            "order_ts": day + timedelta(seconds=int(rng.integers(0, 86_400))),
            "customer_name": name,
            "customer_email": f"{name.lower().replace(' ', '.').replace(',', '')}@{fake.free_email_domain()}",
            "customer_phone": fake.phone_number(),
            "city": rng.choice(CITIES, p=CITY_WEIGHTS),
            "product": product,
            "category": category,
            "quantity": int(rng.integers(1, 5)),
            "unit_price": round(base_price * float(rng.uniform(0.9, 1.1)), 2),
        })
    return pd.DataFrame(rows)


def write_batch(df: pd.DataFrame, label: str = "") -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = config.RAW_DIR / f"orders_{stamp}{'_' + label if label else ''}.csv"
    df.to_csv(path, index=False)
    return path


def next_batch_day() -> datetime:
    """Simulated time: each new batch is "tomorrow" relative to the latest loaded day,
    so demo clicks don't pile hundreds of orders onto today."""
    from . import db

    last = db.query("SELECT MAX(order_ts) AS m FROM orders").iloc[0]["m"]
    import pandas as pd

    return datetime.now() if pd.isna(last) else pd.Timestamp(last).to_pydatetime() + timedelta(days=1)


def new_batch(n: int = 200) -> pd.DataFrame:
    return make_batch(n, next_batch_day())


def generate_history(days: int = 30, rows_per_day: int = 200) -> list[Path]:
    """Seed the warehouse with a month of clean history (for charts and anomaly baselines)."""
    paths = []
    today = datetime.now()
    for i in range(days, 0, -1):
        n = int(rows_per_day * np.random.uniform(0.85, 1.15))
        paths.append(write_batch(make_batch(n, today - timedelta(days=i)), label=f"hist{i:02d}"))
    return paths


if __name__ == "__main__":
    print(f"Wrote {len(generate_history())} batches to {config.RAW_DIR}")
