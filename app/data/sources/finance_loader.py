from pathlib import Path
from typing import Optional
import pandas as pd

from app.data.schemas.finance_schema import FinanceRecord

DEFAULT_FINANCE_PATH = Path(__file__).resolve().parents[3] / "data" / "raw" / "finance.csv"


def load_finance_records(csv_path: Optional[Path | str] = None) -> list[FinanceRecord]:
    path = Path(csv_path) if csv_path else DEFAULT_FINANCE_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Finance dataset not found at {path}. Run `python generate_data.py` first."
        )

    raw_df = pd.read_csv(path)
    records = [FinanceRecord(**row) for row in raw_df.to_dict(orient="records")]
    return records


def load_finance_dataframe(
    csv_path: Optional[Path | str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    records = load_finance_records(csv_path)
    df = pd.DataFrame([r.model_dump() for r in records])

    # Convert Decimal columns to float for fast Pandas analytics
    numeric_cols = [
        "product_cost",
        "shipping_cost",
        "marketing_cost",
        "operational_cost",
        "discounts",
        "revenue",
        "budget",
    ]
    for col in numeric_cols:
        df[col] = df[col].astype(float)

    df["date"] = pd.to_datetime(df["date"])

    if start_date:
        df = df[df["date"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["date"] <= pd.to_datetime(end_date)]

    return df.reset_index(drop=True)