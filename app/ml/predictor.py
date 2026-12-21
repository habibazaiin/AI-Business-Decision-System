import re
from typing import Optional

import pandas as pd
from sqlalchemy.engine import Engine

from app.agents.sales.analytics import SalesDataset, prepare_sales_dataset
from app.contracts.prediction_contracts import PredictionInput, PredictionOutput
from app.ml.forecaster import generate_demand_forecast

_WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}


def parse_forecast_horizon_days(
    time_period: Optional[str],
    user_query: Optional[str] = None,
    default_days: int = 30,
) -> int:
    """Infer a forecast horizon in days (clamped to 1..365) from time_period or user_query."""
    candidates = [text for text in (time_period, user_query) if isinstance(text, str) and text.strip()]
    for raw_text in candidates:
        normalized = raw_text.lower().strip()
        for word, num in _WORD_NUMBERS.items():
            normalized = re.sub(rf"\b{word}\b", str(num), normalized)

        # Prefer explicit future/forecast window phrases if multiple spans appear in user_query
        future_match = re.search(
            r"(?:next|upcoming|forecast(?:\s+for)?)\s+(\d+)\s+(day|days|week|weeks|month|months|quarter|quarters|year|years)",
            normalized,
        )
        match = future_match or re.search(
            r"(\d+)\s+(day|days|week|weeks|month|months|quarter|quarters|year|years)",
            normalized,
        )
        if match:
            qty = int(match.group(1))
            unit = match.group(2)
            if unit.startswith("day"):
                days = qty
            elif unit.startswith("week"):
                days = qty * 7
            elif unit.startswith("month"):
                days = qty * 30
            elif unit.startswith("quarter"):
                days = qty * 90
            else:
                days = qty * 365
            return max(1, min(365, days))

        if "next quarter" in normalized or "quarter" in normalized:
            return 90
        if "next month" in normalized:
            return 30
        if "next week" in normalized:
            return 7
        if "next year" in normalized:
            return 365

    return max(1, min(365, default_days))


def _resolve_dataset(
    prediction_input: PredictionInput,
    dataset: Optional[SalesDataset],
    engine: Optional[Engine],
) -> SalesDataset:
    if dataset is not None:
        return dataset

    hist = prediction_input.historical_data or {}
    if "sales_data" in hist and isinstance(hist["sales_data"], dict):
        raw_sales = hist["sales_data"]
        converted = {
            key: (val if isinstance(val, pd.DataFrame) else pd.DataFrame(val))
            for key, val in raw_sales.items()
        }
        return prepare_sales_dataset(
            sales_data=converted,
            dataset_start_date=hist.get("dataset_start_date"),
            dataset_end_date=hist.get("dataset_end_date"),
        )

    return prepare_sales_dataset(engine=engine)


def predict_demand(
    prediction_input: PredictionInput,
    dataset: Optional[SalesDataset] = None,
    engine: Optional[Engine] = None,
) -> PredictionOutput:
    """
    PredictionInput -> PredictionOutput adapter for post_execution_processor and SalesAgent.
    """
    try:
        hist = prediction_input.historical_data or {}
        explicit_horizon = hist.get("horizon_days")
        if explicit_horizon is not None:
            horizon_days = int(explicit_horizon)
        else:
            horizon_days = parse_forecast_horizon_days(
                time_period=prediction_input.time_period,
                user_query=prediction_input.user_query,
                default_days=30,
            )

        product_ids = hist.get("product_ids")
        resolved_dataset = _resolve_dataset(prediction_input, dataset=dataset, engine=engine)

        result = generate_demand_forecast(
            dataset=resolved_dataset,
            horizon_days=horizon_days,
            product_ids=product_ids,
        )

        return PredictionOutput(
            request_id=prediction_input.request_id,
            status="completed",
            forecasts=result["forecasts"],
            metrics=result["metrics"],
            assumptions=result["assumptions"],
            risks=result["risks"],
            errors=[],
        )
    except Exception as exc:
        return PredictionOutput(
            request_id=prediction_input.request_id,
            status="failed",
            forecasts={},
            metrics={},
            assumptions=[],
            risks=[],
            errors=[str(exc)],
        )
