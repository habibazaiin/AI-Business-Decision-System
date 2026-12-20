
from datetime import date, datetime
from typing import Any

import pandas as pd

from app.data.sources.marketing_loader import load_marketing_dataframe
from app.agents.marketing.analytics import (
    calculate_marketing_metrics,
    compare_channels,
    evaluate_campaign_effectiveness,
    analyze_customer_acquisition,
    recommend_budget_allocation,
)


def _normalize_date(value: date | str | None) -> date | None:
    """Convert supported date inputs into Python date objects."""

    if value is None:
        return None

    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date):
        return value

    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid date '{value}'. Expected YYYY-MM-DD."
            ) from exc

    raise TypeError("Date filters must be date, string, or None.")


def _load_marketing_data(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    campaign_id: str | None = None,
    channel: str | None = None,
) -> pd.DataFrame:
    """Load marketing records after normalizing and validating filters."""

    normalized_start = _normalize_date(start_date)
    normalized_end = _normalize_date(end_date)

    if (
        normalized_start is not None
        and normalized_end is not None
        and normalized_start > normalized_end
    ):
        raise ValueError("start_date cannot be later than end_date.")

    return load_marketing_dataframe(
        start_date=normalized_start,
        end_date=normalized_end,
        campaign_id=campaign_id,
        channel=channel,
    )


def _get_period(df: pd.DataFrame) -> dict[str, str] | None:
    """Return the actual date range represented by the loaded records."""

    if df.empty:
        return None

    return {
        "start_date": str(pd.to_datetime(df["campaign_date"]).min().date()),
        "end_date": str(pd.to_datetime(df["campaign_date"]).max().date()),
    }


def _format_filters(
    start_date: date | str | None,
    end_date: date | str | None,
    campaign_id: str | None = None,
    channel: str | None = None,
) -> dict[str, Any]:
    """Create a consistent representation of applied filters."""

    normalized_start = _normalize_date(start_date)
    normalized_end = _normalize_date(end_date)

    return {
        "start_date": str(normalized_start) if normalized_start else None,
        "end_date": str(normalized_end) if normalized_end else None,
        "campaign_id": campaign_id,
        "channel": channel,
    }


def get_campaign_performance(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    campaign_id: str | None = None,
    channel: str | None = None,
) -> dict[str, Any]:
    """
    Retrieve campaign data and calculate core marketing KPIs.

    Use this tool when you need overall campaign performance metrics,
    including ROAS, ROI, CAC, CTR, and conversion rate.
    """

    df = _load_marketing_data(
        start_date=start_date,
        end_date=end_date,
        campaign_id=campaign_id,
        channel=channel,
    )

    filters = _format_filters(
        start_date, end_date, campaign_id, channel
    )

    if df.empty:
        return {
            "status": "no_data",
            "filters": filters,
            "record_count": 0,
            "metrics": {},
            "totals": {},
            "message": "No marketing records matched the supplied filters.",
        }

    metrics = calculate_marketing_metrics(df)

    return {
        "status": "success",
        "filters": filters,
        "period": _get_period(df),
        "record_count": len(df),
        "metrics": metrics,
        "totals": {
            "ad_spend": round(float(df["ad_spend"].sum()), 2),
            "attributed_revenue": round(
                float(df["attributed_revenue"].sum()), 2
            ),
            "impressions": int(df["impressions"].sum()),
            "clicks": int(df["clicks"].sum()),
            "conversions": int(df["conversions"].sum()),
            "new_customers": int(df["new_customers"].sum()),
        },
    }


def compare_marketing_channels(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> dict[str, Any]:
    """
    Compare marketing channels using their performance metrics.

    Use this tool to identify stronger and weaker channels
    based on metrics such as ROAS, CAC, CTR, and conversion rate.
    """

    df = _load_marketing_data(
        start_date=start_date,
        end_date=end_date,
    )

    if df.empty:
        return {
            "status": "no_data",
            "period": None,
            "channels": [],
            "message": "No marketing records found for channel comparison.",
        }

    results = compare_channels(df)

    return {
        "status": "success",
        "period": _get_period(df),
        "channel_count": len(results),
        "channels": results,
    }


def evaluate_marketing_campaigns(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    channel: str | None = None,
) -> dict[str, Any]:
    """
    Evaluate and rank marketing campaigns.

    Use this tool to identify high-performing and underperforming
    campaigns within a selected period or channel.
    """

    df = _load_marketing_data(
        start_date=start_date,
        end_date=end_date,
        channel=channel,
    )

    if df.empty:
        return {
            "status": "no_data",
            "period": None,
            "campaign_count": 0,
            "campaigns": [],
            "message": "No campaigns found for the supplied filters.",
        }

    results = evaluate_campaign_effectiveness(df)

    return {
        "status": "success",
        "period": _get_period(df),
        "campaign_count": len(results),
        "campaigns": results,
    }


def get_customer_acquisition_insights(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    channel: str | None = None,
) -> dict[str, Any]:
    """
    Analyze customer acquisition cost and channel contribution.

    Use this tool to understand acquisition costs and compare
    customer acquisition performance across marketing channels.
    """

    df = _load_marketing_data(
        start_date=start_date,
        end_date=end_date,
        channel=channel,
    )

    if df.empty:
        return {
            "status": "no_data",
            "period": None,
            "acquisition": {},
            "message": (
                "No marketing records found for customer acquisition analysis."
            ),
        }

    results = analyze_customer_acquisition(df)

    return {
        "status": "success",
        "period": _get_period(df),
        "acquisition": results,
    }


def get_marketing_budget_recommendations(
    total_budget: float | None = None,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> dict[str, Any]:
    """
    Generate preliminary channel budget allocations using historical ROAS.

    Use this tool when a total marketing budget needs to be distributed
    across eligible channels based on their historical ROAS.
    """

    df = _load_marketing_data(
        start_date=start_date,
        end_date=end_date,
    )

    if df.empty:
        return {
            "status": "no_data",
            "period": None,
            "recommendations": {},
            "message": (
                "No marketing records available for budget allocation."
            ),
        }

    results = recommend_budget_allocation(
        df,
        total_budget=total_budget,
    )

    return {
        "status": "success",
        "period": _get_period(df),
        "recommendations": results,
        "assumptions": [
            "Allocation is based on historical channel ROAS.",
            "The recommendation does not account for channel saturation or diminishing returns.",
            "Historical ROAS does not guarantee future performance.",
            "Business constraints should be reviewed before applying the allocation.",
        ],
    }
