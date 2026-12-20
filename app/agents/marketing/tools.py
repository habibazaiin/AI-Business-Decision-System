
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



def _build_tool_response(
    *,
    status: str,
    data: dict[str, Any] | list[Any] | None = None,
    message: str | None = None,
    filters: dict[str, Any] | None = None,
    period: dict[str, str] | None = None,
    record_count: int | None = None,
    assumptions: list[str] | None = None,
) -> dict[str, Any]:
    """
    Build a consistent response structure for all marketing tools.
    """

    return {
        "status": status,
        "data": data if data is not None else {},
        "metadata": {
            "filters": filters or {},
            "period": period,
            "record_count": record_count,
        },
        "message": message,
        "assumptions": assumptions or [],
    }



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
        return _build_tool_response(
            status="no_data",
            data={},
            message="No marketing records matched the supplied filters.",
            filters={
                "start_date": str(start_date) if start_date else None,
                "end_date": str(end_date) if end_date else None,
                "campaign_id": campaign_id,
                "channel": channel,
            },
            record_count=0,
        )

    metrics = calculate_marketing_metrics(df)

    
    return _build_tool_response(
        status="success",
        data={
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
        },
        filters={
            "start_date": str(start_date) if start_date else None,
            "end_date": str(end_date) if end_date else None,
            "campaign_id": campaign_id,
            "channel": channel,
        },
        period={
            "start_date": str(df["campaign_date"].min().date()),
            "end_date": str(df["campaign_date"].max().date()),
        },
        record_count=len(df),
    )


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
        return _build_tool_response(
            status="no_data",
            data={
                "channels": [],
            },
            message="No marketing records found for channel comparison.",
            filters={
                "start_date": str(start_date) if start_date else None,
                "end_date": str(end_date) if end_date else None,
            },
            record_count=0,
        )

    results = compare_channels(df)

    return _build_tool_response(
        status="success",
        data={
            "channels": results,
        },
        filters={
            "start_date": str(start_date) if start_date else None,
            "end_date": str(end_date) if end_date else None,
        },
        period={
            "start_date": str(df["campaign_date"].min().date()),
            "end_date": str(df["campaign_date"].max().date()),
        },
        record_count=len(df),
    )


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
        return _build_tool_response(
            status="no_data",
            data={
                "campaigns": [],
            },
            message="No campaigns found for the supplied filters.",
            filters={
                "start_date": str(start_date) if start_date else None,
                "end_date": str(end_date) if end_date else None,
                "channel": channel,
            },
            record_count=0,
        )

    results = evaluate_campaign_effectiveness(df)

    return _build_tool_response(
        status="success",
        data={
            "campaign_count": len(results),
            "campaigns": results,
        },
        filters={
            "start_date": str(start_date) if start_date else None,
            "end_date": str(end_date) if end_date else None,
            "channel": channel,
        },
        period={
            "start_date": str(df["campaign_date"].min().date()),
            "end_date": str(df["campaign_date"].max().date()),
        },
        record_count=len(df),
    )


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
        return _build_tool_response(
            status="no_data",
            data={
                "acquisition": {},
            },
            message="No marketing records found for customer acquisition analysis.",
            filters={
                "start_date": str(start_date) if start_date else None,
                "end_date": str(end_date) if end_date else None,
                "channel": channel,
            },
            record_count=0,
        )

    results = analyze_customer_acquisition(df)

    return _build_tool_response(
        status="success",
        data={
            "acquisition": results,
        },
        filters={
            "start_date": str(start_date) if start_date else None,
            "end_date": str(end_date) if end_date else None,
            "channel": channel,
        },
        period={
            "start_date": str(df["campaign_date"].min().date()),
            "end_date": str(df["campaign_date"].max().date()),
        },
        record_count=len(df),
    )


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
        return _build_tool_response(
            status="no_data",
            data={
                "recommendations": {},
            },
            message="No marketing records available for budget allocation.",
            filters={
                "start_date": str(start_date) if start_date else None,
                "end_date": str(end_date) if end_date else None,
                "total_budget": total_budget,
            },
            record_count=0,
        )

    results = recommend_budget_allocation(
        df,
        total_budget=total_budget,
    )

    return _build_tool_response(
        status="success",
        data={
            "recommendations": results,
        },
        filters={
            "start_date": str(start_date) if start_date else None,
            "end_date": str(end_date) if end_date else None,
            "total_budget": total_budget,
        },
        period={
            "start_date": str(df["campaign_date"].min().date()),
            "end_date": str(df["campaign_date"].max().date()),
        },
        record_count=len(df),
        assumptions=[
            "Budget allocation is based on historical channel ROAS.",
            "The recommendation does not account for channel saturation or diminishing returns.",
            "Business constraints should be reviewed before applying the allocation.",
        ],
    )
