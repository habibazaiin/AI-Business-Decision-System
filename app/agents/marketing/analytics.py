
from typing import Any, Optional

import pandas as pd


def _safe_divide(
    numerator: float,
    denominator: float,
) -> Optional[float]:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _calculate_group_metrics(group: pd.DataFrame) -> dict[str, Any]:
    """Calculate aggregated marketing KPIs for a group of records."""
    total_spend = float(group["ad_spend"].sum())
    total_revenue = float(group["attributed_revenue"].sum())
    total_impressions = int(group["impressions"].sum())
    total_clicks = int(group["clicks"].sum())
    total_conversions = int(group["conversions"].sum())
    total_new_customers = int(group["new_customers"].sum())

    roas = _safe_divide(total_revenue, total_spend)
    roi = (
        ((total_revenue - total_spend) / total_spend) * 100
        if total_spend > 0
        else None
    )

    return {
        "total_spend": round(total_spend, 2),
        "total_revenue": round(total_revenue, 2),
        "total_impressions": total_impressions,
        "total_clicks": total_clicks,
        "total_conversions": total_conversions,
        "new_customers": total_new_customers,
        "roas": round(roas, 2) if roas is not None else None,
        "roi_pct": round(roi, 2) if roi is not None else None,
        "cac": round(total_spend / total_new_customers, 2)
        if total_new_customers > 0
        else None,
        "ctr_pct": round((total_clicks / total_impressions) * 100, 2)
        if total_impressions > 0
        else None,
        "conversion_rate_pct": round(
            (total_conversions / total_clicks) * 100, 2
        )
        if total_clicks > 0
        else None,
    }


# Core KPIs

def calculate_roas(df: pd.DataFrame) -> Optional[float]:
    """Calculate Return on Ad Spend."""
    metrics = _calculate_group_metrics(df)
    return metrics["roas"]


def calculate_roi(df: pd.DataFrame) -> Optional[float]:
    """Calculate simplified marketing ROI as a percentage."""
    metrics = _calculate_group_metrics(df)
    return metrics["roi_pct"]


def calculate_cac(df: pd.DataFrame) -> Optional[float]:
    """Calculate paid customer acquisition cost."""
    metrics = _calculate_group_metrics(df)
    return metrics["cac"]


def calculate_ctr(df: pd.DataFrame) -> Optional[float]:
    """Calculate Click Through Rate as a percentage."""
    metrics = _calculate_group_metrics(df)
    return metrics["ctr_pct"]


def calculate_conversion_rate(df: pd.DataFrame) -> Optional[float]:
    """Calculate conversion rate as a percentage."""
    metrics = _calculate_group_metrics(df)
    return metrics["conversion_rate_pct"]


def calculate_marketing_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate the core marketing KPIs for the full dataset."""
    if df.empty:
        return {
            "roas": None,
            "roi": None,
            "cac": None,
            "ctr": None,
            "conversion_rate": None,
        }

    metrics = _calculate_group_metrics(df)

    return {
        "roas": metrics["roas"],
        "roi": metrics["roi_pct"],
        "cac": metrics["cac"],
        "ctr": metrics["ctr_pct"],
        "conversion_rate": metrics["conversion_rate_pct"],
    }


# 1. Channel Comparison

def compare_channels(df: pd.DataFrame) -> list[dict[str, Any]]:
    """
    Compare marketing channels using aggregated KPIs.

    Ratios are calculated from total values, not averages of daily ratios.
    """
    if df.empty:
        return []

    results = []

    for channel, group in df.groupby("channel"):
        channel_metrics = _calculate_group_metrics(group)

        results.append({
            "channel": channel,
            **channel_metrics,
        })

    return sorted(
        results,
        key=lambda item: item["roas"] if item["roas"] is not None else -1,
        reverse=True,
    )


# 2. Campaign Effectiveness

def evaluate_campaign_effectiveness(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """
    Evaluate campaigns relative to the other campaigns in the dataset.

    Classification is based on median ROAS and CAC:
    - strong: ROAS at/above median and CAC at/below median.
    - needs_attention: ROAS below median and CAC above median.
    - mixed: other combinations or unavailable CAC.
    """
    if df.empty:
        return []

    campaign_results = []

    group_columns = [
        "campaign_id",
        "campaign_name",
        "channel",
    ]

    for keys, group in df.groupby(group_columns):
        campaign_id, campaign_name, channel = keys

        campaign_results.append({
            "campaign_id": campaign_id,
            "campaign_name": campaign_name,
            "channel": channel,
            **_calculate_group_metrics(group),
        })

    valid_roas = [
        item["roas"]
        for item in campaign_results
        if item["roas"] is not None
    ]

    valid_cac = [
        item["cac"]
        for item in campaign_results
        if item["cac"] is not None
    ]

    median_roas = (
        float(pd.Series(valid_roas).median())
        if valid_roas else None
    )
    median_cac = (
        float(pd.Series(valid_cac).median())
        if valid_cac else None
    )

    for campaign in campaign_results:
        roas = campaign["roas"]
        cac = campaign["cac"]

        if (
            median_roas is not None
            and median_cac is not None
            and roas is not None
            and cac is not None
        ):
            if roas >= median_roas and cac <= median_cac:
                status = "strong"
            elif roas < median_roas and cac > median_cac:
                status = "needs_attention"
            else:
                status = "mixed"
        else:
            status = "insufficient_data"

        campaign["effectiveness"] = status

    return sorted(
        campaign_results,
        key=lambda item: item["roas"] if item["roas"] is not None else -1,
        reverse=True,
    )


# 3. Customer Acquisition Insights

def analyze_customer_acquisition(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Analyze new customer acquisition by channel.

    CAC here means paid-media CAC:
    ad spend / recorded new customers.
    """
    if df.empty:
        return {
            "total_new_customers": 0,
            "total_ad_spend": 0.0,
            "overall_cac": None,
            "by_channel": [],
        }

    total_spend = float(df["ad_spend"].sum())
    total_new_customers = int(df["new_customers"].sum())

    channel_results = []

    for channel, group in df.groupby("channel"):
        metrics = _calculate_group_metrics(group)
        customers = metrics["new_customers"]
        spend = metrics["total_spend"]

        channel_results.append({
            "channel": channel,
            "ad_spend": spend,
            "new_customers": customers,
            "cac": metrics["cac"],
            "customer_share_pct": round(
                (customers / total_new_customers) * 100, 2
            ) if total_new_customers > 0 else None,
            "spend_share_pct": round(
                (spend / total_spend) * 100, 2
            ) if total_spend > 0 else None,
        })

    channel_results.sort(
        key=lambda item: (
            item["cac"] if item["cac"] is not None else float("inf")
        )
    )

    return {
        "total_new_customers": total_new_customers,
        "total_ad_spend": round(total_spend, 2),
        "overall_cac": round(
            total_spend / total_new_customers, 2
        ) if total_new_customers > 0 else None,
        "by_channel": channel_results,
    }


# 4. Budget Recommendations

def recommend_budget_allocation(
    df: pd.DataFrame,
    total_budget: Optional[float] = None,
) -> dict[str, Any]:
    """
    Suggest a preliminary budget allocation across channels.

    If total_budget is omitted, the current total ad spend is used.
    Budget shares are proportional to each channel's ROAS.

    This is a baseline allocation, not an automatic spending decision.
    """
    if df.empty:
        return {
            "total_budget": 0.0,
            "allocations": [],
            "message": "No campaign data available for budget planning.",
        }

    if total_budget is None:
        total_budget = float(df["ad_spend"].sum())

    if total_budget < 0:
        raise ValueError("total_budget cannot be negative.")

    channel_metrics = compare_channels(df)

    eligible_channels = [
        item for item in channel_metrics
        if item["roas"] is not None and item["roas"] > 0
    ]

    total_roas = sum(item["roas"] for item in eligible_channels)

    if not eligible_channels or total_roas == 0:
        return {
            "total_budget": round(float(total_budget), 2),
            "allocations": [],
            "message": (
                "No channel has positive ROAS. "
                "The system cannot justify a performance-based allocation."
            ),
        }

    allocations = []

    for channel in eligible_channels:
        budget_share = channel["roas"] / total_roas
        recommended_budget = float(total_budget) * budget_share

        current_spend = channel["total_spend"]
        difference = recommended_budget - current_spend

        if difference > 0:
            action = "increase"
        elif difference < 0:
            action = "decrease"
        else:
            action = "maintain"

        allocations.append({
            "channel": channel["channel"],
            "roas": channel["roas"],
            "current_spend": round(current_spend, 2),
            "recommended_budget": round(recommended_budget, 2),
            "recommended_share_pct": round(budget_share * 100, 2),
            "budget_change": round(difference, 2),
            "action": action,
        })

    allocations.sort(
        key=lambda item: item["recommended_budget"],
        reverse=True,
    )

    return {
        "total_budget": round(float(total_budget), 2),
        "allocation_method": "roas_proportional",
        "allocations": allocations,
        "message": (
            "Preliminary allocation based on historical channel ROAS. "
            "Review business constraints before applying changes."
        ),
    }
