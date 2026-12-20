
import pandas as pd


def calculate_roas(df: pd.DataFrame) -> float | None:
    """Calculate Return on Ad Spend."""
    total_spend = df["ad_spend"].sum()
    total_revenue = df["attributed_revenue"].sum()

    if total_spend == 0:
        return None

    return float(total_revenue / total_spend)


def calculate_roi(df: pd.DataFrame) -> float | None:
    """Calculate simplified marketing ROI as a percentage."""
    total_spend = df["ad_spend"].sum()
    total_revenue = df["attributed_revenue"].sum()

    if total_spend == 0:
        return None

    return float(
        ((total_revenue - total_spend) / total_spend) * 100
    )


def calculate_cac(df: pd.DataFrame) -> float | None:
    """Calculate paid customer acquisition cost."""
    total_spend = df["ad_spend"].sum()
    total_new_customers = df["new_customers"].sum()

    if total_new_customers == 0:
        return None

    return float(total_spend / total_new_customers)


def calculate_ctr(df: pd.DataFrame) -> float | None:
    """Calculate Click Through Rate as a percentage."""
    total_impressions = df["impressions"].sum()
    total_clicks = df["clicks"].sum()

    if total_impressions == 0:
        return None

    return float(
        (total_clicks / total_impressions) * 100
    )


def calculate_conversion_rate(df: pd.DataFrame) -> float | None:
    """Calculate Conversion Rate as a percentage."""
    total_clicks = df["clicks"].sum()
    total_conversions = df["conversions"].sum()

    if total_clicks == 0:
        return None

    return float(
        (total_conversions / total_clicks) * 100
    )


def calculate_marketing_metrics(df: pd.DataFrame) -> dict:
    """
    Calculate all core marketing KPIs for a dataset.

    Returns None for metrics whose denominator is zero.
    """
    if df.empty:
        return {
            "roas": None,
            "roi": None,
            "cac": None,
            "ctr": None,
            "conversion_rate": None,
        }

    return {
        "roas": calculate_roas(df),
        "roi": calculate_roi(df),
        "cac": calculate_cac(df),
        "ctr": calculate_ctr(df),
        "conversion_rate": calculate_conversion_rate(df),
    }
