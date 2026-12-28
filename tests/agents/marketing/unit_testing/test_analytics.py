
import pandas as pd
import pytest

from app.agents.marketing.analytics import (
    calculate_roas,
    calculate_roi,
    calculate_cac,
    calculate_ctr,
    calculate_conversion_rate,
    calculate_marketing_metrics,
    compare_channels,
    evaluate_campaign_effectiveness,
    analyze_customer_acquisition,
    recommend_budget_allocation,
)


@pytest.fixture
def marketing_df():
    """
    Controlled marketing dataset for analytics tests.

    Channel A:
        Spend: 1000
        Revenue: 4000
        Impressions: 10000
        Clicks: 500
        Conversions: 50
        New customers: 20

    Channel B:
        Spend: 2000
        Revenue: 4000
        Impressions: 20000
        Clicks: 400
        Conversions: 20
        New customers: 40
    """

    return pd.DataFrame([
        {
            "campaign_id": "CMP_001",
            "campaign_name": "Campaign A",
            "channel": "Channel A",
            "ad_spend": 1000.0,
            "attributed_revenue": 4000.0,
            "impressions": 10000,
            "clicks": 500,
            "conversions": 50,
            "new_customers": 20,
        },
        {
            "campaign_id": "CMP_002",
            "campaign_name": "Campaign B",
            "channel": "Channel B",
            "ad_spend": 2000.0,
            "attributed_revenue": 4000.0,
            "impressions": 20000,
            "clicks": 400,
            "conversions": 20,
            "new_customers": 40,
        },
    ])


@pytest.fixture
def empty_marketing_df():
    """Empty DataFrame with the required marketing columns."""

    return pd.DataFrame(columns=[
        "campaign_id",
        "campaign_name",
        "channel",
        "ad_spend",
        "attributed_revenue",
        "impressions",
        "clicks",
        "conversions",
        "new_customers",
    ])


# ---------------------------------------------------------
# Core KPI Tests
# ---------------------------------------------------------


def test_calculate_roas(marketing_df):
    result = calculate_roas(marketing_df)

    # Total revenue = 8000
    # Total spend = 3000
    assert result == pytest.approx(2.67, abs=0.01)


def test_calculate_roi(marketing_df):
    result = calculate_roi(marketing_df)

    # ((8000 - 3000) / 3000) * 100
    assert result == pytest.approx(166.67, abs=0.01)


def test_calculate_cac(marketing_df):
    result = calculate_cac(marketing_df)

    # Total spend = 3000
    # New customers = 60
    assert result == pytest.approx(50.0)


def test_calculate_ctr(marketing_df):
    result = calculate_ctr(marketing_df)

    # Total clicks = 900
    # Total impressions = 30000
    assert result == pytest.approx(3.0)


def test_calculate_conversion_rate(marketing_df):
    result = calculate_conversion_rate(marketing_df)

    # Total conversions = 70
    # Total clicks = 900
    assert result == pytest.approx(7.78, abs=0.01)


def test_calculate_marketing_metrics(marketing_df):
    result = calculate_marketing_metrics(marketing_df)

    assert result == {
        "roas": 2.67,
        "roi": 166.67,
        "cac": 50.0,
        "ctr": 3.0,
        "conversion_rate": 7.78,
    }


# ---------------------------------------------------------
# Zero-Denominator Tests
# ---------------------------------------------------------


def test_zero_ad_spend_returns_none_for_roas_and_roi(
    marketing_df,
):
    marketing_df["ad_spend"] = 0.0

    assert calculate_roas(marketing_df) is None
    assert calculate_roi(marketing_df) is None


def test_zero_customers_returns_none_for_cac(marketing_df):
    marketing_df["new_customers"] = 0

    assert calculate_cac(marketing_df) is None


def test_zero_impressions_returns_none_for_ctr(marketing_df):
    marketing_df["impressions"] = 0

    assert calculate_ctr(marketing_df) is None


def test_zero_clicks_returns_none_for_conversion_rate(
    marketing_df,
):
    marketing_df["clicks"] = 0

    assert calculate_conversion_rate(marketing_df) is None


# ---------------------------------------------------------
# Empty Dataset Tests
# ---------------------------------------------------------


def test_empty_dataset_returns_none_for_core_metrics(
    empty_marketing_df,
):
    assert calculate_roas(empty_marketing_df) is None
    assert calculate_roi(empty_marketing_df) is None
    assert calculate_cac(empty_marketing_df) is None
    assert calculate_ctr(empty_marketing_df) is None
    assert calculate_conversion_rate(empty_marketing_df) is None


def test_empty_dataset_returns_empty_marketing_metrics(
    empty_marketing_df,
):
    result = calculate_marketing_metrics(empty_marketing_df)

    assert result == {
        "roas": None,
        "roi": None,
        "cac": None,
        "ctr": None,
        "conversion_rate": None,
    }


def test_compare_channels_returns_empty_list(
    empty_marketing_df,
):
    assert compare_channels(empty_marketing_df) == []


def test_evaluate_campaign_effectiveness_returns_empty_list(
    empty_marketing_df,
):
    assert (
        evaluate_campaign_effectiveness(empty_marketing_df) == []
    )


def test_customer_acquisition_returns_empty_result(
    empty_marketing_df,
):
    result = analyze_customer_acquisition(empty_marketing_df)

    assert result == {
        "total_new_customers": 0,
        "total_ad_spend": 0.0,
        "overall_cac": None,
        "by_channel": [],
    }


# ---------------------------------------------------------
# Channel Comparison Tests
# ---------------------------------------------------------


def test_compare_channels_returns_correct_metrics(marketing_df):
    result = compare_channels(marketing_df)

    assert len(result) == 2

    # Channel A has ROAS 4.0, Channel B has ROAS 2.0.
    assert result[0]["channel"] == "Channel A"
    assert result[0]["roas"] == 4.0

    assert result[1]["channel"] == "Channel B"
    assert result[1]["roas"] == 2.0


def test_compare_channels_sorts_by_roas_descending(marketing_df):
    result = compare_channels(marketing_df)

    roas_values = [item["roas"] for item in result]

    assert roas_values == sorted(roas_values, reverse=True)


# ---------------------------------------------------------
# Campaign Effectiveness Tests
# ---------------------------------------------------------


def test_evaluate_campaign_effectiveness_returns_campaigns(
    marketing_df,
):
    result = evaluate_campaign_effectiveness(marketing_df)

    assert len(result) == 2

    # Both campaigns have different ROAS and CAC.
    assert result[0]["campaign_id"] == "CMP_001"
    assert result[1]["campaign_id"] == "CMP_002"

    assert all(
        item["effectiveness"] in {
            "strong",
            "needs_attention",
            "mixed",
            "insufficient_data",
        }
        for item in result
    )


def test_campaign_effectiveness_handles_missing_cac(
    marketing_df,
):
    marketing_df["new_customers"] = 0

    result = evaluate_campaign_effectiveness(marketing_df)

    assert all(
        item["effectiveness"] == "insufficient_data"
        for item in result
    )


# ---------------------------------------------------------
# Customer Acquisition Tests
# ---------------------------------------------------------


def test_customer_acquisition_calculates_overall_cac(
    marketing_df,
):
    result = analyze_customer_acquisition(marketing_df)

    assert result["total_new_customers"] == 60
    assert result["total_ad_spend"] == 3000.0
    assert result["overall_cac"] == 50.0


def test_customer_acquisition_compares_channels(marketing_df):
    result = analyze_customer_acquisition(marketing_df)

    assert len(result["by_channel"]) == 2

    # Both channels have CAC = 50.
    for channel in result["by_channel"]:
        assert channel["cac"] == 50.0


# ---------------------------------------------------------
# Budget Allocation Tests
# ---------------------------------------------------------


def test_budget_allocation_uses_roas_proportions(marketing_df):
    result = recommend_budget_allocation(
        marketing_df,
        total_budget=3000.0,
    )

    allocations = result["allocations"]

    assert result["total_budget"] == 3000.0
    assert result["allocation_method"] == "roas_proportional"
    assert len(allocations) == 2

    channel_a = next(
        item for item in allocations
        if item["channel"] == "Channel A"
    )

    channel_b = next(
        item for item in allocations
        if item["channel"] == "Channel B"
    )

    # ROAS A = 4, ROAS B = 2.
    # Budget A = 2000, Budget B = 1000.
    assert channel_a["recommended_budget"] == 2000.0
    assert channel_b["recommended_budget"] == 1000.0


def test_budget_allocation_uses_current_spend_by_default(
    marketing_df,
):
    result = recommend_budget_allocation(marketing_df)

    assert result["total_budget"] == 3000.0


def test_budget_allocation_rejects_negative_budget(
    marketing_df,
):
    with pytest.raises(ValueError, match="total_budget"):
        recommend_budget_allocation(
            marketing_df,
            total_budget=-100.0,
        )


def test_budget_allocation_handles_empty_dataset(
    empty_marketing_df,
):
    result = recommend_budget_allocation(empty_marketing_df)

    assert result["total_budget"] == 0.0
    assert result["allocations"] == []


def test_budget_allocation_handles_no_positive_roas(
    marketing_df,
):
    marketing_df["attributed_revenue"] = 0.0

    result = recommend_budget_allocation(
        marketing_df,
        total_budget=1000.0,
    )

    assert result["allocations"] == []
    assert "No channel has positive ROAS" in result["message"]
