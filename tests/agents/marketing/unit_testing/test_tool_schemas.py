
import pytest
from datetime import date
from pydantic import ValidationError

from app.agents.marketing.tool_schemas import (
    DateRangeSchema,
    CampaignPerformanceInput,
    ChannelComparisonInput,
    CampaignEffectivenessInput,
    CustomerAcquisitionInput,
    BudgetRecommendationsInput,
)


# --------------------------------------------------
# DateRangeSchema
# --------------------------------------------------

def test_date_range_accepts_valid_dates():
    schema = DateRangeSchema(
        start_date="2025-01-01",
        end_date="2025-01-31",
    )

    assert schema.start_date == date(2025, 1, 1)
    assert schema.end_date == date(2025, 1, 31)


def test_date_range_allows_missing_dates():
    schema = DateRangeSchema()

    assert schema.start_date is None
    assert schema.end_date is None


def test_date_range_rejects_start_date_after_end_date():
    with pytest.raises(ValidationError, match="start_date cannot be later"):
        DateRangeSchema(
            start_date="2025-02-01",
            end_date="2025-01-01",
        )


@pytest.mark.parametrize(
    "invalid_date",
    [
        "2025-13-01",
        "not-a-date",
        "2025/01/01",
    ],
)
def test_date_range_rejects_invalid_date_formats(invalid_date):
    with pytest.raises(ValidationError):
        DateRangeSchema(start_date=invalid_date)


# --------------------------------------------------
# CampaignPerformanceInput
# --------------------------------------------------

def test_campaign_performance_accepts_valid_filters():
    schema = CampaignPerformanceInput(
        campaign_id="CMP_001",
        channel="Facebook",
        start_date="2025-01-01",
        end_date="2025-01-31",
    )

    assert schema.campaign_id == "CMP_001"
    assert schema.channel == "Facebook"


def test_campaign_performance_allows_optional_filters():
    schema = CampaignPerformanceInput()

    assert schema.campaign_id is None
    assert schema.channel is None


@pytest.mark.parametrize("field", ["campaign_id", "channel"])
def test_campaign_performance_rejects_empty_filters(field):
    with pytest.raises(ValidationError):
        CampaignPerformanceInput(**{field: ""})


# --------------------------------------------------
# ChannelComparisonInput
# --------------------------------------------------

def test_channel_comparison_accepts_date_range():
    schema = ChannelComparisonInput(
        start_date="2025-01-01",
        end_date="2025-01-31",
    )

    assert schema.start_date == date(2025, 1, 1)
    assert schema.end_date == date(2025, 1, 31)


def test_channel_comparison_accepts_empty_input():
    schema = ChannelComparisonInput()

    assert schema.start_date is None
    assert schema.end_date is None


# --------------------------------------------------
# CampaignEffectivenessInput
# --------------------------------------------------

def test_campaign_effectiveness_accepts_channel():
    schema = CampaignEffectivenessInput(channel="Google")

    assert schema.channel == "Google"


def test_campaign_effectiveness_rejects_empty_channel():
    with pytest.raises(ValidationError):
        CampaignEffectivenessInput(channel="")


# --------------------------------------------------
# CustomerAcquisitionInput
# --------------------------------------------------

def test_customer_acquisition_accepts_channel():
    schema = CustomerAcquisitionInput(channel="Facebook")

    assert schema.channel == "Facebook"


def test_customer_acquisition_rejects_empty_channel():
    with pytest.raises(ValidationError):
        CustomerAcquisitionInput(channel="")


# --------------------------------------------------
# BudgetRecommendationsInput
# --------------------------------------------------

def test_budget_recommendations_accepts_valid_budget():
    schema = BudgetRecommendationsInput(total_budget=5000)

    assert schema.total_budget == 5000


def test_budget_recommendations_allows_missing_budget():
    schema = BudgetRecommendationsInput()

    assert schema.total_budget is None


def test_budget_recommendations_accepts_zero_budget():
    schema = BudgetRecommendationsInput(total_budget=0)

    assert schema.total_budget == 0


def test_budget_recommendations_rejects_negative_budget():
    with pytest.raises(ValidationError):
        BudgetRecommendationsInput(total_budget=-100)


# --------------------------------------------------
# Shared validation behavior
# --------------------------------------------------

def test_schemas_reject_unexpected_fields():
    with pytest.raises(ValidationError):
        CampaignPerformanceInput(
            campaign_id="CMP_001",
            unexpected_field="value",
        )


def test_schemas_strip_whitespace_from_strings():
    schema = CampaignPerformanceInput(
        campaign_id=" CMP_001 ",
        channel=" Facebook ",
    )

    assert schema.campaign_id == "CMP_001"
    assert schema.channel == "Facebook"
