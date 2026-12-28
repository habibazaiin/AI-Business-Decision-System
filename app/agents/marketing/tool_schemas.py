
from datetime import date
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DateRangeSchema(BaseModel):
    """Shared date filters used by marketing tools."""

    model_config = ConfigDict(extra="forbid",str_strip_whitespace=True,)

    start_date: Optional[date] = Field(
        default=None,
        description="Start date of the analysis period, inclusive. Format: YYYY-MM-DD.",
    )

    end_date: Optional[date] = Field(
        default=None,
        description="End date of the analysis period, inclusive. Format: YYYY-MM-DD.",
    )

    @model_validator(mode="after")
    def validate_date_range(self):
        if (
            self.start_date is not None
            and self.end_date is not None
            and self.start_date > self.end_date
        ):
            raise ValueError("start_date cannot be later than end_date.")

        return self


class CampaignPerformanceInput(DateRangeSchema):
    """Arguments for retrieving campaign performance metrics."""

    campaign_id: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Optional campaign ID to analyze, such as CMP_001.",
    )

    channel: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Optional marketing channel filter, such as Facebook, Google, or TikTok.",
    )


class ChannelComparisonInput(DateRangeSchema):
    """Arguments for comparing marketing channels."""

    pass


class CampaignEffectivenessInput(DateRangeSchema):
    """Arguments for evaluating campaign effectiveness."""

    channel: Optional[str] = Field(
        default=None,
        min_length=1,
        description=(
            "Optional marketing channel filter. "
            "This tool evaluates multiple campaigns and does not "
            "support filtering by campaign_id."
        ),
    )


class CustomerAcquisitionInput(DateRangeSchema):
    """Arguments for analyzing customer acquisition."""

    channel: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Optional channel filter for customer acquisition analysis.",
    )


class BudgetRecommendationsInput(DateRangeSchema):
    """Arguments for generating historical-ROAS-based budget recommendations."""

    total_budget: Optional[float] = Field(
        default=None,
        ge=0,
        description=(
            "Total budget to allocate across eligible marketing channels. "
            "If omitted, the tool uses historical total ad spend as the budget."
        ),
    )
