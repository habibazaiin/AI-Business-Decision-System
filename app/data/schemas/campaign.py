
from datetime import date
from decimal import Decimal
from pydantic import BaseModel, Field, ConfigDict, model_validator


class CampaignRecord(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    campaign_id: str = Field(min_length=1)
    campaign_name: str = Field(min_length=1)

    channel: str = Field(min_length=1)
    campaign_date: date

    ad_spend: Decimal = Field(ge=0)
    impressions: int = Field(ge=0)
    clicks: int = Field(ge=0)
    conversions: int = Field(ge=0)

    attributed_revenue: Decimal = Field(ge=0)
    new_customers: int = Field(ge=0)
    attributed_profit: Decimal

    currency: str = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def validate_campaign_metrics(self):
        if self.clicks > self.impressions:
            raise ValueError("Clicks cannot exceed impressions")

        if self.conversions > self.clicks:
            raise ValueError("Conversions cannot exceed clicks")

        if self.new_customers > self.conversions:
            raise ValueError("New customers cannot exceed conversions")

        return self
