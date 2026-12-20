
from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class MarketingPerformanceRecord(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    performance_id: int = Field(gt=0)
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
