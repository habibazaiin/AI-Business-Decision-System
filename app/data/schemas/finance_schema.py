from datetime import date
from decimal import Decimal
from pydantic import BaseModel, ConfigDict, Field


class FinanceRecord(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    transaction_id: str = Field(min_length=1)
    date: date
    product_id: str = Field(min_length=1)
    channel: str = Field(min_length=1)

    order_count: int = Field(ge=0)
    product_cost: Decimal = Field(ge=0)
    shipping_cost: Decimal = Field(ge=0)
    marketing_cost: Decimal = Field(ge=0)
    operational_cost: Decimal = Field(ge=0)
    discounts: Decimal = Field(ge=0)
    refunds: Decimal = Field(ge=0)
    tax_amount: Decimal = Field(ge=0)
    revenue: Decimal = Field(ge=0)
    net_revenue: Decimal = Field(ge=0)
    budget: Decimal = Field(ge=0)