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

    product_cost: Decimal = Field(ge=0)
    shipping_cost: Decimal = Field(ge=0)
    marketing_cost: Decimal = Field(ge=0)
    operational_cost: Decimal = Field(ge=0)
    discounts: Decimal = Field(ge=0)
    revenue: Decimal = Field(ge=0)
    budget: Decimal = Field(ge=0)