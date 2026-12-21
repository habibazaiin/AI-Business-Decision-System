from datetime import date
from decimal import Decimal
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class FinanceRecord(BaseModel):
    """
    Standardized CSV validator with unambiguous accounting semantics:
    - `gross_revenue` (or legacy alias `revenue`): gross sales BEFORE discounts and refunds.
    - `discounts`: promotional discounts deducted from gross sales.
    - `refunds`: customer refunds deducted from gross sales.
    - `tax_amount`: tax collected (tracked separately; never counted as company revenue).
    - Realized `net_revenue` is computed consistently as:
        Net Revenue = Gross Revenue - Discounts - Refunds
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="ignore",
    )

    transaction_id: str = Field(min_length=1)
    date: date
    product_id: str = Field(min_length=1)

    # Core required financial columns
    product_cost: Decimal = Field(ge=0)
    shipping_cost: Decimal = Field(ge=0)
    marketing_cost: Decimal = Field(ge=0)
    operational_cost: Decimal = Field(ge=0)
    discounts: Decimal = Field(ge=0)
    budget: Decimal = Field(ge=0)

    # Gross sales revenue (either `gross_revenue` or legacy column name `revenue`)
    gross_revenue: Optional[Decimal] = Field(default=None, ge=0)
    revenue: Optional[Decimal] = Field(default=None, ge=0)

    # Optional extended columns
    channel: Optional[str] = None
    product_name: Optional[str] = None
    category: Optional[str] = None
    department: Optional[str] = None
    order_count: int = Field(default=1, ge=0)
    units_sold: Optional[int] = Field(default=None, ge=0)
    packaging_cost: Decimal = Field(default=Decimal("0"), ge=0)
    other_operating_cost: Decimal = Field(default=Decimal("0"), ge=0)
    refunds: Decimal = Field(default=Decimal("0"), ge=0)
    tax_amount: Decimal = Field(default=Decimal("0"), ge=0)
    net_revenue: Optional[Decimal] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _ensure_gross_revenue(self) -> "FinanceRecord":
        if self.gross_revenue is None and self.revenue is None:
            raise ValueError("Either 'gross_revenue' or 'revenue' must be provided.")
        if self.gross_revenue is None and self.revenue is not None:
            if (
                self.net_revenue is not None
                and (self.discounts > 0 or self.refunds > 0)
                and abs(self.revenue - self.net_revenue) <= Decimal("0.01")
            ):
                raise ValueError(
                    "Ambiguous CSV revenue semantics: 'revenue' equals 'net_revenue' while "
                    "discounts/refunds are > 0. Provide 'gross_revenue' explicitly to avoid double deduction."
                )
            self.gross_revenue = self.revenue
        return self