
# Define Pydantic schemas for Sales database records, query filters, and aggregated results.

from datetime import date, datetime
from decimal import Decimal
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ============================================================
# Raw Database Record Models
# ============================================================

class SalesOrderRecord(BaseModel):
    """One row of sales.orders."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    order_id: str
    customer_id: Optional[str] = None
    order_date: datetime
    channel: str
    region: Optional[str] = None
    order_status: str


class SalesOrderItemRecord(BaseModel):
    """One row of sales.order_items.

    discount_amount is the total discount on this order line,
    not a per-unit amount.
    Net line revenue = quantity * unit_price - discount_amount.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    order_item_id: int
    order_id: str
    product_id: str
    quantity: int
    unit_price: Decimal
    discount_amount: Decimal


class SalesProductRecord(BaseModel):
    """One row of shared.products.

    selling_price is the current catalogue price.
    It must not replace historical order_items.unit_price.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    product_id: str
    product_name: str
    category: str
    selling_price: Decimal
    weight_kg: Optional[Decimal] = None
    volume_m3: Optional[Decimal] = None
    is_active: bool


class SalesCustomerRecord(BaseModel):
    """One row of shared.customers."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    customer_id: str
    region: Optional[str] = None
    customer_segment: Optional[str] = None


# ============================================================
# Sales Query Filters
# ============================================================

class SalesQueryFilters(BaseModel):
    """Optional filters accepted by Sales data loader functions."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    start_date: Optional[date] = None
    end_date: Optional[date] = None
    product_id: Optional[str] = None
    customer_id: Optional[str] = None
    order_status: Optional[str] = None

    @model_validator(mode="after")
    def check_date_range(self) -> "SalesQueryFilters":
        """Ensure the start date is not later than the end date."""

        if self.start_date is not None and self.end_date is not None:
            if self.start_date > self.end_date:
                raise ValueError("start_date must not be later than end_date.")

        return self


# ============================================================
# Aggregated Sales Result Models
# ============================================================

class DailyProductSales(BaseModel):
    """Aggregated sales for one calendar date and one product.

    Row grain: one row per (sale_date, product_id).
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    sale_date: date
    product_id: str
    product_name: str
    category: str
    total_quantity: int = Field(ge=0)
    gross_revenue: Decimal = Field(ge=0)
    total_discount: Decimal = Field(ge=0)
    net_revenue: Decimal = Field(ge=0)
    order_count: int = Field(ge=0)


class OrderSummary(BaseModel):
    """Aggregated totals for one order.

    Row grain: one row per order_id.
    Customer-related fields are optional because an order may
    have no linked customer.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    order_id: str
    order_date: datetime
    customer_id: Optional[str] = None
    region: Optional[str] = None
    customer_segment: Optional[str] = None
    channel: str
    order_status: str
    total_quantity: int = Field(ge=0)
    gross_revenue: Decimal = Field(ge=0)
    total_discount: Decimal = Field(ge=0)
    net_revenue: Decimal = Field(ge=0)
    total_items: int = Field(ge=0)


class ProductSummary(BaseModel):
    """Aggregated sales for one product over the requested period.

    Includes products with no sales, with zero aggregate totals.
    selling_price is the current catalogue price, not a historical
    transaction price.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    product_id: str
    product_name: str
    category: str
    selling_price: Decimal = Field(ge=0)
    is_active: bool
    total_quantity: int = Field(ge=0)
    gross_revenue: Decimal = Field(ge=0)
    total_discount: Decimal = Field(ge=0)
    net_revenue: Decimal = Field(ge=0)
    order_count: int = Field(ge=0)


class CustomerSummary(BaseModel):
    """Aggregated sales for one customer over the requested period.

    Includes customers with no orders, with zero aggregate totals.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    customer_id: str
    region: Optional[str] = None
    customer_segment: Optional[str] = None
    order_count: int = Field(ge=0)
    total_quantity: int = Field(ge=0)
    gross_revenue: Decimal = Field(ge=0)
    total_discount: Decimal = Field(ge=0)
    net_revenue: Decimal = Field(ge=0)


class OrderStatusBreakdown(BaseModel):
    """Aggregated totals for each order status.

    Includes all statuses, such as completed, returned, and cancelled.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    order_status: str
    order_count: int = Field(ge=0)
    total_quantity: int = Field(ge=0)
    gross_revenue: Decimal = Field(ge=0)
    total_discount: Decimal = Field(ge=0)
    net_revenue: Decimal = Field(ge=0)
    