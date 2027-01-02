"""Pydantic schemas for structured per-product Demand Forecasting (OR-ready)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


ForecastGranularity = Literal["daily", "weekly", "monthly"]


class ProductDemandHistoryRow(BaseModel):
    """Daily product demand aggregated by calendar date and region (read-only)."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    sale_date: date
    product_id: str
    product_name: str
    category: str
    selling_price: Decimal = Field(ge=0)
    is_active: bool
    region: Optional[str] = None
    total_quantity: int = Field(ge=0)
    gross_revenue: Decimal = Field(ge=0)
    total_discount: Decimal = Field(ge=0)
    net_revenue: Decimal = Field(ge=0)
    order_count: int = Field(ge=0)


class ProductDemandForecast(BaseModel):
    """Structured per-product demand forecast consumed by Operations Research."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    product_id: str
    product_name: Optional[str] = None
    category: Optional[str] = None
    forecast_period: str
    forecast_granularity: ForecastGranularity
    predicted_demand: float = Field(ge=0.0)
    forecast_lower_bound: float = Field(ge=0.0)
    forecast_upper_bound: float = Field(ge=0.0)
    forecast_confidence: float = Field(ge=0.0, le=1.0)
    expected_selling_price: float = Field(ge=0.0)
    demand_by_region: Optional[dict[str, float]] = None
    demand_by_warehouse: Optional[dict[str, float]] = None

    @model_validator(mode="after")
    def validate_prediction_interval(self) -> "ProductDemandForecast":
        """Ensure statistical interval consistency: lower <= predicted <= upper."""
        if self.forecast_lower_bound > self.predicted_demand:
            raise ValueError(
                f"forecast_lower_bound ({self.forecast_lower_bound}) cannot exceed "
                f"predicted_demand ({self.predicted_demand}) for {self.product_id}."
            )
        if self.predicted_demand > self.forecast_upper_bound:
            raise ValueError(
                f"predicted_demand ({self.predicted_demand}) cannot exceed "
                f"forecast_upper_bound ({self.forecast_upper_bound}) for {self.product_id}."
            )
        if self.forecast_lower_bound > self.forecast_upper_bound:
            raise ValueError(
                f"forecast_lower_bound ({self.forecast_lower_bound}) cannot exceed "
                f"forecast_upper_bound ({self.forecast_upper_bound}) for {self.product_id}."
            )
        return self


class DemandForecastResult(BaseModel):
    """Top-level structured demand forecast payload returned by demand_forecasting_tool."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    capability: Literal["demand_forecasting"] = "demand_forecasting"
    forecast_period: str
    forecast_granularity: ForecastGranularity
    history_window: dict[str, Optional[str]] = Field(default_factory=dict)
    interval_confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    model_method: str
    warehouse_data_available: bool = False
    data_gaps: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    forecasts: list[ProductDemandForecast] = Field(default_factory=list)
