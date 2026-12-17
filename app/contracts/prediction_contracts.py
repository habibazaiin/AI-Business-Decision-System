
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class PredictionInput(BaseModel):

    request_id: str

    user_query: str

    objective: str

    # Forecast horizon, for example: next 3 months
    time_period: str | None = None

    # What should the component forecast?
    # Example: ["sales", "product_demand", "revenue"]
    forecast_targets: list[str] = Field(
        default_factory=list
    )

    # Example: daily, weekly, monthly
    forecast_frequency: str | None = None

    # Structured results from department agents
    agent_results: dict[str, Any] = Field(
        default_factory=dict
    )

    # Historical data prepared for forecasting
    historical_data: dict[str, Any] = Field(
        default_factory=dict
    )


class ForecastSeries(BaseModel):

    target: str

    # Example: ["2027-01", "2027-02", "2027-03"]
    periods: list[str] = Field(
        default_factory=list
    )

    # Predicted numerical values for each period
    predicted_values: list[float] = Field(
        default_factory=list
    )

    unit: str | None = None

    # Optional prediction interval
    lower_bounds: list[float] | None = None
    upper_bounds: list[float] | None = None

    model_name: str | None = None

    @model_validator(mode="after")
    def validate_forecast_lengths(self):

        expected_length = len(self.periods)

        if len(self.predicted_values) != expected_length:
            raise ValueError(
                "Periods and predicted_values must have the same length."
            )

        if (
            self.lower_bounds is not None
            and len(self.lower_bounds) != expected_length
        ):
            raise ValueError(
                "Periods and lower_bounds must have the same length."
            )

        if (
            self.upper_bounds is not None
            and len(self.upper_bounds) != expected_length
        ):
            raise ValueError(
                "Periods and upper_bounds must have the same length."
            )

        return self


class PredictionError(BaseModel):

    code: str

    message: str


class PredictionOutput(BaseModel):

    request_id: str

    status: Literal[
        "completed",
        "partial",
        "failed"
    ]

    # Key = forecast target, value = its forecast series
    forecasts: dict[str, ForecastSeries] = Field(
        default_factory=dict
    )

    metrics: dict[str, Any] = Field(
        default_factory=dict
    )

    assumptions: list[str] = Field(
        default_factory=list
    )

    risks: list[str] = Field(
        default_factory=list
    )

    errors: list[PredictionError] = Field(
        default_factory=list
    )
