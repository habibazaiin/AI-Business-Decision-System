
import pytest
from pydantic import ValidationError

from app.contracts.prediction_contracts import (
    PredictionInput,
    PredictionOutput,
    ForecastSeries,
)


def test_valid_prediction_input():

    result = PredictionInput(
        request_id="REQ-001",
        user_query="Forecast next quarter sales",
        objective="Maximize revenue",
        time_period="next 3 months",
        forecast_targets=["sales"],
        forecast_frequency="monthly",
    )

    assert result.request_id == "REQ-001"
    assert result.forecast_targets == ["sales"]


def test_valid_forecast_series():

    forecast = ForecastSeries(
        target="sales",
        periods=["2027-01", "2027-02"],
        predicted_values=[100000, 120000],
        unit="EGP",
        lower_bounds=[90000, 110000],
        upper_bounds=[110000, 130000],
    )

    assert len(forecast.periods) == 2
    assert len(forecast.predicted_values) == 2


def test_forecast_rejects_mismatched_values():

    with pytest.raises(ValidationError):
        ForecastSeries(
            target="sales",
            periods=["2027-01", "2027-02"],
            predicted_values=[100000],
        )


def test_forecast_rejects_invalid_lower_bounds():

    with pytest.raises(ValidationError):
        ForecastSeries(
            target="sales",
            periods=["2027-01", "2027-02"],
            predicted_values=[100000, 120000],
            lower_bounds=[90000],
        )


def test_valid_prediction_output():

    result = PredictionOutput(
        request_id="REQ-001",
        status="completed",
        forecasts={
            "sales": ForecastSeries(
                target="sales",
                periods=["2027-01"],
                predicted_values=[120000],
            )
        },
    )

    assert result.status == "completed"
    assert result.forecasts["sales"].predicted_values == [120000]


def test_prediction_rejects_invalid_status():

    with pytest.raises(ValidationError):
        PredictionOutput(
            request_id="REQ-001",
            status="success",
        )


def test_prediction_error_structure():

    result = PredictionOutput(
        request_id="REQ-001",
        status="partial",
        errors=[
            {
                "code": "INSUFFICIENT_DATA",
                "message": "Not enough historical data.",
            }
        ],
    )

    assert result.errors[0].code == "INSUFFICIENT_DATA"
