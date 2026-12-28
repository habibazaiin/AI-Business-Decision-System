
import pandas as pd
import pytest

from app.agents.marketing import tools


@pytest.fixture
def marketing_df():
    return pd.DataFrame(
        [
            {
                "performance_id": 1,
                "campaign_id": "CMP_001",
                "campaign_name": "Facebook Campaign",
                "channel": "Facebook",
                "campaign_date": pd.Timestamp("2025-01-01"),
                "ad_spend": 1000.0,
                "impressions": 10000,
                "clicks": 500,
                "conversions": 50,
                "attributed_revenue": 4000.0,
                "new_customers": 20,
            },
            {
                "performance_id": 2,
                "campaign_id": "CMP_002",
                "campaign_name": "Google Campaign",
                "channel": "Google",
                "campaign_date": pd.Timestamp("2025-01-15"),
                "ad_spend": 2000.0,
                "impressions": 20000,
                "clicks": 600,
                "conversions": 30,
                "attributed_revenue": 5000.0,
                "new_customers": 40,
            },
        ]
    )


@pytest.fixture
def empty_marketing_df():
    return pd.DataFrame(
        columns=[
            "performance_id",
            "campaign_id",
            "campaign_name",
            "channel",
            "campaign_date",
            "ad_spend",
            "impressions",
            "clicks",
            "conversions",
            "attributed_revenue",
            "new_customers",
        ]
    )


@pytest.fixture
def mock_loader(monkeypatch, marketing_df):
    calls = []

    def fake_loader(**kwargs):
        calls.append(kwargs)
        return marketing_df.copy()

    monkeypatch.setattr(
        tools,
        "load_marketing_dataframe",
        fake_loader,
    )

    return calls


@pytest.fixture
def mock_empty_loader(monkeypatch, empty_marketing_df):
    calls = []

    def fake_loader(**kwargs):
        calls.append(kwargs)
        return empty_marketing_df.copy()

    monkeypatch.setattr(
        tools,
        "load_marketing_dataframe",
        fake_loader,
    )

    return calls


# --------------------------------------------------
# Shared response contract
# --------------------------------------------------

def assert_response_structure(response):
    assert set(response.keys()) == {
        "status",
        "data",
        "metadata",
        "message",
        "assumptions",
    }

    assert response["status"] in {"success", "no_data"}
    assert isinstance(response["data"], dict)
    assert isinstance(response["metadata"], dict)
    assert isinstance(response["metadata"]["filters"], dict)
    assert isinstance(response["assumptions"], list)


# --------------------------------------------------
# Date normalization and data loading
# --------------------------------------------------

def test_normalize_date_accepts_string():
    result = tools._normalize_date("2025-01-01")

    assert result == pd.Timestamp("2025-01-01").date()


def test_normalize_date_accepts_datetime():
    value = pd.Timestamp("2025-01-01 10:30:00").to_pydatetime()

    result = tools._normalize_date(value)

    assert result == pd.Timestamp("2025-01-01").date()


def test_normalize_date_accepts_none():
    assert tools._normalize_date(None) is None


def test_normalize_date_rejects_invalid_string():
    with pytest.raises(ValueError, match="Expected YYYY-MM-DD"):
        tools._normalize_date("invalid-date")


def test_normalize_date_rejects_unsupported_type():
    with pytest.raises(TypeError, match="Date filters must be"):
        tools._normalize_date(123)


def test_load_marketing_data_normalizes_filters(mock_loader):
    tools._load_marketing_data(
        start_date="2025-01-01",
        end_date="2025-01-31",
        campaign_id="CMP_001",
        channel="Facebook",
    )

    assert mock_loader == [
        {
            "start_date": pd.Timestamp("2025-01-01").date(),
            "end_date": pd.Timestamp("2025-01-31").date(),
            "campaign_id": "CMP_001",
            "channel": "Facebook",
        }
    ]


def test_load_marketing_data_rejects_invalid_date_range(mock_loader):
    with pytest.raises(
        ValueError,
        match="start_date cannot be later than end_date",
    ):
        tools._load_marketing_data(
            start_date="2025-02-01",
            end_date="2025-01-01",
        )

    assert mock_loader == []


# --------------------------------------------------
# get_campaign_performance
# --------------------------------------------------

def test_get_campaign_performance_success(
    monkeypatch,
    mock_loader,
    marketing_df,
):
    expected_metrics = {
        "roas": 3.0,
        "roi": 200.0,
    }

    analytics_mock = lambda df: expected_metrics

    monkeypatch.setattr(
        tools,
        "calculate_marketing_metrics",
        analytics_mock,
    )

    response = tools.get_campaign_performance(
        campaign_id="CMP_001",
        channel="Facebook",
        start_date="2025-01-01",
        end_date="2025-01-31",
    )

    assert_response_structure(response)

    assert response["status"] == "success"
    assert response["data"]["metrics"] == expected_metrics

    assert response["data"]["totals"] == {
        "ad_spend": 3000.0,
        "attributed_revenue": 9000.0,
        "impressions": 30000,
        "clicks": 1100,
        "conversions": 80,
        "new_customers": 60,
    }

    assert response["metadata"]["record_count"] == 2

    assert response["metadata"]["period"] == {
        "start_date": "2025-01-01",
        "end_date": "2025-01-15",
    }

    assert response["metadata"]["filters"]["campaign_id"] == "CMP_001"
    assert response["metadata"]["filters"]["channel"] == "Facebook"

    assert mock_loader[0]["campaign_id"] == "CMP_001"


def test_get_campaign_performance_no_data(
    monkeypatch,
    mock_empty_loader,
):
    response = tools.get_campaign_performance(
        campaign_id="CMP_UNKNOWN",
    )

    assert_response_structure(response)

    assert response["status"] == "no_data"
    assert response["data"] == {}
    assert response["metadata"]["record_count"] == 0
    assert response["metadata"]["period"] is None
    assert response["message"] is not None


# --------------------------------------------------
# compare_marketing_channels
# --------------------------------------------------

def test_compare_marketing_channels_success(
    monkeypatch,
    mock_loader,
):
    expected_channels = [
        {"channel": "Facebook", "roas": 4.0},
        {"channel": "Google", "roas": 2.5},
    ]

    monkeypatch.setattr(
        tools,
        "compare_channels",
        lambda df: expected_channels,
    )

    response = tools.compare_marketing_channels(
        start_date="2025-01-01",
        end_date="2025-01-31",
    )

    assert_response_structure(response)

    assert response["status"] == "success"
    assert response["data"]["channels"] == expected_channels
    assert response["metadata"]["record_count"] == 2


def test_compare_marketing_channels_no_data(mock_empty_loader):
    response = tools.compare_marketing_channels()

    assert_response_structure(response)

    assert response["status"] == "no_data"
    assert response["data"]["channels"] == []
    assert response["metadata"]["record_count"] == 0
    assert response["metadata"]["period"] is None


# --------------------------------------------------
# evaluate_marketing_campaigns
# --------------------------------------------------

def test_evaluate_marketing_campaigns_success(
    monkeypatch,
    mock_loader,
):
    expected_campaigns = [
        {
            "campaign_id": "CMP_001",
            "effectiveness": "strong",
        }
    ]

    monkeypatch.setattr(
        tools,
        "evaluate_campaign_effectiveness",
        lambda df: expected_campaigns,
    )

    response = tools.evaluate_marketing_campaigns(
        channel="Facebook",
    )

    assert_response_structure(response)

    assert response["status"] == "success"
    assert response["data"]["campaigns"] == expected_campaigns
    assert response["data"]["campaign_count"] == 1
    assert response["metadata"]["record_count"] == 2
    assert response["metadata"]["filters"]["channel"] == "Facebook"

    assert mock_loader[0]["channel"] == "Facebook"


def test_evaluate_marketing_campaigns_no_data(mock_empty_loader):
    response = tools.evaluate_marketing_campaigns(
        channel="Unknown",
    )

    assert_response_structure(response)

    assert response["status"] == "no_data"
    assert response["data"]["campaigns"] == []
    assert response["metadata"]["record_count"] == 0


# --------------------------------------------------
# get_customer_acquisition_insights
# --------------------------------------------------

def test_customer_acquisition_insights_success(
    monkeypatch,
    mock_loader,
):
    expected_acquisition = {
        "total_new_customers": 60,
        "overall_cac": 50.0,
    }

    monkeypatch.setattr(
        tools,
        "analyze_customer_acquisition",
        lambda df: expected_acquisition,
    )

    response = tools.get_customer_acquisition_insights(
        channel="Facebook",
    )

    assert_response_structure(response)

    assert response["status"] == "success"
    assert response["data"]["acquisition"] == expected_acquisition
    assert response["metadata"]["record_count"] == 2

    assert mock_loader[0]["channel"] == "Facebook"


def test_customer_acquisition_insights_no_data(mock_empty_loader):
    response = tools.get_customer_acquisition_insights()

    assert_response_structure(response)

    assert response["status"] == "no_data"
    assert response["data"]["acquisition"] == {}
    assert response["metadata"]["record_count"] == 0


# --------------------------------------------------
# get_marketing_budget_recommendations
# --------------------------------------------------

def test_budget_recommendations_success(
    monkeypatch,
    mock_loader,
):
    expected_recommendations = {
        "total_budget": 5000,
        "allocations": [
            {"channel": "Facebook", "recommended_budget": 3000},
            {"channel": "Google", "recommended_budget": 2000},
        ],
    }

    monkeypatch.setattr(
        tools,
        "recommend_budget_allocation",
        lambda df, total_budget=None: expected_recommendations,
    )

    response = tools.get_marketing_budget_recommendations(
        total_budget=5000,
        start_date="2025-01-01",
        end_date="2025-01-31",
    )

    assert_response_structure(response)

    assert response["status"] == "success"
    assert response["data"]["recommendations"] == expected_recommendations
    assert response["metadata"]["record_count"] == 2

    assert len(response["assumptions"]) == 3

    assert "historical channel ROAS" in response["assumptions"][0]


def test_budget_recommendations_passes_budget_to_analytics(
    monkeypatch,
    mock_loader,
):
    received_arguments = {}

    def fake_recommendation(df, total_budget=None):
        received_arguments["total_budget"] = total_budget
        return {"total_budget": total_budget}

    monkeypatch.setattr(
        tools,
        "recommend_budget_allocation",
        fake_recommendation,
    )

    tools.get_marketing_budget_recommendations(
        total_budget=7500,
    )

    assert received_arguments["total_budget"] == 7500


def test_budget_recommendations_no_data(mock_empty_loader):
    response = tools.get_marketing_budget_recommendations(
        total_budget=5000,
    )

    assert_response_structure(response)

    assert response["status"] == "no_data"
    assert response["data"]["recommendations"] == {}
    assert response["metadata"]["record_count"] == 0
    assert response["assumptions"] == []
