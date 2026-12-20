
from datetime import date
from typing import Optional

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.data.db import get_db_engine
from app.data.schemas.marketing_schema import MarketingPerformanceRecord


MARKETING_COLUMNS = [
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


def load_marketing_dataframe(
    start_date: Optional[date | str] = None,
    end_date: Optional[date | str] = None,
    campaign_id: Optional[str] = None,
    channel: Optional[str] = None,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """
    Load daily campaign performance joined with campaign metadata.

    Supports filtering by:
    - Date range
    - Campaign ID
    - Marketing channel

    Returns a validated pandas DataFrame.
    """

    db_engine = engine or get_db_engine()

    filters = ["1=1"]
    params = {}

    if start_date:
        filters.append("cp.campaign_date >= :start_date")
        params["start_date"] = start_date

    if end_date:
        filters.append("cp.campaign_date <= :end_date")
        params["end_date"] = end_date

    if campaign_id:
        filters.append("cp.campaign_id = :campaign_id")
        params["campaign_id"] = campaign_id

    if channel:
        filters.append("LOWER(c.channel) = LOWER(:channel)")
        params["channel"] = channel

    where_clause = " AND ".join(filters)

    query = text(f"""
        SELECT
            cp.performance_id,
            cp.campaign_id,
            c.campaign_name,
            c.channel,
            cp.campaign_date,
            cp.ad_spend,
            cp.impressions,
            cp.clicks,
            cp.conversions,
            cp.attributed_revenue,
            cp.new_customers
        FROM marketing.campaign_performance cp
        JOIN marketing.campaigns c
            ON cp.campaign_id = c.campaign_id
        WHERE {where_clause}
        ORDER BY cp.campaign_date, cp.campaign_id;
    """)

    with db_engine.connect() as conn:
        raw_df = pd.read_sql(
            query,
            conn,
            params=params,
        )

    if raw_df.empty:
        return pd.DataFrame(columns=MARKETING_COLUMNS)

    validated_records = [
        MarketingPerformanceRecord.model_validate(record)
        for record in raw_df.to_dict(orient="records")
    ]

    df = pd.DataFrame(
        [record.model_dump() for record in validated_records],
        columns=MARKETING_COLUMNS,
    )

    df["campaign_date"] = pd.to_datetime(df["campaign_date"])

    float_columns = [
        "ad_spend",
        "attributed_revenue",
    ]

    integer_columns = [
        "performance_id",
        "impressions",
        "clicks",
        "conversions",
        "new_customers",
    ]

    for col in float_columns:
        df[col] = df[col].astype(float)

    for col in integer_columns:
        df[col] = df[col].astype(int)

    return df
