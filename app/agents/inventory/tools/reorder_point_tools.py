
from typing import Optional

from langchain_core.tools import tool

from app.agents.inventory.services.reorder_point_service import (
    ReorderPointService,
)
from app.agents.inventory.repositories.reorder_point_repository import (
    ReorderPointRepository,
)


def create_reorder_point_monitoring_tool(service=None):

    reorder_service = (
        service
        if service is not None
        else ReorderPointService(
            repository=ReorderPointRepository()
        )
    )

    @tool("reorder_point_monitoring_tool")
    def reorder_point_monitoring_tool(
        analysis_period_days: int = 30,
        fast_moving_daily_demand_threshold: float = 2.5,
        slow_moving_daily_demand_threshold: float = 1.0,
        preventive_consumption_threshold: float = 0.8,
        near_reorder_buffer_pct: float = 0.15,
        default_lead_time_days: Optional[float] = None,
    ) -> dict:
        """
        Monitor inventory against demand-based reorder points and preventive
        reorder thresholds across products and warehouses, considering demand
        velocity, historical supplier lead times, safety stock, target stock,
        and open incoming purchase orders.
        """

        results = reorder_service.monitor_reorder_points(
            analysis_period_days=analysis_period_days,
            fast_moving_daily_demand_threshold=fast_moving_daily_demand_threshold,
            slow_moving_daily_demand_threshold=slow_moving_daily_demand_threshold,
            preventive_consumption_threshold=preventive_consumption_threshold,
            near_reorder_buffer_pct=near_reorder_buffer_pct,
            default_lead_time_days=default_lead_time_days,
        )

        formatted_results = []

        for row in results:
            formatted_results.append({
                **row,
                "as_of_date": (
                    row["as_of_date"].isoformat()
                    if row["as_of_date"] is not None
                    else None
                ),
            })

        return {
            "record_count": len(formatted_results),
            "reorder_results": formatted_results,
        }

    return reorder_point_monitoring_tool
