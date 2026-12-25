
from typing import Optional

from langchain_core.tools import tool

from app.agents.inventory.services.replenishment_requirement_service import (
    ReplenishmentRequirementService,
)
from app.agents.inventory.repositories.replenishment_requirement_repository import (
    ReplenishmentRequirementRepository,
)


def create_replenishment_requirement_analysis_tool(service=None):

    replenishment_service = (
        service
        if service is not None
        else ReplenishmentRequirementService(
            repository=ReplenishmentRequirementRepository()
        )
    )

    @tool("replenishment_requirement_analysis_tool")
    def replenishment_requirement_analysis_tool(
        analysis_period_days: int = 30,
        fast_moving_daily_demand_threshold: float = 2.5,
        slow_moving_daily_demand_threshold: float = 1.0,
        preventive_consumption_threshold: float = 0.8,
        default_lead_time_days: Optional[float] = None,
    ) -> dict:
        """
        Calculate recommended replenishment quantities, urgency status,
        estimated replenishment costs, required storage volumes, and
        warehouse capacity feasibility across products and warehouses
        for downstream planning and optimization (does not place orders).
        """

        analysis = (
            replenishment_service.analyze_replenishment_requirements(
                analysis_period_days=analysis_period_days,
                fast_moving_daily_demand_threshold=(
                    fast_moving_daily_demand_threshold
                ),
                slow_moving_daily_demand_threshold=(
                    slow_moving_daily_demand_threshold
                ),
                preventive_consumption_threshold=(
                    preventive_consumption_threshold
                ),
                default_lead_time_days=default_lead_time_days,
            )
        )

        formatted_results = []
        for row in analysis["replenishment_results"]:
            formatted_results.append({
                **row,
                "snapshot_date": (
                    row["snapshot_date"].isoformat()
                    if row["snapshot_date"] is not None
                    else None
                ),
                "analysis_as_of_date": (
                    row["analysis_as_of_date"].isoformat()
                    if row["analysis_as_of_date"] is not None
                    else None
                ),
            })

        return {
            **analysis,
            "record_count": len(formatted_results),
            "as_of_date": (
                analysis["as_of_date"].isoformat()
                if analysis["as_of_date"] is not None
                else None
            ),
            "replenishment_results": formatted_results,
        }

    return replenishment_requirement_analysis_tool
