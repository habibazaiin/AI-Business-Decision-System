
from langchain_core.tools import tool

from app.agents.inventory.services.warehouse_capacity_service import (
    WarehouseCapacityService,
)
from app.agents.inventory.repositories.warehouse_capacity_repository import (
    WarehouseCapacityRepository,
)


def create_warehouse_capacity_analysis_tool(service=None):

    capacity_service = (
        service
        if service is not None
        else WarehouseCapacityService(
            repository=WarehouseCapacityRepository()
        )
    )

    @tool("warehouse_capacity_analysis_tool")
    def warehouse_capacity_analysis_tool(
        warning_utilization_pct: float = 75.0,
        high_utilization_pct: float = 85.0,
        critical_utilization_pct: float = 95.0,
        underutilized_threshold_pct: float = 20.0,
        top_space_consumers_limit: int = 5,
    ) -> dict:
        """
        Analyze physical storage capacity utilization across all warehouses
        using current on-hand inventory volumes, product unit volumes, and
        open incoming purchase orders to identify capacity constraints,
        projected breaches, underutilized space, and top space-consuming SKUs.
        """

        analysis = capacity_service.analyze_capacity(
            warning_utilization_pct=warning_utilization_pct,
            high_utilization_pct=high_utilization_pct,
            critical_utilization_pct=critical_utilization_pct,
            underutilized_threshold_pct=underutilized_threshold_pct,
            top_space_consumers_limit=top_space_consumers_limit,
        )

        formatted_results = []
        for row in analysis["warehouse_results"]:
            formatted_results.append({
                **row,
                "as_of_date": (
                    row["as_of_date"].isoformat()
                    if row["as_of_date"] is not None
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
            "warehouse_results": formatted_results,
        }

    return warehouse_capacity_analysis_tool
