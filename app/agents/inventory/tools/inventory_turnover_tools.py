
from langchain_core.tools import tool

from app.agents.inventory.services.inventory_turnover_service import (
    InventoryTurnoverService,
)
from app.agents.inventory.repositories.inventory_turnover_repository import (
    InventoryTurnoverRepository,
)


def create_inventory_turnover_analysis_tool(service=None):

    turnover_service = (
        service
        if service is not None
        else InventoryTurnoverService(
            repository=InventoryTurnoverRepository()
        )
    )

    @tool("inventory_turnover_analysis_tool")
    def inventory_turnover_analysis_tool(
        analysis_period_days: int = 30,
        low_turnover_threshold: float = 4.0,
        high_turnover_threshold: float = 12.0,
        minimum_snapshot_coverage: float = 0.8,
    ) -> dict:
        """
        Analyze unit-based inventory turnover across products and warehouses
        using historical snapshots and sales movements over a defined period.
        Returns period turnover, annualized turnover, days inventory
        outstanding (DIO), snapshot coverage, and movement classification.
        """

        results = turnover_service.analyze_turnover(
            analysis_period_days=analysis_period_days,
            low_turnover_threshold=low_turnover_threshold,
            high_turnover_threshold=high_turnover_threshold,
            minimum_snapshot_coverage=minimum_snapshot_coverage,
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
            "turnover_results": formatted_results,
        }

    return inventory_turnover_analysis_tool
