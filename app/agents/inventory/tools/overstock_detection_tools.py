
from langchain_core.tools import tool

from app.agents.inventory.services.overstock_detection_service import (
    OverstockDetectionService,
)
from app.agents.inventory.repositories.overstock_detection_repository import (
    OverstockDetectionRepository,
)


def create_overstock_detection_tool(service=None):

    overstock_service = (
        service
        if service is not None
        else OverstockDetectionService(
            repository=OverstockDetectionRepository()
        )
    )

    @tool("overstock_detection_tool")
    def overstock_detection_tool(
        analysis_period_days: int = 30,
        max_days_of_supply: int = 120,
    ) -> dict:
        """
        Detect excess inventory (overstock) across products and warehouses
        by comparing available stock against replenishment target stock levels
        and days of supply derived from historical sales demand.
        """

        results = overstock_service.detect_overstock(
            analysis_period_days=analysis_period_days,
            max_days_of_supply=max_days_of_supply,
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
            "overstock_results": formatted_results,
        }

    return overstock_detection_tool
