
from langchain_core.tools import tool

from app.agents.inventory.services.stockout_detection_service import (
    StockoutDetectionService
)
from app.agents.inventory.repositories.stockout_detection_repository import (
    StockoutDetectionRepository
)


def create_stockout_detection_tool(service=None):

    stockout_service = (
        service
        if service is not None
        else StockoutDetectionService(
            repository=StockoutDetectionRepository()
        )
    )

    @tool("stockout_detection_tool")
    def stockout_detection_tool(
        analysis_period_days: int = 30
    ) -> dict:
        """
        Detect current and potential stockouts across products
        and warehouses using historical sales and incoming shipments.
        """

        results = stockout_service.detect_stockouts(
            analysis_period_days=analysis_period_days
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
                "projected_stockout_date": (
                    row["projected_stockout_date"].isoformat()
                    if row["projected_stockout_date"] is not None
                    else None
                )
            })

        return {
            "record_count": len(formatted_results),
            "stockout_results": formatted_results
        }

    return stockout_detection_tool
