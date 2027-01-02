
from langchain_core.tools import tool

from app.agents.inventory.services.stock_level_service import (
    StockLevelService
)


def create_stock_level_monitoring_tool(service=None):

    stock_service = (
        service if service is not None else StockLevelService()
    )

    @tool("stock_level_monitoring_tool")
    def stock_level_monitoring_tool() -> dict:
        """
        Retrieve the latest stock levels for all products
        across all warehouses.

        Returns on-hand, reserved, and available quantities
        for each product and warehouse.
        """

        stock_levels = stock_service.get_stock_levels()

        formatted_stock_levels = []

        for row in stock_levels:
            formatted_stock_levels.append({
                **row,
                "snapshot_date": (
                    row["snapshot_date"].isoformat()
                    if row["snapshot_date"] is not None
                    else None
                )
            })

        return {
            "record_count": len(formatted_stock_levels),
            "stock_levels": formatted_stock_levels
        }

    return stock_level_monitoring_tool
