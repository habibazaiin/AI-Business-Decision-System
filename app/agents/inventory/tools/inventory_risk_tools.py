
from langchain_core.tools import tool

from app.agents.inventory.services.inventory_risk_service import (
    InventoryRiskService,
)
from app.agents.inventory.repositories.inventory_risk_repository import (
    InventoryRiskRepository,
)


def create_inventory_risk_assessment_tool(service=None):

    risk_service = (
        service
        if service is not None
        else InventoryRiskService(
            repository=InventoryRiskRepository()
        )
    )

    @tool("inventory_risk_assessment_tool")
    def inventory_risk_assessment_tool(
        analysis_period_days: int = 30,
        max_days_of_supply: int = 120,
        minimum_confidence: float = 0.5,
        minimum_snapshot_coverage: float = 0.8,
        minimum_po_observations: int = 2,
    ) -> dict:
        """
        Perform a comprehensive multi-dimensional inventory risk assessment
        across products and warehouses, evaluating product-level stockout,
        overstock, demand uncertainty, and supplier dependency risks
        separately from warehouse-level storage capacity utilization.
        """

        assessment = risk_service.assess_risks(
            analysis_period_days=analysis_period_days,
            max_days_of_supply=max_days_of_supply,
            minimum_confidence=minimum_confidence,
            minimum_snapshot_coverage=minimum_snapshot_coverage,
            minimum_po_observations=minimum_po_observations,
        )

        formatted_results = []
        for row in assessment["risk_results"]:
            formatted_results.append({
                **row,
                "as_of_date": (
                    row["as_of_date"].isoformat()
                    if row["as_of_date"] is not None
                    else None
                ),
            })

        return {
            **assessment,
            "record_count": len(formatted_results),
            "risk_results": formatted_results,
        }

    return inventory_risk_assessment_tool
