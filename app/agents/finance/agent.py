from typing import Any, Optional
from app.agents.base_agent import BaseAgent
from app.agents.finance.analytics import compute_financial_metrics
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import (
    AgentError,
    AgentOutput,
    Finding,
    Recommendation,
)
from app.data.sources.finance_loader import load_budgets_dataframe, load_finance_dataframe


class FinanceAgent(BaseAgent):
    name = "finance_agent"

    def run(self, agent_input: AgentInput) -> AgentOutput:
        ctx: dict[str, Any] = agent_input.context or {}
        constraints: dict[str, Any] = agent_input.constraints or {}

        # Support optional CSV fallback if a .csv path was passed in context or data_references
        csv_path: Optional[str] = ctx.get("finance_csv_path")
        if not csv_path:
            for ref in agent_input.data_references:
                if isinstance(ref, str) and ref.endswith(".csv"):
                    csv_path = ref
                    break

        start_date: Optional[str] = ctx.get("start_date") or constraints.get("start_date")
        end_date: Optional[str] = ctx.get("end_date") or constraints.get("end_date")
        product_id: Optional[str] = ctx.get("product_id") or constraints.get("product_id")

        df = load_finance_dataframe(
            csv_path=csv_path,
            start_date=start_date,
            end_date=end_date,
            product_id=product_id,
        )

        budgets_df = None
        if csv_path is None:
            budgets_df = load_budgets_dataframe(
                start_date=start_date,
                end_date=end_date,
            )

        analysis = compute_financial_metrics(df, budgets_df=budgets_df)
        pnl = analysis["pnl"]
        budget_info = analysis["budget_analysis"]
        products = analysis["product_profitability"]
        anomalies = analysis["anomalies"]

        if not pnl:
            return AgentOutput(
                request_id=agent_input.request_id,
                task_id=agent_input.task_id,
                agent_name=self.name,
                status="partial",
                summary="No financial records matched the requested date range or product filter.",
                metrics={},
                findings=[],
                assumptions=["Checked completed sales orders and finance expense transactions."],
                risks=anomalies,
                recommendations=[
                    Recommendation(
                        action="Adjust query date range or product_id filter.",
                        reason="No matching financial records were found in the database.",
                        priority="medium",
                    )
                ],
                errors=[
                    AgentError(
                        code="NO_FINANCIAL_DATA",
                        message="No records returned for the specified filter parameters.",
                    )
                ],
            )

        top_product = products[0] if products else None
        bottom_product = products[-1] if products else None

        findings: list[Finding] = [
            Finding(
                title="Revenue & Profitability Overview",
                description=(
                    f"Realized net revenue reached {pnl['total_revenue']:,.2f} EGP with a gross margin of "
                    f"{pnl['gross_margin_pct']}% and net profit margin of {pnl['net_margin_pct']}%."
                ),
                evidence=[
                    f"Gross Revenue: {pnl['gross_revenue']:,.2f} EGP",
                    f"Discounts: {pnl['total_discounts']:,.2f} EGP ({pnl['discount_rate_pct']}%)",
                    f"Net Profit: {pnl['net_profit']:,.2f} EGP",
                ],
            ),
            Finding(
                title="Cost Structure Breakdown",
                description=(
                    f"Total operating and direct expenses reached {pnl['total_expenses']:,.2f} EGP "
                    f"across COGS, fulfillment, operations, and marketing."
                ),
                evidence=[
                    f"COGS: {pnl['total_cogs']:,.2f} EGP",
                    f"Shipping & Packaging: {pnl['total_shipping_cost'] + pnl['total_packaging_cost']:,.2f} EGP",
                    f"Operations & Overhead: {pnl['total_operational_cost'] + pnl['total_other_operating_cost']:,.2f} EGP",
                    f"Marketing Ad Spend: {pnl['total_marketing_cost']:,.2f} EGP",
                ],
            ),
        ]

        if top_product:
            label = top_product.get("product_name", top_product["product_id"])
            findings.append(
                Finding(
                    title="Top Profit Contributor",
                    description=(
                        f"{label} ({top_product['product_id']}) generated the highest net profit "
                        f"at {top_product['net_profit']:,.2f} EGP ({top_product['net_margin_pct']}% margin)."
                    ),
                    evidence=[
                        f"Revenue: {top_product['revenue']:,.2f} EGP",
                        f"Units Sold: {top_product['units_sold']}",
                    ],
                )
            )

        if budget_info and "total_variance" in budget_info:
            dept_evidence = [
                f"{dept}: {info['actual']:,.2f} / {info['allocated']:,.2f} EGP ({info['utilization_pct']}%)"
                for dept, info in budget_info.get("by_department", {}).items()
            ]
            findings.append(
                Finding(
                    title="Departmental Budget Utilization",
                    description=(
                        f"Overall budget utilization stands at {budget_info.get('overall_utilization_pct', 0)}% "
                        f"with a net variance of {budget_info['total_variance']:,.2f} EGP."
                    ),
                    evidence=dept_evidence,
                )
            )

        recommendations: list[Recommendation] = []
        if bottom_product and bottom_product["net_margin_pct"] < 15.0:
            b_label = bottom_product.get("product_name", bottom_product["product_id"])
            recommendations.append(
                Recommendation(
                    action=f"Audit pricing and unit cost for {b_label} ({bottom_product['product_id']}).",
                    reason=f"Net profit margin is low at {bottom_product['net_margin_pct']}%.",
                    priority="high",
                )
            )

        if pnl["discount_rate_pct"] > 10.0:
            recommendations.append(
                Recommendation(
                    action="Enforce tighter promotional discount guardrails.",
                    reason=f"Discount rate reached {pnl['discount_rate_pct']}% of gross revenue, compressing margins.",
                    priority="medium",
                )
            )

        for dept, info in budget_info.get("by_department", {}).items():
            if info["variance"] < 0:
                recommendations.append(
                    Recommendation(
                        action=f"Review and reallocate {dept} department spending.",
                        reason=f"{dept} exceeded its allocated budget by {abs(info['variance']):,.2f} EGP.",
                        priority="high",
                    )
                )

        if not recommendations:
            recommendations.append(
                Recommendation(
                    action="Scale inventory and ad allocation for top-margin SKUs.",
                    reason="All tracked departments are within budget and margins remain healthy.",
                    priority="low",
                )
            )

        summary = (
            f"Financial analysis ({analysis['period']['start_date']} to {analysis['period']['end_date']}): "
            f"Net Revenue = {pnl['total_revenue']:,.2f} EGP, Net Profit = {pnl['net_profit']:,.2f} EGP "
            f"({pnl['net_margin_pct']}% net margin)."
        )

        return AgentOutput(
            request_id=agent_input.request_id,
            task_id=agent_input.task_id,
            agent_name=self.name,
            status="completed",
            summary=summary,
            findings=findings,
            metrics={
                "pnl": pnl,
                "budget_analysis": budget_info,
                "top_products": products[:5],
                "bottom_products": products[-5:],
                "monthly_trends": analysis["monthly_trends"],
            },
            assumptions=[
                "Only completed orders from sales.orders are included in realized revenue.",
                "Shared daily operational overhead and ad spend are allocated proportionally by daily product revenue.",
            ],
            risks=anomalies,
            recommendations=recommendations,
            errors=[],
        )