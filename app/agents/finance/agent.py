from typing import Any, Optional
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import (
    AgentError,
    AgentOutput,
    Finding,
    Recommendation,
)
from app.data.sources.finance_loader import load_finance_dataframe
from app.agents.finance import analytics


class FinanceAgent:
    name = "FinanceAgent"

    SUPPORTED_CAPABILITIES = {
        "revenue_analysis",
        "cost_analysis",
        "profit_margin_calculation",
        "budget_monitoring",
        "expense_analysis",
        "product_profitability_analysis",
        "financial_performance_comparison",
        "financial_feasibility_assessment",
    }

    def run(self, agent_input: AgentInput) -> AgentOutput:
        task_type = agent_input.task_type

        if task_type not in self.SUPPORTED_CAPABILITIES:
            return self._error_output(
                agent_input,
                code="UNSUPPORTED_CAPABILITY",
                message=f"FinanceAgent does not support task_type '{task_type}'.",
            )

        try:
            csv_path = self._resolve_csv_path(agent_input.data_references)
            start_date = agent_input.context.get("start_date")
            end_date = agent_input.context.get("end_date")

            df = load_finance_dataframe(
                csv_path=csv_path,
                start_date=start_date,
                end_date=end_date,
            )

            if df.empty:
                return self._error_output(
                    agent_input,
                    code="EMPTY_DATASET",
                    message="No financial records found for the requested period.",
                )

            metrics, summary, findings, recommendations, risks = self._execute_task(
                task_type=task_type,
                df=df,
                constraints=agent_input.constraints,
            )

            return AgentOutput(
                request_id=agent_input.request_id,
                task_id=agent_input.task_id,
                agent_name=self.name,
                status="completed",
                summary=summary,
                findings=findings,
                metrics=metrics,
                assumptions=[
                    "All figures are calculated in EGP from validated finance.csv records.",
                    "Net profit is computed as revenue minus product, shipping, marketing, and operational costs.",
                ],
                risks=risks,
                recommendations=recommendations,
                errors=[],
            )

        except Exception as exc:
            return self._error_output(
                agent_input,
                code="EXECUTION_ERROR",
                message=str(exc),
            )

    def _resolve_csv_path(self, data_references: list[str]) -> Optional[str]:
        for ref in data_references:
            if ref.endswith("finance.csv"):
                return ref
        return None

    def _execute_task(
        self,
        task_type: str,
        df,
        constraints: dict[str, Any],
    ) -> tuple[dict[str, Any], str, list[Finding], list[Recommendation], list[str]]:
        findings: list[Finding] = []
        recommendations: list[Recommendation] = []
        risks: list[str] = []

        if task_type == "revenue_analysis":
            metrics = analytics.revenue_analysis(df)
            summary = (
                f"Total revenue reached {metrics['total_revenue']:,.2f} EGP "
                f"(avg {metrics['avg_daily_revenue']:,.2f} EGP/day). "
                f"Best month: {metrics['best_month']}."
            )
            findings.append(
                Finding(
                    title="Revenue Performance",
                    description=f"Peak monthly revenue occurred in {metrics['best_month']}, while {metrics['worst_month']} had the lowest revenue.",
                    evidence=[f"Total discounts given: {metrics['total_discounts']:,.2f} EGP"],
                )
            )
            recommendations.append(
                Recommendation(
                    action=f"Replicate pricing and campaign strategies from {metrics['best_month']}.",
                    reason="It achieved the highest revenue across the analyzed period.",
                    priority="medium",
                )
            )

        elif task_type == "cost_analysis":
            metrics = analytics.cost_analysis(df)
            driver = metrics["largest_cost_driver"]
            summary = (
                f"Total costs amounted to {metrics['total_cost']:,.2f} EGP. "
                f"The largest cost driver is {driver}."
            )
            findings.append(
                Finding(
                    title="Primary Cost Driver",
                    description=f"{driver} represents the largest share of total costs.",
                    evidence=[f"Breakdown: {metrics['cost_share_pct']}"],
                )
            )
            recommendations.append(
                Recommendation(
                    action=f"Negotiate supplier terms or optimize spend on {driver}.",
                    reason="Reducing the largest cost component has the highest impact on net margin.",
                    priority="high",
                )
            )

        elif task_type == "expense_analysis":
            metrics = analytics.expense_analysis(df)
            summary = (
                f"Non-COGS operating expenses totaled {metrics['non_cogs_expenses']:,.2f} EGP "
                f"({metrics['expense_to_revenue_ratio_pct']}% of revenue)."
            )
            findings.append(
                Finding(
                    title="Operating Expense Ratio",
                    description=f"Shipping, marketing, and operational costs consume {metrics['expense_to_revenue_ratio_pct']}% of total revenue.",
                    evidence=[f"Monthly non-COGS expenses: {metrics['monthly_non_cogs_expenses']}"],
                )
            )
            recommendations.append(
                Recommendation(
                    action="Audit marketing and shipping efficiency to keep operating expenses lean.",
                    reason="Controlling non-COGS expenses directly protects net profit.",
                    priority="medium",
                )
            )

        elif task_type == "profit_margin_calculation":
            metrics = analytics.profit_margin_calculation(df)
            summary = (
                f"Net profit is {metrics['net_profit']:,.2f} EGP "
                f"with a net margin of {metrics['net_profit_margin_pct']}% "
                f"(gross margin: {metrics['gross_margin_pct']}%)."
            )
            findings.append(
                Finding(
                    title="Profitability Overview",
                    description=f"Gross profit of {metrics['gross_profit']:,.2f} EGP converts to {metrics['net_profit']:,.2f} EGP net profit.",
                    evidence=[
                        f"Gross margin: {metrics['gross_margin_pct']}%",
                        f"Net margin: {metrics['net_profit_margin_pct']}%",
                    ],
                )
            )
            if metrics["net_profit_margin_pct"] < 15:
                risks.append("Net profit margin is below 15%, leaving limited buffer for cost spikes.")
                recommendations.append(
                    Recommendation(
                        action="Focus sales mix on higher-margin products and curb excessive discounting.",
                        reason="Net margin is currently tight and sensitive to ad or shipping cost increases.",
                        priority="high",
                    )
                )

        elif task_type == "budget_monitoring":
            metrics = analytics.budget_monitoring(df)
            summary = (
                f"Overall budget utilization is {metrics['overall_utilization_pct']}% "
                f"({metrics['total_operating_and_marketing_spend']:,.2f} / {metrics['total_budget']:,.2f} EGP)."
            )
            over_months = [
                m for m, info in metrics["monthly_budget_status"].items()
                if info["status"] == "over_budget"
            ]
            if over_months:
                risks.append(f"Budget exceeded in months: {', '.join(over_months)}.")
                findings.append(
                    Finding(
                        title="Budget Overrun Detected",
                        description=f"Spending exceeded allocated budget in {', '.join(over_months)}.",
                        evidence=[f"Overall utilization: {metrics['overall_utilization_pct']}%"],
                    )
                )
                recommendations.append(
                    Recommendation(
                        action="Enforce stricter monthly spend caps on marketing and operations.",
                        reason="Prevent recurring monthly budget overruns.",
                        priority="high",
                    )
                )
            else:
                findings.append(
                    Finding(
                        title="Budget On Track",
                        description="All analyzed months stayed within allocated budgets.",
                        evidence=[f"Overall utilization: {metrics['overall_utilization_pct']}%"],
                    )
                )

        elif task_type == "product_profitability_analysis":
            metrics = analytics.product_profitability_analysis(df)
            top_p = metrics["most_profitable_product"]
            low_p = metrics["least_profitable_product"]
            summary = (
                f"Most profitable product is {top_p}, while {low_p} generated the lowest net profit."
            )
            findings.append(
                Finding(
                    title="Product Profitability Spread",
                    description=f"{top_p} leads profitability; {low_p} lags behind.",
                    evidence=[f"Analyzed {len(metrics['products'])} products."],
                )
            )
            recommendations.append(
                Recommendation(
                    action=f"Prioritize inventory and ad spend for {top_p}, and review pricing/costs for {low_p}.",
                    reason="Shifting budget toward high-margin SKUs maximizes total profit.",
                    priority="high",
                )
            )

        elif task_type == "financial_performance_comparison":
            metrics = analytics.financial_performance_comparison(df)
            periods = metrics["monthly_comparison"]
            latest = periods[-1]
            summary = (
                f"Compared {len(periods)} months. Latest month ({latest['month']}) recorded "
                f"{latest['net_profit']:,.2f} EGP net profit ({latest['net_margin_pct']}% margin)."
            )
            findings.append(
                Finding(
                    title="Month-over-Month Trend",
                    description=f"Latest month revenue growth: {latest['revenue_mom_growth_pct']}%, profit growth: {latest['profit_mom_growth_pct']}%.",
                    evidence=[f"Latest month: {latest['month']}"],
                )
            )

        elif task_type == "financial_feasibility_assessment":
            metrics = analytics.financial_feasibility_assessment(df, constraints=constraints)
            status_text = "feasible" if metrics["is_feasible"] else "not feasible"
            summary = (
                f"The proposed plan is financially {status_text} "
                f"(remaining monthly budget headroom: {metrics['latest_month_remaining_budget']:,.2f} EGP)."
            )
            findings.append(
                Finding(
                    title="Feasibility Verdict",
                    description=f"Plan assessed as {status_text} under current constraints.",
                    evidence=[
                        f"Requested budget: {metrics['requested_budget']}",
                        f"Budget gap: {metrics['budget_gap']}",
                    ],
                )
            )
            if not metrics["is_feasible"]:
                risks.append("Requested budget exceeds available monthly headroom.")
                recommendations.append(
                    Recommendation(
                        action="Reduce requested spend or phase the rollout across multiple months.",
                        reason="Current budget headroom cannot absorb the full requested amount.",
                        priority="high",
                    )
                )

        return metrics, summary, findings, recommendations, risks

    def _error_output(
        self,
        agent_input: AgentInput,
        code: str,
        message: str,
    ) -> AgentOutput:
        return AgentOutput(
            request_id=agent_input.request_id,
            task_id=agent_input.task_id,
            agent_name=self.name,
            status="failed",
            summary=f"FinanceAgent failed to complete task '{agent_input.task_type}'.",
            errors=[AgentError(code=code, message=message)],
        )