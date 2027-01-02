import json

from app.contracts.optimization_contracts import OptimizationInput
from app.contracts.supervisor_schemas import BusinessRequest
from app.optimization import run_business_optimization
from app.orchestration.post_execution_processor import process_post_execution
from app.orchestration.response_aggregator import aggregate_final_response


def _full_agent_results() -> dict:
    return {
        "FinanceAgent": [
            {
                "task_id": "F1",
                "status": "completed",
                "metrics": {
                    "pnl": {
                        "total_revenue": 1_200_000.0,
                        "net_profit": 310_000.0,
                        "total_expenses": 890_000.0,
                        "total_operational_cost": 120_000.0,
                        "total_shipping_cost": 45_000.0,
                        "total_marketing_cost": 180_000.0,
                        "net_margin_pct": 25.83,
                    }
                },
                "data": {
                    "product_unit_economics": [
                        {
                            "product_id": "PROD_001",
                            "product_name": "Alpha Widget",
                            "units_sold": 1200,
                            "revenue": 480_000.0,
                            "product_cost": 216_000.0,
                        },
                        {
                            "product_id": "PROD_002",
                            "product_name": "Beta Gadget",
                            "units_sold": 800,
                            "revenue": 320_000.0,
                            "product_cost": 192_000.0,
                        },
                    ]
                },
            }
        ],
        "MarketingAgent": [
            {
                "task_id": "M1",
                "status": "completed",
                "data": {
                    "tool_calls": [
                        {
                            "tool_name": "compare_marketing_channels",
                            "result": json.dumps(
                                {
                                    "data": {
                                        "channels": [
                                            {"channel": "email", "ad_spend": 40_000, "roas": 3.8},
                                            {"channel": "paid_search", "ad_spend": 60_000, "roas": 2.4},
                                            {"channel": "social", "ad_spend": 50_000, "roas": 1.6},
                                            {"channel": "display", "ad_spend": 30_000, "roas": 0.4},
                                        ]
                                    }
                                }
                            ),
                        }
                    ]
                },
            }
        ],
        "InventoryAgent": [
            {
                "task_id": "I1",
                "status": "completed",
                "data": {
                    "warehouse_results": [
                        {"warehouse_id": "WH-1", "available_capacity": 180.0},
                        {"warehouse_id": "WH-2", "available_capacity": 120.0},
                    ],
                    "results": [
                        {"product_id": "PROD_001", "status": "stockout_risk"},
                    ],
                },
            }
        ],
        "SalesAgent": [
            {
                "task_id": "S1",
                "status": "completed",
                "data": {
                    "result": {
                        "net_revenue": 1_200_000.0,
                        "highest_revenue": [
                            {
                                "product_id": "PROD_003",
                                "product_name": "Gamma Pro",
                                "total_quantity": 500,
                                "net_revenue": 250_000.0,
                            }
                        ],
                    }
                },
            }
        ],
    }


def test_or_engine_solves_three_official_scenarios_with_full_agent_data():
    opt_input = OptimizationInput(
        request_id="req-or-full",
        objective="Maximize profit across channels and inventory within budget.",
        constraints={"budget": 800_000, "warehouse_capacity": 250},
        decision_variables=["channel_spend", "order_quantity"],
        agent_results=_full_agent_results(),
    )

    out = run_business_optimization(opt_input)

    assert out.status == "completed"
    assert out.evaluation["solver"] == "Google OR-Tools (GLOP)"
    assert out.evaluation["preview_mode"] is False
    assert set(out.evaluation["data_sources"]) == {
        "FinanceAgent",
        "MarketingAgent",
        "InventoryAgent",
        "SalesAgent",
    }
    assert [s.scenario_id for s in out.scenarios] == [
        "SCN-COST-EFFICIENCY",
        "SCN-BALANCED",
        "SCN-GROWTH",
    ]
    assert out.recommended_scenario_id == "SCN-BALANCED"

    by_id = {s.scenario_id: s for s in out.scenarios}
    for scn in out.scenarios:
        assert scn.feasible is True
        assert scn.solver_status == "optimal"
        assert scn.metrics["budget_used"] <= 800_000 + 1e-2
        assert scn.constraint_results["budget_limit"] is True
        assert scn.constraint_results["warehouse_capacity"] is True

    # Cost Efficiency <= Balanced <= Growth in budget, and strictly increasing revenue
    assert by_id["SCN-COST-EFFICIENCY"].metrics["budget_used"] <= by_id["SCN-BALANCED"].metrics["budget_used"]
    assert by_id["SCN-BALANCED"].metrics["budget_used"] <= by_id["SCN-GROWTH"].metrics["budget_used"]
    assert by_id["SCN-COST-EFFICIENCY"].metrics["projected_revenue"] < by_id["SCN-BALANCED"].metrics["projected_revenue"]
    assert by_id["SCN-BALANCED"].metrics["projected_revenue"] < by_id["SCN-GROWTH"].metrics["projected_revenue"]

    # Negative-ROAS display channel should be zeroed out in Balanced & Cost Efficiency
    assert by_id["SCN-BALANCED"].decisions.get("display_budget_egp", 0.0) == 0.0
    assert by_id["SCN-COST-EFFICIENCY"].decisions.get("display_budget_egp", 0.0) == 0.0


def test_or_engine_differentiates_scenarios_when_all_channels_sub_1_roas():
    agent_results = _full_agent_results()
    agent_results["MarketingAgent"][0]["data"]["tool_calls"][0]["result"] = json.dumps(
        {
            "data": {
                "channels": [
                    {"channel": "organic", "ad_spend": 5_319.52, "roas": 0.18},
                    {"channel": "paid_search", "ad_spend": 433.04, "roas": 0.18},
                    {"channel": "display", "ad_spend": 3_483.24, "roas": 0.16},
                    {"channel": "social", "ad_spend": 4_000.0, "roas": 0.16},
                    {"channel": "affiliate", "ad_spend": 5_136.12, "roas": 0.15},
                ]
            }
        }
    )
    out = run_business_optimization(
        OptimizationInput(
            request_id="req-or-q3-2017",
            objective="Optimize Q3 2017 resource allocation.",
            constraints={},
            agent_results=agent_results,
        )
    )
    by_id = {s.scenario_id: s for s in out.scenarios}
    assert out.status == "completed"
    assert all(s.solver_status == "optimal" for s in out.scenarios)
    assert by_id["SCN-COST-EFFICIENCY"].metrics["budget_used"] <= by_id["SCN-BALANCED"].metrics["budget_used"]
    assert by_id["SCN-BALANCED"].metrics["budget_used"] < by_id["SCN-GROWTH"].metrics["budget_used"]
    assert by_id["SCN-BALANCED"].metrics["projected_revenue"] < by_id["SCN-GROWTH"].metrics["projected_revenue"]
    assert by_id["SCN-BALANCED"].decisions != by_id["SCN-GROWTH"].decisions
    # All sub-1 ROAS channels must be cut to zero in Balanced & Cost Efficiency
    for ch in ("organic", "paid_search", "display", "social", "affiliate"):
        assert by_id["SCN-BALANCED"].decisions.get(f"{ch}_budget_egp", 0.0) == 0.0
        assert by_id["SCN-COST-EFFICIENCY"].decisions.get(f"{ch}_budget_egp", 0.0) == 0.0


def test_or_engine_handles_infeasible_constraints():
    opt_input = OptimizationInput(
        request_id="req-or-infeas",
        objective="Reach huge revenue with tiny budget.",
        constraints={"budget": 500, "min_revenue": 10_000_000},
        agent_results=_full_agent_results(),
    )

    out = run_business_optimization(opt_input)

    assert out.status == "partial"
    assert out.recommended_scenario_id is None
    assert all(s.feasible is False for s in out.scenarios)
    assert all(s.solver_status == "infeasible" for s in out.scenarios)
    assert all(len(s.infeasibility_reasons) >= 1 for s in out.scenarios)
    assert any(
        s.constraint_results.get("budget_limit") is False
        or s.constraint_results.get("revenue_floor") is False
        for s in out.scenarios
    )


def test_or_engine_handles_unbounded_model_and_triggers_escalation():
    opt_input = OptimizationInput(
        request_id="req-or-unb",
        objective="Maximize profit with no bounds.",
        constraints={"allow_unbounded": True},
        agent_results=_full_agent_results(),
    )

    out = run_business_optimization(opt_input)

    assert out.status == "partial"
    assert out.recommended_scenario_id is None
    assert any(s.solver_status == "unbounded" for s in out.scenarios)

    final_resp = aggregate_final_response(
        {
            "request_id": "req-or-unb",
            "agent_results": {
                "F1": {
                    "agent_name": "FinanceAgent",
                    "status": "completed",
                    "summary": "Baseline ready.",
                }
            },
            "optimization_results": out.model_dump(),
            "pending_components": [],
            "errors": [],
        }
    )
    assert final_resp.escalation_required is True
    assert final_resp.escalation_level == "required"
    assert any("unbounded" in r.lower() for r in final_resp.escalation_reasons)


def test_or_engine_handles_partial_and_empty_agent_results():
    empty_out = run_business_optimization(
        OptimizationInput(
            request_id="req-or-empty",
            objective="Optimize default business resources.",
            constraints={},
            agent_results={},
        )
    )
    assert empty_out.status == "completed"
    assert len(empty_out.scenarios) == 3
    assert empty_out.recommended_scenario_id is not None
    assert len(empty_out.assumptions) >= 2

    finance_only = run_business_optimization(
        OptimizationInput(
            request_id="req-or-fin",
            objective="Optimize budget from finance only.",
            constraints={"budget": "500,000 EGP"},
            agent_results={"FinanceAgent": _full_agent_results()["FinanceAgent"]},
        )
    )
    assert finance_only.status == "completed"
    assert finance_only.evaluation["data_sources"] == ["FinanceAgent"]
    assert finance_only.evaluation["budget_cap"] == 500_000.0


def test_or_engine_integrates_with_post_execution_and_aggregator():
    request = BusinessRequest(
        user_query="Optimize Q4 marketing and inventory budget allocation.",
        objective="Maximize net profit within budget and capacity.",
        constraints={"budget": 900_000, "warehouse_capacity": 300},
        departments=["Finance", "Marketing", "Inventory", "Sales"],
        requires_optimization=True,
        decision_variables=["channel_spend", "order_quantity"],
    )
    state = {
        "request_id": "req-or-e2e",
        "agent_results": {
            "F1": {
                "request_id": "req-or-e2e",
                "task_id": "F1",
                "agent_name": "FinanceAgent",
                "status": "completed",
                "summary": "Net profit is 310k EGP.",
                "metrics": _full_agent_results()["FinanceAgent"][0]["metrics"],
                "data": _full_agent_results()["FinanceAgent"][0]["data"],
            }
        },
        "optimization_results": {},
        "scenarios": [],
        "pending_components": [],
        "errors": [],
    }

    process_post_execution(
        state=state,
        request=request,
        optimization_engine=run_business_optimization,
    )
    final_resp = aggregate_final_response(state)

    assert final_resp.workflow_status == "completed"
    assert final_resp.optimization is not None
    assert final_resp.optimization.evaluation["solver"] == "Google OR-Tools (GLOP)"
    assert len(final_resp.optimization.scenarios) == 3
    assert final_resp.optimization.recommended_scenario_id == "SCN-BALANCED"


def test_or_engine_optionally_uses_sales_demand_forecasts():
    from app.optimization import extract_optimization_parameters

    opt_input = OptimizationInput(
        request_id="req-or-forecast",
        objective="Optimize inventory and marketing using optional SalesAgent demand forecasts.",
        constraints={"budget": 500_000, "warehouse_capacity": 200},
        agent_results={
            "SalesAgent": [
                {
                    "task_id": "S1",
                    "status": "completed",
                    "data": {
                        "result": {
                            "capability": "demand_forecasting",
                            "forecast_period": "2017-10",
                            "forecast_granularity": "monthly",
                            "forecasts": [
                                {
                                    "product_id": "SKU_F1",
                                    "product_name": "Forecasted Item A",
                                    "forecast_period": "2017-10",
                                    "forecast_granularity": "monthly",
                                    "predicted_demand": 150.0,
                                    "forecast_lower_bound": 120.0,
                                    "forecast_upper_bound": 220.0,
                                    "forecast_confidence": 0.85,
                                    "expected_selling_price": 400.0,
                                },
                                {
                                    "product_id": "SKU_F2",
                                    "product_name": "Forecasted Item B",
                                    "forecast_period": "2017-10",
                                    "forecast_granularity": "monthly",
                                    "predicted_demand": 90.0,
                                    "forecast_lower_bound": 70.0,
                                    "forecast_upper_bound": 140.0,
                                    "forecast_confidence": 0.80,
                                    "expected_selling_price": 250.0,
                                },
                            ],
                        }
                    },
                }
            ]
        },
    )

    params = extract_optimization_parameters(opt_input)
    by_pid = {p.product_id: p for p in params.products}
    assert by_pid["SKU_F1"].baseline_units == 150.0
    assert by_pid["SKU_F1"].max_units >= 220.0
    assert by_pid["SKU_F2"].baseline_units == 90.0
    assert by_pid["SKU_F2"].max_units >= 140.0

    out = run_business_optimization(opt_input)
    assert out.status == "completed"
    assert all(s.solver_status == "optimal" for s in out.scenarios)
    by_id = {s.scenario_id: s for s in out.scenarios}
    assert by_id["SCN-BALANCED"].decisions != by_id["SCN-GROWTH"].decisions
    assert by_id["SCN-GROWTH"].decisions.get("sku_f1_units", 0.0) <= 220.0 + 1e-2
    assert any("demand forecast" in a.lower() for a in out.assumptions)
