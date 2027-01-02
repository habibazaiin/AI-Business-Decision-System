import json
import re
from typing import Any

from pydantic import BaseModel, Field

from app.contracts.optimization_contracts import OptimizationInput


class ChannelParam(BaseModel):
    """Normalized marketing channel economics for OR-Tools allocation."""

    name: str
    baseline_spend: float = 0.0
    roas: float = 1.0
    min_spend: float = 0.0
    max_spend: float = 0.0
    risk_weight: float = 0.15


class ProductParam(BaseModel):
    """Normalized product unit economics & storage footprint for OR-Tools."""

    product_id: str
    name: str
    unit_price: float
    unit_cost: float
    holding_cost: float = 0.0
    unit_volume_m3: float = 0.02
    baseline_units: float = 1.0
    min_units: float = 0.0
    max_units: float = 100.0


class OptimizationParameters(BaseModel):
    """Centralized numerical inputs extracted from agent outputs & constraints."""

    baseline_revenue: float = 0.0
    baseline_profit: float = 0.0
    baseline_expenses: float = 0.0
    fixed_overhead: float = 0.0

    total_budget_cap: float | None = None
    marketing_budget_cap: float | None = None
    warehouse_capacity_m3: float | None = None
    min_margin_pct: float | None = None
    min_revenue_floor: float | None = None
    allow_unbounded: bool = False

    channels: list[ChannelParam] = Field(default_factory=list)
    products: list[ProductParam] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    sources_used: list[str] = Field(default_factory=list)


_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _parse_number(value: Any) -> float | None:
    """Parse numeric values from ints, floats, or formatted strings (e.g. '100,000 EGP', '20%')."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip().replace("_", "")
        match = _NUM_RE.search(cleaned)
        if not match:
            return None
        try:
            num = float(match.group(0).replace(",", ""))
        except ValueError:
            return None
        lower = cleaned.lower()
        if "million" in lower or re.search(r"\d\s*m\b", lower):
            num *= 1_000_000.0
        elif "thousand" in lower or re.search(r"\d\s*k\b", lower):
            num *= 1_000.0
        return num
    return None


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return False


def _lookup_constraint_num(constraints: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    lower_map = {str(k).strip().lower(): v for k, v in (constraints or {}).items()}
    for key in keys:
        if key in lower_map:
            num = _parse_number(lower_map[key])
            if num is not None:
                return num
    return None


def _normalize_margin_pct(raw: float | None) -> float | None:
    if raw is None:
        return None
    # Treat decimals like 0.25 as 25%
    if 0 < raw < 1.0:
        return raw * 100.0
    return raw


def _safe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return None
    return value


def _iter_agent_entries(agent_results: dict[str, Any], keyword: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for agent_name, items in (agent_results or {}).items():
        if keyword not in str(agent_name).lower():
            continue
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    entries.append(item)
        elif isinstance(items, dict):
            entries.append(items)
    return entries


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_") or "item"


def extract_optimization_parameters(
    opt_input: OptimizationInput,
) -> OptimizationParameters:
    """
    Extract structured numerical economics, capacities, and constraints from
    department AgentOutputs (Finance, Marketing, Inventory, Sales) without
    modifying teammate agent schemas.
    """
    constraints = opt_input.constraints or {}
    agent_results = opt_input.agent_results or {}

    assumptions: list[str] = []
    sources_used: list[str] = []

    baseline_revenue = 0.0
    baseline_profit = 0.0
    baseline_expenses = 0.0
    fixed_overhead = 0.0
    finance_marketing_spend = 0.0
    finance_total_budget = 0.0
    finance_mkt_budget = 0.0

    channels_map: dict[str, ChannelParam] = {}
    products_map: dict[str, ProductParam] = {}
    inventory_available_m3 = 0.0
    has_inventory_capacity = False
    stockout_boost_ids: set[str] = set()
    sales_baseline_revenue = 0.0

    # ----------------------------------
    # 1. Parse FinanceAgent outputs
    # ----------------------------------
    finance_entries = _iter_agent_entries(agent_results, "finance")
    if finance_entries:
        sources_used.append("FinanceAgent")

    for entry in finance_entries:
        metrics = entry.get("metrics") or {}
        data = entry.get("data") or {}

        pnl = metrics.get("pnl") if isinstance(metrics, dict) else None
        if isinstance(pnl, dict):
            rev = _parse_number(pnl.get("total_revenue")) or _parse_number(pnl.get("gross_revenue")) or 0.0
            prof = _parse_number(pnl.get("net_profit")) or 0.0
            exp = _parse_number(pnl.get("total_expenses")) or 0.0
            ops = _parse_number(pnl.get("total_operational_cost")) or 0.0
            ship = _parse_number(pnl.get("total_shipping_cost")) or 0.0
            mkt = _parse_number(pnl.get("total_marketing_cost")) or 0.0
            if rev > baseline_revenue:
                baseline_revenue = rev
                baseline_profit = prof
                baseline_expenses = exp
                fixed_overhead = max(0.0, ops + ship)
                finance_marketing_spend = max(finance_marketing_spend, mkt)

        # Budget variance rows (total allocated & marketing allocated)
        budget_rows = (
            (metrics.get("budget_variance") if isinstance(metrics, dict) else None)
            or (data.get("budget_variance") if isinstance(data, dict) else None)
        )
        if isinstance(budget_rows, list) and budget_rows:
            total_alloc = 0.0
            mkt_alloc = 0.0
            for row in budget_rows:
                if not isinstance(row, dict):
                    continue
                alloc = _parse_number(row.get("allocated_budget") or row.get("budget")) or 0.0
                total_alloc += max(0.0, alloc)
                dept = str(row.get("department") or "").lower()
                if "marketing" in dept:
                    mkt_alloc += max(0.0, alloc)
            finance_total_budget = max(finance_total_budget, total_alloc)
            finance_mkt_budget = max(finance_mkt_budget, mkt_alloc)

        # Product unit economics
        unit_econ = None
        if isinstance(data, dict):
            unit_econ = data.get("product_unit_economics") or data.get("product_profitability")
        if isinstance(unit_econ, dict):
            unit_econ = unit_econ.get("products") or list(unit_econ.values())
        if isinstance(unit_econ, list):
            for row in unit_econ:
                if not isinstance(row, dict):
                    continue
                pid = str(row.get("product_id") or "").strip()
                if not pid or pid == "__UNALLOCATED_OVERHEAD__":
                    continue
                units = _parse_number(row.get("units_sold") or row.get("quantity")) or 0.0
                rev = _parse_number(row.get("revenue") or row.get("net_revenue")) or 0.0
                cost = _parse_number(row.get("product_cost") or row.get("cogs")) or 0.0
                if units <= 0 or rev <= 0:
                    continue
                unit_price = rev / units
                unit_cost = max(0.01, cost / units) if cost > 0 else unit_price * 0.55
                key = _slug(pid)
                products_map[key] = ProductParam(
                    product_id=pid,
                    name=str(row.get("product_name") or pid),
                    unit_price=round(unit_price, 4),
                    unit_cost=round(unit_cost, 4),
                    holding_cost=round(unit_cost * 0.05, 4),
                    unit_volume_m3=0.05,
                    baseline_units=round(units, 2),
                    min_units=0.0,
                    max_units=round(max(units * 1.6, 10.0), 2),
                )

    # ----------------------------------
    # 2. Parse MarketingAgent outputs
    # ----------------------------------
    marketing_entries = _iter_agent_entries(agent_results, "marketing")
    if marketing_entries:
        sources_used.append("MarketingAgent")

    for entry in marketing_entries:
        data = entry.get("data") or {}
        tool_calls = data.get("tool_calls") if isinstance(data, dict) else None
        if not isinstance(tool_calls, list):
            continue
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            parsed = _safe_json(tc.get("result"))
            if not isinstance(parsed, dict):
                continue
            rows = (
                parsed.get("data", {}).get("channels")
                if isinstance(parsed.get("data"), dict)
                else None
            ) or parsed.get("channels")
            if not isinstance(rows, list):
                continue
            for r in rows:
                if not isinstance(r, dict) or not r.get("channel"):
                    continue
                ch_name = str(r["channel"]).strip()
                spend = max(
                    0.0,
                    _parse_number(r.get("ad_spend") or r.get("total_spend") or r.get("spend")) or 0.0,
                )
                roas = _parse_number(r.get("roas") or r.get("ROAS"))
                rev = _parse_number(r.get("attributed_revenue") or r.get("revenue")) or 0.0
                if roas is None:
                    roas = (rev / spend) if spend > 0 else 1.0
                roas = max(0.0, float(roas))
                key = _slug(ch_name)
                if key not in channels_map or spend > channels_map[key].baseline_spend:
                    channels_map[key] = ChannelParam(
                        name=ch_name,
                        baseline_spend=round(spend, 2),
                        roas=round(roas, 4),
                        min_spend=0.0,
                        max_spend=round(max(spend * 2.5, 1000.0), 2),
                        risk_weight=0.25 if roas < 1.0 else (0.12 if roas >= 2.5 else 0.18),
                    )

    # ----------------------------------
    # 3. Parse InventoryAgent outputs
    # ----------------------------------
    inventory_entries = _iter_agent_entries(agent_results, "inventory")
    if inventory_entries:
        sources_used.append("InventoryAgent")

    for entry in inventory_entries:
        data = entry.get("data") or {}
        if not isinstance(data, dict):
            continue
        warehouses = data.get("warehouse_results") or data.get("warehouse_capacity_summary") or []
        if isinstance(warehouses, list) and warehouses:
            total_avail = 0.0
            for wh in warehouses:
                if not isinstance(wh, dict):
                    continue
                avail = _parse_number(wh.get("available_capacity") or wh.get("available_capacity_m3"))
                if avail is None:
                    cap = _parse_number(wh.get("total_capacity_m3") or wh.get("total_capacity"))
                    used = _parse_number(wh.get("used_capacity_m3") or wh.get("used_capacity"))
                    if cap is not None and used is not None:
                        avail = max(0.0, cap - used)
                if avail is not None and avail > 0:
                    total_avail += avail
            if total_avail > 0:
                inventory_available_m3 = max(inventory_available_m3, total_avail)
                has_inventory_capacity = True

        inv_rows = data.get("results") or []
        if isinstance(inv_rows, list):
            for r in inv_rows:
                if not isinstance(r, dict):
                    continue
                status_text = str(r.get("status") or r.get("risk_level") or "").lower()
                pid = str(r.get("product_id") or "").strip()
                if pid and ("stockout" in status_text or "critical" in status_text or "high" in status_text):
                    stockout_boost_ids.add(_slug(pid))

    # ----------------------------------
    # 4. Parse SalesAgent outputs
    # ----------------------------------
    sales_entries = _iter_agent_entries(agent_results, "sales")
    if sales_entries:
        sources_used.append("SalesAgent")

    for entry in sales_entries:
        data = entry.get("data") or {}
        res = data.get("result") if isinstance(data, dict) and isinstance(data.get("result"), dict) else data
        if not isinstance(res, dict):
            continue

        s_rev = _parse_number(res.get("net_revenue") or res.get("gross_revenue")) or 0.0
        if s_rev > sales_baseline_revenue:
            sales_baseline_revenue = s_rev

        if isinstance(res.get("series"), list) and res["series"]:
            series_sum = sum(
                max(0.0, _parse_number(p.get("net_revenue") or p.get("gross_revenue")) or 0.0)
                for p in res["series"]
                if isinstance(p, dict)
            )
            sales_baseline_revenue = max(sales_baseline_revenue, series_sum)

        for list_key in ("highest_revenue", "best_selling_by_quantity"):
            prod_rows = res.get(list_key)
            if not isinstance(prod_rows, list):
                continue
            for p in prod_rows[:8]:
                if not isinstance(p, dict):
                    continue
                pid = str(p.get("product_id") or p.get("product_name") or "").strip()
                if not pid:
                    continue
                key = _slug(pid)
                qty = _parse_number(p.get("total_quantity") or p.get("units_sold") or p.get("quantity")) or 0.0
                rev = _parse_number(p.get("net_revenue") or p.get("revenue")) or 0.0
                if key in products_map:
                    if qty > products_map[key].baseline_units:
                        products_map[key].baseline_units = round(qty, 2)
                        products_map[key].max_units = round(max(qty * 1.6, 10.0), 2)
                elif qty > 0 and rev > 0:
                    unit_price = rev / qty
                    unit_cost = unit_price * 0.55
                    products_map[key] = ProductParam(
                        product_id=pid,
                        name=str(p.get("product_name") or pid),
                        unit_price=round(unit_price, 4),
                        unit_cost=round(unit_cost, 4),
                        holding_cost=round(unit_cost * 0.05, 4),
                        unit_volume_m3=0.05,
                        baseline_units=round(qty, 2),
                        min_units=0.0,
                        max_units=round(max(qty * 1.6, 10.0), 2),
                    )

        # Optional: consume SalesAgent per-product demand forecasts when present
        forecasts = res.get("forecasts")
        if isinstance(forecasts, list) and forecasts:
            valid_forecasts = sorted(
                (f for f in forecasts if isinstance(f, dict)),
                key=lambda f: (_parse_number(f.get("predicted_demand")) or 0.0)
                * max(_parse_number(f.get("expected_selling_price")) or 1.0, 1.0),
                reverse=True,
            )[:8]
            forecast_rev = 0.0
            used_forecast_count = 0
            for f in valid_forecasts:
                pid = str(f.get("product_id") or "").strip()
                pred = _parse_number(f.get("predicted_demand")) or 0.0
                upper = _parse_number(f.get("forecast_upper_bound"))
                price = _parse_number(f.get("expected_selling_price")) or 0.0
                if not pid or (pred <= 0 and (upper or 0.0) <= 0):
                    continue
                key = _slug(pid)
                eff_base = round(max(pred, 0.01), 2)
                eff_max = round(max(upper if upper is not None else 0.0, pred * 1.4, 1.0), 2)
                if key in products_map:
                    products_map[key].baseline_units = eff_base
                    products_map[key].max_units = eff_max
                    unit_price_ref = price if price > 0 else products_map[key].unit_price
                    forecast_rev += pred * unit_price_ref
                    used_forecast_count += 1
                elif price > 0:
                    unit_cost = price * 0.55
                    products_map[key] = ProductParam(
                        product_id=pid,
                        name=str(f.get("product_name") or pid),
                        unit_price=round(price, 4),
                        unit_cost=round(unit_cost, 4),
                        holding_cost=round(unit_cost * 0.05, 4),
                        unit_volume_m3=0.05,
                        baseline_units=eff_base,
                        min_units=0.0,
                        max_units=eff_max,
                    )
                    forecast_rev += pred * price
                    used_forecast_count += 1
            if used_forecast_count > 0:
                sales_baseline_revenue = max(sales_baseline_revenue, forecast_rev)
                assumptions.append(
                    "Used SalesAgent demand forecast (predicted_demand and forecast_upper_bound) as optional SKU demand bounds."
                )

    if baseline_revenue <= 0 and sales_baseline_revenue > 0:
        baseline_revenue = sales_baseline_revenue
        baseline_profit = baseline_revenue * 0.22
        baseline_expenses = baseline_revenue * 0.78
        fixed_overhead = baseline_revenue * 0.12
        assumptions.append(
            "Baseline profit and expenses were estimated from SalesAgent revenue because FinanceAgent PnL was unavailable."
        )

    # Boost upper bound for SKUs flagged with stockout risk by InventoryAgent
    for key in stockout_boost_ids:
        if key in products_map:
            products_map[key].max_units = round(products_map[key].max_units * 1.25, 2)

    # ----------------------------------
    # 5. Parse explicit user constraints
    # ----------------------------------
    total_budget_cap = _lookup_constraint_num(
        constraints, ("budget", "total_budget", "max_budget", "budget_limit", "budget_cap")
    )
    marketing_budget_cap = _lookup_constraint_num(
        constraints, ("marketing_budget", "ad_budget", "max_marketing_spend", "marketing_cap")
    )
    warehouse_capacity_m3 = _lookup_constraint_num(
        constraints, ("warehouse_capacity", "max_capacity", "capacity_limit", "warehouse_capacity_m3")
    )
    min_margin_pct = _normalize_margin_pct(
        _lookup_constraint_num(constraints, ("min_margin_pct", "margin_floor", "min_margin", "target_margin"))
    )
    min_revenue_floor = _lookup_constraint_num(
        constraints, ("min_revenue", "revenue_floor", "target_revenue", "min_revenue_floor")
    )
    allow_unbounded = _parse_bool(constraints.get("allow_unbounded")) or _parse_bool(
        constraints.get("unbounded")
    )

    if warehouse_capacity_m3 is None and has_inventory_capacity:
        warehouse_capacity_m3 = inventory_available_m3

    # ----------------------------------
    # 6. Calibrated defaults when partial
    # ----------------------------------
    if baseline_revenue <= 0:
        if total_budget_cap and total_budget_cap > 0:
            baseline_revenue = total_budget_cap * 1.6
        elif marketing_budget_cap and marketing_budget_cap > 0:
            baseline_revenue = marketing_budget_cap * 3.0
        else:
            baseline_revenue = 500_000.0
        baseline_profit = baseline_revenue * 0.20
        baseline_expenses = baseline_revenue * 0.80
        fixed_overhead = baseline_revenue * 0.10
        assumptions.append(
            "Baseline revenue and margin defaults were used because no FinanceAgent or SalesAgent revenue data was supplied."
        )

    channels = list(channels_map.values())
    if not channels:
        mkt_ref = marketing_budget_cap or finance_mkt_budget or finance_marketing_spend or (baseline_revenue * 0.18)
        channels = [
            ChannelParam(
                name="email",
                baseline_spend=round(mkt_ref * 0.20, 2),
                roas=3.2,
                min_spend=0.0,
                max_spend=round(mkt_ref * 0.45, 2),
                risk_weight=0.10,
            ),
            ChannelParam(
                name="paid_search",
                baseline_spend=round(mkt_ref * 0.30, 2),
                roas=2.6,
                min_spend=0.0,
                max_spend=round(mkt_ref * 0.55, 2),
                risk_weight=0.14,
            ),
            ChannelParam(
                name="social",
                baseline_spend=round(mkt_ref * 0.32, 2),
                roas=1.9,
                min_spend=0.0,
                max_spend=round(mkt_ref * 0.55, 2),
                risk_weight=0.20,
            ),
            ChannelParam(
                name="display",
                baseline_spend=round(mkt_ref * 0.18, 2),
                roas=1.1,
                min_spend=0.0,
                max_spend=round(mkt_ref * 0.35, 2),
                risk_weight=0.26,
            ),
        ]
        assumptions.append(
            "Default calibrated marketing channel ROAS curves were used because MarketingAgent channel outputs were unavailable."
        )

    # Sort products by baseline revenue impact and keep top 6 for crisp LP & UI
    products = sorted(
        products_map.values(),
        key=lambda p: p.unit_price * p.baseline_units,
        reverse=True,
    )[:6]

    if not products:
        prod_rev = max(baseline_revenue * 0.72, 1000.0)
        products = [
            ProductParam(
                product_id="top_margin_skus",
                name="Top-Margin SKUs",
                unit_price=120.0,
                unit_cost=58.0,
                holding_cost=2.9,
                unit_volume_m3=0.04,
                baseline_units=round((prod_rev * 0.38) / 120.0, 2),
                min_units=0.0,
                max_units=round(((prod_rev * 0.38) / 120.0) * 1.6, 2),
            ),
            ProductParam(
                product_id="core_catalog_skus",
                name="Core Catalog SKUs",
                unit_price=90.0,
                unit_cost=52.0,
                holding_cost=2.6,
                unit_volume_m3=0.05,
                baseline_units=round((prod_rev * 0.42) / 90.0, 2),
                min_units=0.0,
                max_units=round(((prod_rev * 0.42) / 90.0) * 1.5, 2),
            ),
            ProductParam(
                product_id="volume_skus",
                name="Volume SKUs",
                unit_price=60.0,
                unit_cost=40.0,
                holding_cost=2.0,
                unit_volume_m3=0.06,
                baseline_units=round((prod_rev * 0.20) / 60.0, 2),
                min_units=0.0,
                max_units=round(((prod_rev * 0.20) / 60.0) * 1.4, 2),
            ),
        ]
        assumptions.append(
            "Default calibrated product-tier unit economics were used because no SKU-level FinanceAgent or SalesAgent outputs were supplied."
        )

    # Ensure sensible marketing & total budget caps (unless allow_unbounded is explicitly True)
    sum_ch_spend = sum(c.baseline_spend for c in channels)
    sum_prod_cost = sum(p.unit_cost * p.baseline_units for p in products)

    if not allow_unbounded:
        if marketing_budget_cap is not None and marketing_budget_cap > 0:
            for c in channels:
                c.max_spend = max(c.max_spend, marketing_budget_cap * 0.45)

        if total_budget_cap is None:
            if finance_total_budget > 0:
                total_budget_cap = round(finance_total_budget, 2)
                assumptions.append(
                    f"Total budget cap derived from FinanceAgent allocated budgets ({total_budget_cap:,.2f})."
                )
            else:
                total_budget_cap = round(max(baseline_expenses * 1.15, (sum_ch_spend + sum_prod_cost) * 1.15, 1000.0), 2)
                assumptions.append(
                    f"Total budget cap was not specified; defaulted to 115% of baseline spend ({total_budget_cap:,.2f})."
                )

        if warehouse_capacity_m3 is None:
            baseline_vol = sum(p.unit_volume_m3 * p.baseline_units for p in products)
            warehouse_capacity_m3 = round(max(baseline_vol * 1.35, 10.0), 2)
            assumptions.append(
                f"Warehouse capacity was not specified; defaulted to 135% of baseline volume ({warehouse_capacity_m3:,.2f} m3)."
            )

    return OptimizationParameters(
        baseline_revenue=round(baseline_revenue, 2),
        baseline_profit=round(baseline_profit, 2),
        baseline_expenses=round(baseline_expenses, 2),
        fixed_overhead=round(fixed_overhead, 2),
        total_budget_cap=total_budget_cap,
        marketing_budget_cap=marketing_budget_cap,
        warehouse_capacity_m3=warehouse_capacity_m3,
        min_margin_pct=min_margin_pct,
        min_revenue_floor=min_revenue_floor,
        allow_unbounded=allow_unbounded,
        channels=channels,
        products=products,
        assumptions=list(dict.fromkeys(assumptions)),
        sources_used=sources_used,
    )
