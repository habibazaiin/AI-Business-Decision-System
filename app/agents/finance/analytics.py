from typing import Any, Literal, Optional
import pandas as pd

UNALLOCATED_OVERHEAD_PRODUCT_ID = "__UNALLOCATED_OVERHEAD__"

DEFAULT_DATA_START = "2025-01-01"
DEFAULT_DATA_END = "2026-12-13"
DEFAULT_Q4_START = "2026-10-01"
DEFAULT_YEAR_START = "2026-01-01"

_ANNUAL_SCOPE_KEYWORDS = (
    "full year",
    "annual",
    "yearly",
    "ytd",
    "year to date",
    "2026",
    "سنوي",
    "السنة",
    "العام",
)

_BASE_NUMERIC_COLS = (
    "discounts",
    "refunds",
    "tax_amount",
    "revenue",
    "product_cost",
    "shipping_cost",
    "packaging_cost",
    "operational_cost",
    "other_operating_cost",
    "unclassified_expense_cost",
    "marketing_cost",
    "units_sold",
    "order_count",
)

_FLOAT_TS_COLS = (
    "gross_revenue",
    "discounts",
    "refunds",
    "revenue",
    "cogs",
    "fulfillment_cost",
    "overhead_cost",
    "marketing_cost",
    "total_expenses",
    "net_profit",
)


def resolve_date_range(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    *,
    user_request: Optional[str] = None,
    task_description: Optional[str] = None,
    default_start: Optional[str] = None,
    default_end: Optional[str] = None,
) -> tuple[str, str, Optional[str]]:
    """
    Unified default date resolver shared across LLM mode, tools, and deterministic fallback.
    Returns (resolved_start, resolved_end, assumption_note_or_None).
    """
    if start_date and end_date:
        return start_date, end_date, None

    if default_start and default_end:
        resolved_start = start_date or default_start
        resolved_end = end_date or default_end
        note = None
        if not start_date or not end_date:
            note = (
                f"Applied default reporting period ({resolved_start} to {resolved_end}) "
                f"where dates were omitted."
            )
        return resolved_start, resolved_end, note

    combined_text = f"{user_request or ''} {task_description or ''}".lower()
    use_full_year = any(kw in combined_text for kw in _ANNUAL_SCOPE_KEYWORDS)

    fallback_start = DEFAULT_YEAR_START if use_full_year else DEFAULT_Q4_START
    fallback_end = DEFAULT_DATA_END

    resolved_start = start_date or fallback_start
    resolved_end = end_date or fallback_end

    scope_label = "full year 2026" if use_full_year else "Q4 2026"
    assumption = (
        f"Dates were omitted; defaulted to {scope_label} ({resolved_start} to {resolved_end})."
    )
    return resolved_start, resolved_end, assumption


def _col_sum(df: pd.DataFrame, col: str) -> float:
    return float(df[col].sum()) if col in df.columns else 0.0


def _safe_pct_series(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Compute (numerator / denominator) * 100 safely, returning 0.0 when denominator <= 0."""
    valid_denom = denominator.where(denominator > 0)
    return (numerator.div(valid_denom) * 100.0).fillna(0.0).round(2)


def _prepare_finance_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """
    Return a normalized copy of the finance DataFrame with consistent accounting identities:
      Net Revenue = max(Gross Revenue - Discounts - Refunds, 0)
    Tax (`tax_amount`) is tracked separately and NEVER counted as revenue.
    """
    has_units_sold = "units_sold" in df.columns
    work = df.copy()
    work.attrs = dict(df.attrs)
    work["date"] = pd.to_datetime(work["date"])

    raw_units = (
        pd.to_numeric(work["units_sold"], errors="coerce").fillna(0.0)
        if "units_sold" in work.columns
        else pd.Series(0.0, index=work.index)
    )
    raw_gross = (
        pd.to_numeric(work["gross_revenue"], errors="coerce").fillna(0.0)
        if "gross_revenue" in work.columns
        else pd.to_numeric(work["revenue"], errors="coerce").fillna(0.0)
        if "revenue" in work.columns
        else pd.Series(0.0, index=work.index)
    )
    is_overhead_row = (
        work["product_id"].astype(str) == UNALLOCATED_OVERHEAD_PRODUCT_ID
        if "product_id" in work.columns
        else pd.Series(False, index=work.index)
    )
    has_sales_activity = (~is_overhead_row) & ((raw_units > 0) | (raw_gross > 0))

    if "has_missing_cost" in work.columns:
        missing_cost_mask = (~is_overhead_row) & work["has_missing_cost"].fillna(False).astype(bool)
    elif "missing_cost_units" in work.columns:
        missing_cost_mask = (~is_overhead_row) & (
            pd.to_numeric(work["missing_cost_units"], errors="coerce").fillna(0.0) > 0
        )
    elif "product_cost" not in work.columns:
        missing_cost_mask = has_sales_activity
    else:
        raw_cost = pd.to_numeric(work["product_cost"], errors="coerce")
        missing_cost_mask = has_sales_activity & (raw_cost.isna() | (raw_cost <= 0))

    work["_is_overhead_row"] = is_overhead_row
    work["_missing_cost_row"] = missing_cost_mask
    if "missing_cost_units" in work.columns:
        work["_missing_cost_units"] = (
            pd.to_numeric(work["missing_cost_units"], errors="coerce").fillna(0.0)
        )
    else:
        work["_missing_cost_units"] = raw_units.where(missing_cost_mask, 0.0)

    if "has_unknown_product" in work.columns:
        work["_unknown_product_row"] = (~is_overhead_row) & (
            work["has_unknown_product"].fillna(False).astype(bool)
        )
    elif "product_name" in work.columns:
        work["_unknown_product_row"] = (~is_overhead_row) & (
            work["product_name"].isna() | (work["product_name"].astype(str) == "UNKNOWN_PRODUCT")
        )
    else:
        work["_unknown_product_row"] = pd.Series(False, index=work.index)

    has_explicit_gross = "gross_revenue" in work.columns
    has_explicit_revenue = "revenue" in work.columns

    for col in _BASE_NUMERIC_COLS:
        if col not in work.columns:
            work[col] = 0.0
        else:
            work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0)

    # Enforce Net Revenue = max(Gross Revenue - Discounts - Refunds, 0) without double deduction
    if has_explicit_gross:
        work["gross_revenue"] = pd.to_numeric(work["gross_revenue"], errors="coerce").fillna(
            work["revenue"] + work["discounts"] + work["refunds"]
        )
        work["revenue"] = (
            work["gross_revenue"] - work["discounts"] - work["refunds"]
        )
    elif has_explicit_revenue:
        # Caller passed only `revenue` (plus optional discounts/refunds):
        # treat `revenue` as already net of discounts ONLY if refunds==0, else reconstruct cleanly
        # Standard rule: when gross_revenue is absent, `revenue` is gross if net_revenue was not deducted,
        # or already net of discounts when passed from legacy DataFrames.
        work["gross_revenue"] = work["revenue"] + work["discounts"] + work["refunds"]
        work["revenue"] = (
            work["gross_revenue"] - work["discounts"] - work["refunds"]
        ).clip(lower=0.0)
    else:
        work["gross_revenue"] = 0.0
        work["revenue"] = 0.0

    work["fulfillment_cost"] = work["shipping_cost"] + work["packaging_cost"]
    work["overhead_cost"] = work["operational_cost"] + work["other_operating_cost"]
    work["total_expenses"] = (
        work["product_cost"]
        + work["fulfillment_cost"]
        + work["overhead_cost"]
        + work["marketing_cost"]
    )
    work["net_profit"] = work["revenue"] - work["total_expenses"]
    work["day"] = work["date"].dt.strftime("%Y-%m-%d")
    work["month"] = work["date"].dt.to_period("M").astype(str)

    return work, has_units_sold


def _compute_cost_coverage(work: pd.DataFrame) -> dict[str, Any]:
    """Measure COGS data completeness so missing unit costs never silently inflate profit."""
    prod_work = work[~work["_is_overhead_row"]]
    total_units = int(prod_work["units_sold"].sum())
    missing_mask = prod_work["_missing_cost_row"].astype(bool)
    missing_units = int(prod_work["_missing_cost_units"].sum())
    missing_rows = int(missing_mask.sum())
    missing_rev = round(float(prod_work.loc[missing_mask, "revenue"].sum()), 2)
    total_rev = float(prod_work["revenue"].sum())

    missing_products = (
        sorted(prod_work.loc[missing_mask, "product_id"].dropna().astype(str).unique().tolist())
        if "product_id" in prod_work.columns
        else []
    )

    if total_units > 0:
        coverage_pct = round(((total_units - missing_units) / total_units) * 100.0, 2)
    elif total_rev > 0:
        coverage_pct = round(((total_rev - missing_rev) / total_rev) * 100.0, 2)
    else:
        coverage_pct = 100.0

    coverage_pct = max(0.0, min(100.0, coverage_pct))
    verified = missing_rows == 0 and missing_units == 0

    return {
        "total_units": total_units,
        "missing_cost_units": missing_units,
        "missing_cost_rows": missing_rows,
        "missing_cost_products": missing_products,
        "missing_cost_revenue": missing_rev,
        "coverage_pct": coverage_pct,
        "profitability_verified": verified,
    }


def _compute_data_quality(work: pd.DataFrame) -> dict[str, Any]:
    """Detect unknown product IDs and unclassified expense types."""
    unknown_mask = work["_unknown_product_row"].astype(bool)
    unknown_ids = (
        sorted(work.loc[unknown_mask, "product_id"].dropna().astype(str).unique().tolist())
        if "product_id" in work.columns
        else []
    )
    unclassified_total = round(_col_sum(work, "unclassified_expense_cost"), 2)
    return {
        "unknown_product_ids": unknown_ids,
        "unknown_product_rows": int(unknown_mask.sum()),
        "unclassified_expense_egp": unclassified_total,
    }


def _compute_data_coverage(
    work: pd.DataFrame,
    *,
    query_start_date: Optional[str] = None,
    query_end_date: Optional[str] = None,
    table_coverage: Optional[dict[str, dict[str, Optional[str]]]] = None,
) -> dict[str, Any]:
    """
    Compare requested reporting window against actual dates returned AND independent
    per-table date coverage (sales, expenses, marketing, budgets, purchase_orders).
    """
    actual_start = work["date"].min()
    actual_end = work["date"].max()
    req_start = pd.to_datetime(query_start_date) if query_start_date else actual_start
    req_end = pd.to_datetime(query_end_date) if query_end_date else actual_end

    missing_leading_days = max(int((actual_start - req_start).days), 0)
    missing_trailing_days = max(int((req_end - actual_end).days), 0)

    source_gaps: list[str] = []
    by_source: dict[str, Any] = {}
    if table_coverage:
        for src, bounds in table_coverage.items():
            src_min = bounds.get("min_date")
            src_max = bounds.get("max_date")
            covers_start = pd.to_datetime(src_min) <= req_start if src_min else False
            covers_end = pd.to_datetime(src_max) >= req_end if src_max else False
            by_source[src] = {
                "min_date": src_min,
                "max_date": src_max,
                "covers_requested_window": bool(covers_start and covers_end),
            }
            if not (covers_start and covers_end):
                source_gaps.append(
                    f"Source '{src}' covers {src_min} to {src_max}, which does not fully cover "
                    f"{req_start.strftime('%Y-%m-%d')} to {req_end.strftime('%Y-%m-%d')}."
                )
        is_complete_window = len(source_gaps) == 0
    else:
        beyond_known_end = req_end > pd.to_datetime(DEFAULT_DATA_END)
        is_complete_window = (
            missing_leading_days == 0 and missing_trailing_days == 0 and not beyond_known_end
        )

    return {
        "requested_start_date": req_start.strftime("%Y-%m-%d"),
        "requested_end_date": req_end.strftime("%Y-%m-%d"),
        "actual_start_date": actual_start.strftime("%Y-%m-%d"),
        "actual_end_date": actual_end.strftime("%Y-%m-%d"),
        "missing_leading_days": missing_leading_days,
        "missing_trailing_days": missing_trailing_days,
        "is_complete_window": is_complete_window,
        "by_source": by_source,
        "source_gaps": source_gaps,
        "zero_sales_expense_days": int(work["_is_overhead_row"].sum()),
    }


def _resolve_procurement_spend(
    work: pd.DataFrame,
    po_df: Optional[pd.DataFrame],
    procurement_spend_basis: Literal["received", "ordered"] = "received",
) -> tuple[float, str]:
    """
    Use actual supplier Purchase Order spend when `po_df` is supplied;
    only fall back to COGS proxy when PO data is unavailable.
    """
    if po_df is not None:
        col = (
            "po_received_cost_egp"
            if procurement_spend_basis == "received"
            else "po_ordered_cost_egp"
        )
        if not po_df.empty and col in po_df.columns:
            actual = round(float(pd.to_numeric(po_df[col], errors="coerce").fillna(0.0).sum()), 2)
        else:
            actual = 0.0
        return actual, f"purchase_orders_{procurement_spend_basis}"

    return round(_col_sum(work, "product_cost"), 2), "cogs_proxy"


def _detect_overlapping_budget_periods(b_work: pd.DataFrame) -> list[str]:
    """Detect departments with overlapping budget period_start/period_end intervals."""
    overlaps: list[str] = []
    if "period_start" not in b_work.columns or "period_end" not in b_work.columns:
        return overlaps

    temp = b_work.copy()
    temp["_dept_key"] = temp["department"].astype(str).str.strip().str.lower()
    temp["_p_start"] = pd.to_datetime(temp["period_start"], errors="coerce")
    temp["_p_end"] = pd.to_datetime(temp["period_end"], errors="coerce")

    for _, grp in temp.groupby("_dept_key"):
        valid = grp.dropna(subset=["_p_start", "_p_end"]).sort_values(["_p_start", "_p_end"])
        if len(valid) < 2:
            continue
        prev_end = None
        dept_label = str(valid["department"].iloc[0])
        for _, row in valid.iterrows():
            if prev_end is not None and row["_p_start"] <= prev_end:
                if dept_label not in overlaps:
                    overlaps.append(dept_label)
                break
            prev_end = max(prev_end, row["_p_end"]) if prev_end is not None else row["_p_end"]

    return overlaps


def _infer_budget_period_label(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> str:
    """Classify a budget interval into monthly, quarterly, annual, or custom."""
    if pd.isna(start_ts) or pd.isna(end_ts) or end_ts < start_ts:
        return "custom"
    days = (end_ts - start_ts).days + 1
    if 27 <= days <= 32:
        return "monthly"
    if 88 <= days <= 95:
        return "quarterly"
    if 360 <= days <= 370:
        return "annual"
    return "custom"


def _extract_supplier_purchase_costs(
    po_df: Optional[pd.DataFrame],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """
    Build per-product weighted-average unit_purchase_cost and per-(product, supplier)
    breakdown from inventory.purchase_order_items (PostgreSQL).
    """
    if po_df is None or po_df.empty or "product_id" not in po_df.columns or "unit_cost" not in po_df.columns:
        return {}, []

    work = po_df.copy()
    work["unit_cost"] = pd.to_numeric(work["unit_cost"], errors="coerce").fillna(0.0)
    work["ordered_quantity"] = (
        pd.to_numeric(work["ordered_quantity"], errors="coerce").fillna(0.0)
        if "ordered_quantity" in work.columns
        else 0.0
    )
    work["received_quantity"] = (
        pd.to_numeric(work["received_quantity"], errors="coerce").fillna(0.0)
        if "received_quantity" in work.columns
        else 0.0
    )
    work["_qty"] = work["received_quantity"].where(work["received_quantity"] > 0, work["ordered_quantity"])
    work["_cost_total"] = work["unit_cost"] * work["_qty"]

    by_product: dict[str, float] = {}
    for pid, grp in work.groupby("product_id"):
        qty_sum = float(grp["_qty"].sum())
        if qty_sum > 0:
            by_product[str(pid)] = round(float(grp["_cost_total"].sum()) / qty_sum, 2)
        else:
            by_product[str(pid)] = round(float(grp["unit_cost"].mean()), 2)

    supplier_rows: list[dict[str, Any]] = []
    group_cols = ["product_id", "supplier_id"] if "supplier_id" in work.columns else ["product_id"]
    for keys, grp in work.groupby(group_cols):
        qty_sum = float(grp["_qty"].sum())
        unit_pc = (
            round(float(grp["_cost_total"].sum()) / qty_sum, 2)
            if qty_sum > 0
            else round(float(grp["unit_cost"].mean()), 2)
        )
        item: dict[str, Any] = {
            "product_id": str(keys[0]) if isinstance(keys, tuple) else str(keys),
            "supplier_id": str(keys[1]) if isinstance(keys, tuple) and len(keys) > 1 else None,
            "unit_purchase_cost": unit_pc,
            "ordered_quantity": int(grp["ordered_quantity"].sum()),
            "received_quantity": int(grp["received_quantity"].sum()),
        }
        supplier_rows.append(item)

    return by_product, supplier_rows


def _aggregate_budgets(
    work: pd.DataFrame,
    budgets_df: Optional[pd.DataFrame],
    *,
    po_df: Optional[pd.DataFrame] = None,
    procurement_spend_basis: Literal["received", "ordered"] = "received",
    department_filter: Optional[str] = None,
    query_start_date: Optional[str] = None,
    query_end_date: Optional[str] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Compute `department_budgets` and `budget_analysis` with:
    - Temporal proration using `period_start`/`period_end`.
    - Strict handling of overlapping budget periods (`status = "overlap_unverified"`).
    - Strict handling of unmapped departments (`actual = None`, `status = "unavailable"`,
      excluded from tracked variance rather than treated as 0 spend).
    - Full CSV `budget` + optional `department` column support.
    """
    department_budgets: list[dict[str, Any]] = []
    budget_analysis: dict[str, Any] = {}

    if budgets_df is not None and not budgets_df.empty:
        q_start = pd.to_datetime(query_start_date) if query_start_date else work["date"].min()
        q_end = pd.to_datetime(query_end_date) if query_end_date else work["date"].max()

        b_work = budgets_df.copy()
        if department_filter:
            b_work = b_work[
                b_work["department"].astype(str).str.strip().str.lower()
                == department_filter.strip().lower()
            ]
        if b_work.empty:
            return [], {}

        b_work["allocated_amount"] = pd.to_numeric(
            b_work["allocated_amount"], errors="coerce"
        ).fillna(0.0)

        has_period_bounds = (
            "period_start" in b_work.columns
            and "period_end" in b_work.columns
            and pd.notna(q_start)
            and pd.notna(q_end)
            and q_end >= q_start
        )

        overlapping_depts = _detect_overlapping_budget_periods(b_work) if has_period_bounds else []
        overlapping_keys = {d.strip().lower() for d in overlapping_depts}
        proration_applied = False

        if has_period_bounds:
            p_starts = pd.to_datetime(b_work["period_start"], errors="coerce")
            p_ends = pd.to_datetime(b_work["period_end"], errors="coerce")
            prorated_values: list[float] = []

            for alloc, p_start, p_end in zip(b_work["allocated_amount"], p_starts, p_ends):
                if pd.notna(p_start) and pd.notna(p_end) and p_end >= p_start:
                    total_days = (p_end - p_start).days + 1
                    overlap_start = max(p_start, q_start)
                    overlap_end = min(p_end, q_end)
                    overlap_days = max((overlap_end - overlap_start).days + 1, 0)
                    ratio = overlap_days / total_days
                    if ratio < 1.0:
                        proration_applied = True
                    prorated_values.append(float(alloc) * ratio)
                else:
                    prorated_values.append(float(alloc))

            b_work["_effective_allocated"] = prorated_values
        else:
            b_work["_effective_allocated"] = b_work["allocated_amount"]

        procurement_actual, procurement_basis = _resolve_procurement_spend(
            work, po_df=po_df, procurement_spend_basis=procurement_spend_basis
        )

        dept_allocated = b_work.groupby("department")["_effective_allocated"].sum().to_dict()
        dept_actual_by_key = {
            "marketing": round(_col_sum(work, "marketing_cost"), 2),
            "logistics": round(_col_sum(work, "fulfillment_cost"), 2),
            "operations": round(_col_sum(work, "overhead_cost"), 2),
            "procurement": procurement_actual,
        }

        departments_breakdown: dict[str, Any] = {}
        unmapped_departments: list[str] = []
        total_allocated_all = 0.0
        total_allocated_tracked = 0.0
        total_tracked_spend = 0.0

        budget_period = {
            "start_date": q_start.strftime("%Y-%m-%d") if pd.notna(q_start) else None,
            "end_date": q_end.strftime("%Y-%m-%d") if pd.notna(q_end) else None,
            "label": _infer_budget_period_label(q_start, q_end),
        }
        budget_allocation_limits = {
            str(dept): round(float(allocated), 2)
            for dept, allocated in dept_allocated.items()
        }

        for dept, allocated in dept_allocated.items():
            dept_str = str(dept)
            dept_key = dept_str.strip().lower()
            alloc_val = round(float(allocated), 2)
            total_allocated_all += alloc_val
            has_overlap = dept_key in overlapping_keys

            if dept_key not in dept_actual_by_key:
                unmapped_departments.append(dept_str)
                department_budgets.append(
                    {
                        "department": dept_str,
                        "allocated_budget": alloc_val,
                        "actual_spend": None,
                        "remaining_budget": None,
                        "available_budget": None,
                        "budget_period": budget_period,
                        "utilization_pct": None,
                        "is_over_budget": None,
                        "status": "unavailable",
                    }
                )
                departments_breakdown[dept_str] = {
                    "allocated": alloc_val,
                    "actual": None,
                    "variance": None,
                    "available_budget": None,
                    "budget_period": budget_period,
                    "utilization_pct": None,
                    "status": "unavailable",
                }
                continue

            act_val = round(float(dept_actual_by_key[dept_key]), 2)
            if has_overlap:
                # Do NOT certify variance or "within_budget" on double-counted overlapping budgets
                department_budgets.append(
                    {
                        "department": dept_str,
                        "allocated_budget": alloc_val,
                        "actual_spend": act_val,
                        "remaining_budget": None,
                        "available_budget": None,
                        "budget_period": budget_period,
                        "utilization_pct": None,
                        "is_over_budget": None,
                        "status": "overlap_unverified",
                    }
                )
                departments_breakdown[dept_str] = {
                    "allocated": alloc_val,
                    "actual": act_val,
                    "variance": None,
                    "available_budget": None,
                    "budget_period": budget_period,
                    "utilization_pct": None,
                    "status": "overlap_unverified",
                }
                continue

            variance = round(alloc_val - act_val, 2)
            util_pct = round((act_val / alloc_val) * 100, 2) if alloc_val > 0 else 0.0
            total_allocated_tracked += alloc_val
            total_tracked_spend += act_val

            department_budgets.append(
                {
                    "department": dept_str,
                    "allocated_budget": alloc_val,
                    "actual_spend": act_val,
                    "remaining_budget": variance,
                    "available_budget": variance,
                    "budget_period": budget_period,
                    "utilization_pct": util_pct,
                    "is_over_budget": variance < 0,
                    "status": "over_budget" if variance < 0 else "within_budget",
                }
            )
            departments_breakdown[dept_str] = {
                "allocated": alloc_val,
                "actual": act_val,
                "variance": variance,
                "available_budget": variance,
                "budget_period": budget_period,
                "utilization_pct": util_pct,
                "status": "over_budget" if variance < 0 else "within_budget",
            }

        budget_verified = len(overlapping_depts) == 0 and len(unmapped_departments) == 0
        total_variance_val = (
            round(total_allocated_tracked - total_tracked_spend, 2)
            if not overlapping_depts
            else None
        )
        budget_analysis = {
            "source": "database_budgets",
            "budget_period": budget_period,
            "total_allocated": round(total_allocated_tracked, 2),
            "total_allocated_including_unverified": round(total_allocated_all, 2),
            "total_actual_spend": round(total_tracked_spend, 2),
            "total_variance": total_variance_val,
            "available_budget": total_variance_val,
            "budget_allocation_limits": budget_allocation_limits,
            "overall_utilization_pct": round(
                (total_tracked_spend / total_allocated_tracked) * 100, 2
            )
            if (total_allocated_tracked > 0 and not overlapping_depts)
            else None,
            "budget_verified": budget_verified,
            "proration_applied": proration_applied,
            "period_bounds_verified": has_period_bounds,
            "overlapping_budget_periods": overlapping_depts,
            "unmapped_departments": unmapped_departments,
            "procurement_spend_basis": procurement_basis,
            "by_department": departments_breakdown,
        }
    elif "budget" in work.columns:
        csv_work = work
        if department_filter and "department" in work.columns and work["department"].notna().any():
            csv_work = work[
                work["department"].astype(str).str.strip().str.lower()
                == department_filter.strip().lower()
            ]
            if csv_work.empty:
                return [], {"error": f"No CSV budget records found for department '{department_filter}'."}

        total_budget = round(_col_sum(csv_work, "budget"), 2)
        total_expenses = round(_col_sum(csv_work, "total_expenses"), 2)
        variance = round(total_budget - total_expenses, 2)
        util_pct = round((total_expenses / total_budget) * 100, 2) if total_budget > 0 else 0.0

        by_dept: dict[str, Any] = {}
        if "department" in csv_work.columns and csv_work["department"].notna().any():
            for dept, grp in csv_work.groupby(csv_work["department"].fillna("Unassigned")):
                alloc_val = round(_col_sum(grp, "budget"), 2)
                act_val = round(_col_sum(grp, "total_expenses"), 2)
                d_var = round(alloc_val - act_val, 2)
                d_util = round((act_val / alloc_val) * 100, 2) if alloc_val > 0 else 0.0
                status = "over_budget" if d_var < 0 else "within_budget"
                department_budgets.append(
                    {
                        "department": str(dept),
                        "allocated_budget": alloc_val,
                        "actual_spend": act_val,
                        "remaining_budget": d_var,
                        "utilization_pct": d_util,
                        "is_over_budget": d_var < 0,
                        "status": status,
                    }
                )
                by_dept[str(dept)] = {
                    "allocated": alloc_val,
                    "actual": act_val,
                    "variance": d_var,
                    "utilization_pct": d_util,
                    "status": status,
                }
        else:
            status = "over_budget" if variance < 0 else "within_budget"
            department_budgets.append(
                {
                    "department": "Total (CSV)",
                    "allocated_budget": total_budget,
                    "actual_spend": total_expenses,
                    "remaining_budget": variance,
                    "utilization_pct": util_pct,
                    "is_over_budget": variance < 0,
                    "status": status,
                }
            )

        budget_analysis = {
            "source": "csv_budget_column",
            "total_allocated": total_budget,
            "total_allocated_including_unverified": total_budget,
            "total_actual_spend": total_expenses,
            "total_variance": variance,
            "overall_utilization_pct": util_pct,
            "budget_verified": True,
            "proration_applied": False,
            "period_bounds_verified": False,
            "overlapping_budget_periods": [],
            "unmapped_departments": [],
            "procurement_spend_basis": "csv_total_expenses",
            "by_department": by_dept,
        }

    return department_budgets, budget_analysis


def _aggregate_time_series(
    work: pd.DataFrame, group_col: str, output_col: str
) -> list[dict[str, Any]]:
    agg = (
        work.groupby(group_col, as_index=False)
        .agg(
            orders=("order_count", "sum"),
            units_sold=("units_sold", "sum"),
            gross_revenue=("gross_revenue", "sum"),
            discounts=("discounts", "sum"),
            refunds=("refunds", "sum"),
            revenue=("revenue", "sum"),
            cogs=("product_cost", "sum"),
            shipping_cost=("shipping_cost", "sum"),
            fulfillment_cost=("fulfillment_cost", "sum"),
            overhead_cost=("overhead_cost", "sum"),
            marketing_cost=("marketing_cost", "sum"),
            total_expenses=("total_expenses", "sum"),
            net_profit=("net_profit", "sum"),
        )
        .rename(columns={group_col: output_col})
        .sort_values(output_col)
    )
    agg["net_margin_pct"] = _safe_pct_series(agg["net_profit"], agg["revenue"])
    for col in _FLOAT_TS_COLS:
        agg[col] = agg[col].round(2)
    agg["orders"] = agg["orders"].astype(int)
    agg["units_sold"] = agg["units_sold"].astype(int)
    return agg.to_dict(orient="records")


def _compute_expense_trends_and_projection(
    monthly_records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Compute MoM expense trend analysis (including spike detection) and a transparent
    trailing run-rate projection with historical window, confidence level, and disclaimer.
    """
    if not monthly_records:
        return {}, {}

    mom_changes: list[dict[str, Any]] = []
    spikes: list[str] = []

    for idx, row in enumerate(monthly_records):
        rev = float(row["revenue"])
        exp = float(row["total_expenses"])
        exp_ratio = round((exp / rev) * 100.0, 2) if rev > 0 else 0.0
        entry: dict[str, Any] = {
            "month": row["month"],
            "total_expenses": exp,
            "expense_to_revenue_pct": exp_ratio,
            "mom_expense_change_pct": None,
        }
        if idx > 0:
            prev_exp = float(monthly_records[idx - 1]["total_expenses"])
            if prev_exp > 0:
                mom_pct = round(((exp - prev_exp) / prev_exp) * 100.0, 2)
                entry["mom_expense_change_pct"] = mom_pct
                if mom_pct > 20.0:
                    spikes.append(
                        f"Expense spike in {row['month']}: +{mom_pct}% MoM ({exp:,.2f} EGP)."
                    )
        mom_changes.append(entry)

    avg_mom = [
        m["mom_expense_change_pct"] for m in mom_changes if m["mom_expense_change_pct"] is not None
    ]
    direction = "stable"
    if avg_mom:
        mean_change = round(sum(avg_mom) / len(avg_mom), 2)
        if mean_change > 5.0:
            direction = "increasing"
        elif mean_change < -5.0:
            direction = "decreasing"
    else:
        mean_change = 0.0

    expense_trends = {
        "trend_direction": direction,
        "avg_mom_expense_change_pct": mean_change,
        "monthly_expense_ratios": mom_changes,
        "expense_spikes": spikes,
    }

    trailing = monthly_records[-3:]
    n = len(trailing)
    total_months = len(monthly_records)
    proj_rev = round(sum(float(r["revenue"]) for r in trailing) / n, 2)
    proj_exp = round(sum(float(r["total_expenses"]) for r in trailing) / n, 2)
    proj_profit = round(proj_rev - proj_exp, 2)
    proj_margin = round((proj_profit / proj_rev) * 100.0, 2) if proj_rev > 0 else 0.0

    if total_months < 3:
        confidence = "low"
        confidence_note = (
            f"Only {total_months} historical month(s) available; projection reliability is low."
        )
    elif total_months < 6:
        confidence = "medium"
        confidence_note = (
            f"Based on {n} trailing month(s) out of {total_months} observed; does not capture full-year seasonality."
        )
    else:
        confidence = "high"
        confidence_note = (
            f"Based on trailing {n}-month average across {total_months} observed months."
        )

    next_month_projection = {
        "method": f"trailing_{n}_month_average",
        "historical_period_used": {
            "start_month": trailing[0]["month"],
            "end_month": trailing[-1]["month"],
            "months_used": n,
        },
        "confidence_level": confidence,
        "confidence_note": confidence_note,
        "disclaimer": (
            "Historical run-rate projection only — not a guaranteed forecast and does not model "
            "future seasonality, planned marketing campaigns, or supplier price changes."
        ),
        "projected_revenue_egp": proj_rev,
        "projected_expenses_egp": proj_exp,
        "projected_net_profit_egp": proj_profit,
        "projected_net_margin_pct": proj_margin,
        "projected_department_spend_egp": {
            "Procurement_COGS_Estimate": round(sum(float(r["cogs"]) for r in trailing) / n, 2),
            "Logistics": round(sum(float(r["fulfillment_cost"]) for r in trailing) / n, 2),
            "Operations": round(sum(float(r["overhead_cost"]) for r in trailing) / n, 2),
            "Marketing": round(sum(float(r["marketing_cost"]) for r in trailing) / n, 2),
        },
    }

    return expense_trends, next_month_projection


def _aggregate_products(
    work: pd.DataFrame,
    has_units_sold: bool,
    po_unit_costs: Optional[dict[str, float]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Compute `product_unit_economics` and `product_profitability`, excluding zero-sales
    company overhead sentinel rows while preserving unknown-product flags.
    """
    prod_work = work[~work["_is_overhead_row"]].copy()
    if prod_work.empty:
        return [], []

    if "product_name" in prod_work.columns:
        prod_work["product_name"] = prod_work["product_name"].fillna("UNKNOWN_PRODUCT")
    if "category" in prod_work.columns:
        prod_work["category"] = prod_work["category"].fillna("Unknown")

    group_cols = ["product_id"]
    if "product_name" in prod_work.columns:
        group_cols.append("product_name")
    if "category" in prod_work.columns:
        group_cols.append("category")

    prod_df = (
        prod_work.groupby(group_cols, as_index=False)
        .agg(
            units_sold=("units_sold", "sum"),
            record_count=("revenue", "count"),
            gross_revenue=("gross_revenue", "sum"),
            discounts=("discounts", "sum"),
            refunds=("refunds", "sum"),
            revenue=("revenue", "sum"),
            cogs=("product_cost", "sum"),
            shipping_cost=("shipping_cost", "sum"),
            fulfillment_cost=("fulfillment_cost", "sum"),
            marketing_cost=("marketing_cost", "sum"),
            overhead_cost=("overhead_cost", "sum"),
            total_expenses=("total_expenses", "sum"),
            net_profit=("net_profit", "sum"),
            missing_cost_rows=("_missing_cost_row", "sum"),
            missing_cost_units=("_missing_cost_units", "sum"),
            unknown_product_rows=("_unknown_product_row", "sum"),
        )
        .sort_values("net_profit", ascending=False)
    )

    product_unit_economics: list[dict[str, Any]] = []
    product_profitability: list[dict[str, Any]] = []

    for _, row in prod_df.iterrows():
        units = int(row["units_sold"])
        rev = float(row["revenue"])
        gross_rev = float(row["gross_revenue"])
        cogs = float(row["cogs"])
        fulfill = float(row["fulfillment_cost"])
        total_exp = float(row["total_expenses"])
        net_prof = float(row["net_profit"])
        missing_rows = int(row["missing_cost_rows"])
        missing_units = int(row["missing_cost_units"])
        profitability_verified = missing_rows == 0 and missing_units == 0
        is_unknown_product = int(row["unknown_product_rows"]) > 0

        avg_unit_price = round(rev / units, 2) if units > 0 else 0.0
        unit_cogs = round(cogs / units, 2) if units > 0 else 0.0
        unit_shipping = round(float(row["shipping_cost"]) / units, 2) if units > 0 else 0.0
        unit_fulfillment = round(fulfill / units, 2) if units > 0 else 0.0
        unit_contribution = round(avg_unit_price - (unit_cogs + unit_fulfillment), 2)
        net_margin = round((net_prof / rev) * 100, 2) if rev > 0 else 0.0
        discount_pct = (
            round((float(row["discounts"]) / gross_rev) * 100, 2) if gross_rev > 0 else 0.0
        )
        pid_str = str(row["product_id"])
        unit_purchase_cost = (
            po_unit_costs[pid_str]
            if po_unit_costs and pid_str in po_unit_costs
            else unit_cogs
        )

        econ_item: dict[str, Any] = {
            "product_id": row["product_id"],
            "units_sold": units,
            "avg_unit_price": avg_unit_price,
            "unit_cogs": unit_cogs,
            "unit_purchase_cost": unit_purchase_cost,
            "unit_shipping_cost": unit_shipping,
            "unit_fulfillment_cost": unit_fulfillment,
            "unit_contribution_margin": unit_contribution,
            "discount_rate_pct": discount_pct,
            "total_revenue": round(rev, 2),
            "total_expenses": round(total_exp, 2),
            "net_profit": round(net_prof, 2),
            "net_margin_pct": net_margin,
            "product_profit_margin": net_margin,
            "profitability_verified": profitability_verified,
            "is_unknown_product": is_unknown_product,
        }
        prof_item: dict[str, Any] = {
            "product_id": row["product_id"],
            "revenue": round(rev, 2),
            "cogs": round(cogs, 2),
            "total_expenses": round(total_exp, 2),
            "net_profit": round(net_prof, 2),
            "units_sold": units if has_units_sold else int(row["record_count"]),
            "net_margin_pct": net_margin,
            "profitability_verified": profitability_verified,
            "missing_cost_units": missing_units,
            "is_unknown_product": is_unknown_product,
        }

        if "product_name" in prod_df.columns:
            econ_item["product_name"] = row["product_name"]
            prof_item["product_name"] = row["product_name"]
        if "category" in prod_df.columns:
            econ_item["category"] = row["category"]
            prof_item["category"] = row["category"]

        product_unit_economics.append(econ_item)
        product_profitability.append(prof_item)

    return product_unit_economics, product_profitability


def _build_cost_parameters(work: pd.DataFrame) -> dict[str, Any]:
    tot_rev = _col_sum(work, "revenue")
    tot_gross_rev = _col_sum(work, "gross_revenue")
    tot_discounts = _col_sum(work, "discounts")
    tot_cogs = _col_sum(work, "product_cost")
    tot_fulfill = _col_sum(work, "fulfillment_cost")
    tot_overhead = _col_sum(work, "overhead_cost")
    tot_mkt = _col_sum(work, "marketing_cost")
    tot_exp = _col_sum(work, "total_expenses")
    tot_net = _col_sum(work, "net_profit")

    return {
        "currency": "EGP",
        "allocation_method": work.attrs.get("allocation_method", "revenue"),
        "revenue_basis": "Net Revenue = Gross Revenue - Discounts - Refunds (pre-tax)",
        "total_revenue": round(tot_rev, 2),
        "total_expenses": round(tot_exp, 2),
        "net_profit": round(tot_net, 2),
        "gross_margin_pct": round(((tot_rev - tot_cogs) / tot_rev) * 100, 2) if tot_rev > 0 else 0.0,
        "net_margin_pct": round((tot_net / tot_rev) * 100, 2) if tot_rev > 0 else 0.0,
        "discount_rate_pct": round((tot_discounts / tot_gross_rev) * 100, 2)
        if tot_gross_rev > 0
        else 0.0,
        "variable_cost_ratio": round((tot_cogs + tot_fulfill) / tot_rev, 4) if tot_rev > 0 else 0.0,
        "fixed_operational_costs": round(tot_overhead, 2),
        "variable_operational_costs": round(tot_cogs + tot_fulfill, 2),
        "fixed_overhead_total": round(tot_overhead, 2),
        "marketing_spend_total": round(tot_mkt, 2),
        "minimum_cash_reserve": None,
    }


def build_structured_finance_data(
    df: pd.DataFrame,
    budgets_df: Optional[pd.DataFrame] = None,
    *,
    po_df: Optional[pd.DataFrame] = None,
    procurement_spend_basis: Literal["received", "ordered"] = "received",
    department_filter: Optional[str] = None,
    table_coverage: Optional[dict[str, dict[str, Optional[str]]]] = None,
    query_start_date: Optional[str] = None,
    query_end_date: Optional[str] = None,
) -> dict[str, Any]:
    """
    Build standardized machine-readable structured data for downstream
    ML Prediction (time-series) and OR Optimization (unit economics & budget bounds).
    """
    if df.empty:
        return {
            "historical_financials": {
                "daily": [],
                "monthly": [],
            },
            "product_unit_economics": [],
            "department_budgets": [],
            "cost_parameters": {},
            "cost_coverage": {},
            "data_coverage": {},
            "data_quality": {},
        }

    work, has_units_sold = _prepare_finance_frame(df)
    daily_records = _aggregate_time_series(work, group_col="day", output_col="date")
    monthly_records = _aggregate_time_series(work, group_col="month", output_col="month")
    po_unit_costs, supplier_purchase_costs = _extract_supplier_purchase_costs(po_df)
    product_unit_economics, _ = _aggregate_products(
        work, has_units_sold=has_units_sold, po_unit_costs=po_unit_costs
    )
    department_budgets, budget_analysis = _aggregate_budgets(
        work,
        budgets_df=budgets_df,
        po_df=po_df,
        procurement_spend_basis=procurement_spend_basis,
        department_filter=department_filter,
        query_start_date=query_start_date,
        query_end_date=query_end_date,
    )
    cost_params = _build_cost_parameters(work)
    if budget_analysis.get("budget_allocation_limits"):
        cost_params["budget_allocation_limits"] = budget_analysis["budget_allocation_limits"]

    return {
        "historical_financials": {
            "daily": daily_records,
            "monthly": monthly_records,
        },
        "product_unit_economics": product_unit_economics,
        "supplier_unit_purchase_costs": supplier_purchase_costs,
        "department_budgets": department_budgets,
        "cost_parameters": cost_params,
        "cost_coverage": _compute_cost_coverage(work),
        "data_coverage": _compute_data_coverage(
            work,
            query_start_date=query_start_date,
            query_end_date=query_end_date,
            table_coverage=table_coverage,
        ),
        "data_quality": _compute_data_quality(work),
    }


def compute_financial_metrics(
    df: pd.DataFrame,
    budgets_df: Optional[pd.DataFrame] = None,
    *,
    po_df: Optional[pd.DataFrame] = None,
    procurement_spend_basis: Literal["received", "ordered"] = "received",
    department_filter: Optional[str] = None,
    table_coverage: Optional[dict[str, dict[str, Optional[str]]]] = None,
    query_start_date: Optional[str] = None,
    query_end_date: Optional[str] = None,
) -> dict[str, Any]:
    """Compute comprehensive P&L, budget variance, product profitability, coverage, and trends."""
    if df.empty:
        return {
            "period": {},
            "pnl": {},
            "budget_analysis": {},
            "product_profitability": [],
            "monthly_trends": [],
            "expense_trends": {},
            "next_month_projection": {},
            "cost_coverage": {},
            "data_coverage": {},
            "data_quality": {},
            "anomalies": ["No financial records found for the requested filters."],
            "structured_data": build_structured_finance_data(
                df,
                budgets_df,
                po_df=po_df,
                procurement_spend_basis=procurement_spend_basis,
                department_filter=department_filter,
                table_coverage=table_coverage,
                query_start_date=query_start_date,
                query_end_date=query_end_date,
            ),
        }

    work, has_units_sold = _prepare_finance_frame(df)

    # Sum at full precision first; round ONLY for final P&L output
    raw_revenue = _col_sum(work, "revenue")
    raw_discounts = _col_sum(work, "discounts")
    raw_refunds = _col_sum(work, "refunds")
    raw_tax = _col_sum(work, "tax_amount")
    raw_gross_revenue = _col_sum(work, "gross_revenue")

    raw_cogs = _col_sum(work, "product_cost")
    raw_shipping = _col_sum(work, "shipping_cost")
    raw_packaging = _col_sum(work, "packaging_cost")
    raw_operational = _col_sum(work, "operational_cost")
    raw_other_op = _col_sum(work, "other_operating_cost")
    raw_marketing = _col_sum(work, "marketing_cost")

    total_revenue = round(raw_revenue, 2)
    total_expenses = round(_col_sum(work, "total_expenses"), 2)
    gross_profit = round(raw_revenue - raw_cogs, 2)
    net_profit = round(total_revenue - total_expenses, 2)

    gross_margin_pct = round((gross_profit / raw_revenue) * 100, 2) if raw_revenue > 0 else 0.0
    net_margin_pct = round((net_profit / raw_revenue) * 100, 2) if raw_revenue > 0 else 0.0
    discount_rate_pct = (
        round((raw_discounts / raw_gross_revenue) * 100, 2) if raw_gross_revenue > 0 else 0.0
    )

    daily_records = _aggregate_time_series(work, group_col="day", output_col="date")
    monthly_records = _aggregate_time_series(work, group_col="month", output_col="month")
    po_unit_costs, supplier_purchase_costs = _extract_supplier_purchase_costs(po_df)
    product_unit_economics, product_profitability = _aggregate_products(
        work, has_units_sold=has_units_sold, po_unit_costs=po_unit_costs
    )
    department_budgets, budget_analysis = _aggregate_budgets(
        work,
        budgets_df=budgets_df,
        po_df=po_df,
        procurement_spend_basis=procurement_spend_basis,
        department_filter=department_filter,
        query_start_date=query_start_date,
        query_end_date=query_end_date,
    )
    cost_coverage = _compute_cost_coverage(work)
    data_coverage = _compute_data_coverage(
        work,
        query_start_date=query_start_date,
        query_end_date=query_end_date,
        table_coverage=table_coverage,
    )
    data_quality = _compute_data_quality(work)
    expense_trends, next_month_projection = _compute_expense_trends_and_projection(monthly_records)

    monthly_trends = [
        {
            "month": row["month"],
            "revenue": row["revenue"],
            "expenses": row["total_expenses"],
            "net_profit": row["net_profit"],
            "discounts": row["discounts"],
            "refunds": row["refunds"],
            "net_margin_pct": row["net_margin_pct"],
        }
        for row in monthly_records
    ]

    anomalies: list[str] = []
    if not cost_coverage["profitability_verified"]:
        anomalies.append(
            f"Missing COGS detected for {len(cost_coverage['missing_cost_products'])} product(s) "
            f"({cost_coverage['missing_cost_units']} units, "
            f"{cost_coverage['missing_cost_revenue']:,.2f} EGP revenue; "
            f"cost coverage {cost_coverage['coverage_pct']}%). "
            f"Profitability metrics are unverified and may be overstated."
        )
    if data_quality["unknown_product_ids"]:
        anomalies.append(
            f"Unknown product_id(s) not found in shared.products: "
            f"{', '.join(data_quality['unknown_product_ids'])}."
        )
    if data_quality["unclassified_expense_egp"] > 0:
        anomalies.append(
            f"Unclassified expense transactions totaling {data_quality['unclassified_expense_egp']:,.2f} EGP "
            "were included in other_operating_cost and require accounting review."
        )
    if data_coverage.get("source_gaps"):
        anomalies.extend(data_coverage["source_gaps"])
    elif (
        data_coverage["missing_leading_days"] > 2
        or data_coverage["missing_trailing_days"] > 2
        or (
            query_end_date
            and pd.to_datetime(query_end_date) > pd.to_datetime(DEFAULT_DATA_END)
        )
    ):
        anomalies.append(
            f"Partial date coverage: requested {data_coverage['requested_start_date']} to "
            f"{data_coverage['requested_end_date']}, but available records only span "
            f"{data_coverage['actual_start_date']} to {data_coverage['actual_end_date']}."
        )

    if net_margin_pct < 10.0:
        anomalies.append(f"Low overall net profit margin ({net_margin_pct}%).")
    if discount_rate_pct > 12.0:
        anomalies.append(
            f"Elevated promotional discount rate ({discount_rate_pct}% of gross revenue)."
        )

    loss_products = [p for p in product_profitability if p["net_profit"] < 0]
    if loss_products:
        anomalies.append(f"{len(loss_products)} product(s) recorded negative net profit.")

    over_budget_depts = [
        d
        for d, info in budget_analysis.get("by_department", {}).items()
        if info.get("status") == "over_budget"
    ]
    if over_budget_depts:
        anomalies.append(f"Budget overrun detected in department(s): {', '.join(over_budget_depts)}.")

    if budget_analysis and budgets_df is not None and not budgets_df.empty:
        if not budget_analysis.get("period_bounds_verified", False):
            anomalies.append(
                "Budget rows lacked period_start/period_end columns; temporal proration could not be verified."
            )
        if budget_analysis.get("overlapping_budget_periods"):
            anomalies.append(
                "Overlapping budget periods detected for department(s): "
                f"{', '.join(budget_analysis['overlapping_budget_periods'])}. "
                "Budget compliance cannot be certified until overlaps are resolved."
            )
        if budget_analysis.get("unmapped_departments"):
            anomalies.append(
                "Actual spend tracking is unavailable for department(s): "
                f"{', '.join(budget_analysis['unmapped_departments'])}."
            )
        if (
            budget_analysis.get("procurement_spend_basis") == "cogs_proxy"
            and any(
                d.strip().lower() == "procurement"
                for d in budget_analysis.get("by_department", {})
            )
        ):
            anomalies.append(
                "Procurement actual spend used COGS as a proxy (purchase orders not supplied); "
                "COGS reflects sold goods rather than supplier purchases."
            )

    anomalies.extend(expense_trends.get("expense_spikes", []))

    cost_params = _build_cost_parameters(work)
    if budget_analysis.get("budget_allocation_limits"):
        cost_params["budget_allocation_limits"] = budget_analysis["budget_allocation_limits"]

    structured_data = {
        "historical_financials": {
            "daily": daily_records,
            "monthly": monthly_records,
        },
        "product_unit_economics": product_unit_economics,
        "supplier_unit_purchase_costs": supplier_purchase_costs,
        "department_budgets": department_budgets,
        "cost_parameters": cost_params,
        "cost_coverage": cost_coverage,
        "data_coverage": data_coverage,
        "data_quality": data_quality,
    }

    prod_only = work[~work["_is_overhead_row"]]
    return {
        "period": {
            "start_date": work["date"].min().strftime("%Y-%m-%d"),
            "end_date": work["date"].max().strftime("%Y-%m-%d"),
            "records_analyzed": int(len(work)),
            "unique_products": int(prod_only["product_id"].nunique()) if not prod_only.empty else 0,
        },
        "pnl": {
            "gross_revenue": round(raw_gross_revenue, 2),
            "total_discounts": round(raw_discounts, 2),
            "total_refunds": round(raw_refunds, 2),
            "total_tax_amount": round(raw_tax, 2),
            "discount_rate_pct": discount_rate_pct,
            "total_revenue": total_revenue,
            "total_cogs": round(raw_cogs, 2),
            "total_shipping_cost": round(raw_shipping, 2),
            "total_packaging_cost": round(raw_packaging, 2),
            "total_operational_cost": round(raw_operational, 2),
            "total_other_operating_cost": round(raw_other_op, 2),
            "total_marketing_cost": round(raw_marketing, 2),
            "total_expenses": total_expenses,
            "gross_profit": gross_profit,
            "gross_margin_pct": gross_margin_pct,
            "net_profit": net_profit,
            "net_margin_pct": net_margin_pct,
            "profitability_verified": cost_coverage["profitability_verified"],
            "revenue_basis": "Net Revenue = Gross Revenue - Discounts - Refunds (pre-tax)",
            "allocation_method": work.attrs.get("allocation_method", "revenue"),
        },
        "budget_analysis": budget_analysis,
        "product_profitability": product_profitability,
        "monthly_trends": monthly_trends,
        "expense_trends": expense_trends,
        "next_month_projection": next_month_projection,
        "cost_coverage": cost_coverage,
        "data_coverage": data_coverage,
        "data_quality": data_quality,
        "anomalies": anomalies,
        "structured_data": structured_data,
    }


def compare_financial_periods(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict[str, Any]:
    """Compare P&L metrics between Period A (baseline) and Period B (target)."""
    metrics_a = compute_financial_metrics(df_a)
    metrics_b = compute_financial_metrics(df_b)

    pnl_a = metrics_a["pnl"]
    pnl_b = metrics_b["pnl"]
    if not pnl_a or not pnl_b:
        return {
            "error": "Insufficient data in one or both periods for comparison.",
            "period_a": metrics_a["period"],
            "period_b": metrics_b["period"],
        }

    def _delta(key: str, *, is_rate: bool = False) -> dict[str, Any]:
        val_a = float(pnl_a.get(key, 0.0))
        val_b = float(pnl_b.get(key, 0.0))
        diff = round(val_b - val_a, 2)
        if is_rate:
            return {
                "period_a": val_a,
                "period_b": val_b,
                "diff_pts": diff,
                "diff": diff,
            }
        pct = round((diff / abs(val_a)) * 100, 2) if val_a != 0 else 0.0
        return {"period_a": val_a, "period_b": val_b, "diff": diff, "pct_change": pct}

    return {
        "period_a": metrics_a["period"],
        "period_b": metrics_b["period"],
        "comparison": {
            "total_revenue": _delta("total_revenue"),
            "total_discounts": _delta("total_discounts"),
            "total_refunds": _delta("total_refunds"),
            "total_cogs": _delta("total_cogs"),
            "total_shipping_cost": _delta("total_shipping_cost"),
            "total_packaging_cost": _delta("total_packaging_cost"),
            "total_marketing_cost": _delta("total_marketing_cost"),
            "total_operational_cost": _delta("total_operational_cost"),
            "total_expenses": _delta("total_expenses"),
            "gross_profit": _delta("gross_profit"),
            "net_profit": _delta("net_profit"),
            "net_margin_pct": _delta("net_margin_pct", is_rate=True),
        },
    }


def simulate_financial_scenario(
    df: pd.DataFrame,
    revenue_change_pct: float = 0.0,
    price_change_pct: float = 0.0,
    volume_change_pct: float = 0.0,
    discount_change_pct: Optional[float] = None,
    target_discount_rate_pct: Optional[float] = None,
    discount_rate_delta_pts: Optional[float] = None,
    cogs_change_pct: float = 0.0,
    shipping_change_pct: float = 0.0,
    packaging_change_pct: float = 0.0,
    marketing_change_pct: float = 0.0,
    operational_change_pct: float = 0.0,
    procurement_change_pct: Optional[float] = None,
    target_min_margin_pct: float = 10.0,
    budgets_df: Optional[pd.DataFrame] = None,
    po_df: Optional[pd.DataFrame] = None,
    procurement_spend_basis: Literal["received", "ordered"] = "received",
    query_start_date: Optional[str] = None,
    query_end_date: Optional[str] = None,
) -> dict[str, Any]:
    """
    Run a deterministic what-if financial simulation with strict guardrails:
      - Rejects multiple discount levers in a single simulation.
      - Rejects combining `revenue_change_pct` with `price_change_pct` or `volume_change_pct`.
      - Rejects percentage reductions below -100% or target discount rate outside [0, 100].
      - Keeps Procurement budget independent from COGS/volume unless `procurement_change_pct` is explicitly set.
      - Separates `profitable`, `margin_healthy`, `profitability_feasible`, and `budget_feasible`.
      - Refuses to certify `budget_feasible = True` when overlapping or unverified budgets exist.
      - Flags scenarios where discounts/refunds exceed gross revenue (net revenue floored at 0.0).
    """
    # 1. Reject conflicting discount levers
    active_discount_modes: list[str] = []
    if target_discount_rate_pct is not None:
        active_discount_modes.append("target_discount_rate_pct")
    if discount_rate_delta_pts is not None:
        active_discount_modes.append("discount_rate_delta_pts")
    if discount_change_pct is not None:
        active_discount_modes.append("discount_change_pct")

    if len(active_discount_modes) > 1:
        return {
            "error": (
                "Conflicting discount parameters provided: "
                f"{', '.join(active_discount_modes)}. Supply at most ONE discount lever per simulation."
            )
        }

    # 2. Reject revenue_change_pct combined with price/volume levers (prevents double counting)
    if revenue_change_pct != 0.0 and (price_change_pct != 0.0 or volume_change_pct != 0.0):
        return {
            "error": (
                "Conflicting revenue parameters: use either 'revenue_change_pct' alone OR "
                "unit-level 'price_change_pct'/'volume_change_pct', not both."
            )
        }

    # 3. Validate percentage bounds
    pct_checks: dict[str, float] = {
        "revenue_change_pct": revenue_change_pct,
        "price_change_pct": price_change_pct,
        "volume_change_pct": volume_change_pct,
        "cogs_change_pct": cogs_change_pct,
        "shipping_change_pct": shipping_change_pct,
        "packaging_change_pct": packaging_change_pct,
        "marketing_change_pct": marketing_change_pct,
        "operational_change_pct": operational_change_pct,
    }
    if discount_change_pct is not None:
        pct_checks["discount_change_pct"] = discount_change_pct
    if procurement_change_pct is not None:
        pct_checks["procurement_change_pct"] = procurement_change_pct

    for param_name, val in pct_checks.items():
        if val < -100.0:
            return {
                "error": (
                    f"Invalid parameter '{param_name}={val}': percentage reductions "
                    "cannot be below -100%."
                )
            }

    if target_discount_rate_pct is not None and not (0.0 <= target_discount_rate_pct <= 100.0):
        return {
            "error": (
                f"Invalid parameter 'target_discount_rate_pct={target_discount_rate_pct}': "
                "must be between 0% and 100%."
            )
        }

    base_metrics = compute_financial_metrics(
        df,
        budgets_df=budgets_df,
        po_df=po_df,
        procurement_spend_basis=procurement_spend_basis,
        query_start_date=query_start_date,
        query_end_date=query_end_date,
    )
    baseline = base_metrics["pnl"]
    if not baseline:
        return {"error": "No baseline financial data available for simulation."}

    vol_factor = 1.0 + volume_change_pct / 100.0
    price_factor = 1.0 + price_change_pct / 100.0
    rev_factor = 1.0 + revenue_change_pct / 100.0

    sim_gross_rev = round(baseline["gross_revenue"] * price_factor * vol_factor * rev_factor, 2)
    sim_refunds = round(baseline["total_refunds"] * price_factor * vol_factor * rev_factor, 2)

    if target_discount_rate_pct is not None:
        sim_discounts = round(sim_gross_rev * (float(target_discount_rate_pct) / 100.0), 2)
        discount_mode = "target_discount_rate_pct"
    elif discount_rate_delta_pts is not None:
        new_rate = min(
            max(baseline["discount_rate_pct"] + float(discount_rate_delta_pts), 0.0), 100.0
        )
        sim_discounts = round(sim_gross_rev * (new_rate / 100.0), 2)
        discount_mode = "discount_rate_delta_pts"
    else:
        eff_disc_pct = float(discount_change_pct or 0.0)
        sim_discounts = round(
            baseline["total_discounts"] * vol_factor * (1.0 + eff_disc_pct / 100.0), 2
        )
        discount_mode = "discount_amount_change_pct"

    raw_sim_revenue = sim_gross_rev - sim_discounts - sim_refunds
    revenue_floored_at_zero = raw_sim_revenue < 0
    sim_revenue = round(max(raw_sim_revenue, 0.0), 2)
    sim_discount_rate = (
        round((sim_discounts / sim_gross_rev) * 100.0, 2) if sim_gross_rev > 0 else 0.0
    )

    sim_cogs = round(baseline["total_cogs"] * vol_factor * (1.0 + cogs_change_pct / 100.0), 2)
    sim_shipping = round(
        baseline["total_shipping_cost"] * vol_factor * (1.0 + shipping_change_pct / 100.0), 2
    )
    sim_packaging = round(
        baseline["total_packaging_cost"] * vol_factor * (1.0 + packaging_change_pct / 100.0), 2
    )
    sim_marketing = round(
        baseline["total_marketing_cost"] * (1.0 + marketing_change_pct / 100.0), 2
    )
    sim_operational = round(
        (baseline["total_operational_cost"] + baseline["total_other_operating_cost"])
        * (1.0 + operational_change_pct / 100.0),
        2,
    )

    sim_expenses = round(
        sim_cogs + sim_shipping + sim_packaging + sim_marketing + sim_operational, 2
    )
    sim_net_profit = round(sim_revenue - sim_expenses, 2)
    sim_net_margin = round((sim_net_profit / sim_revenue) * 100.0, 2) if sim_revenue > 0 else 0.0

    profit_impact = round(sim_net_profit - baseline["net_profit"], 2)
    profit_impact_pct = (
        round((profit_impact / abs(baseline["net_profit"])) * 100.0, 2)
        if baseline["net_profit"] != 0
        else 0.0
    )

    # Departmental Budget Feasibility Assessment
    budget_info = base_metrics.get("budget_analysis") or {}
    by_dept = budget_info.get("by_department") or {}
    overlapping_depts = budget_info.get("overlapping_budget_periods") or []
    dept_budget_checks: dict[str, Any] = {}
    over_budget_depts: list[str] = []
    simulated_depts: list[str] = []
    held_constant_depts: list[str] = []
    unavailable_depts: list[str] = []
    unverified_overlap_depts: list[str] = []
    budget_feasible: Optional[bool] = None
    used_unsplit_company_budget = False

    if by_dept:
        for dept, info in by_dept.items():
            dept_key = dept.strip().lower()
            status = info.get("status")
            alloc = float(info["allocated"])

            if status == "unavailable" or info.get("actual") is None:
                unavailable_depts.append(dept)
                dept_budget_checks[dept] = {
                    "allocated": round(alloc, 2),
                    "simulated_spend": None,
                    "remaining_budget": None,
                    "within_budget": None,
                    "basis": "unavailable",
                }
                continue

            if status == "overlap_unverified":
                unverified_overlap_depts.append(dept)
                dept_budget_checks[dept] = {
                    "allocated": round(alloc, 2),
                    "simulated_spend": round(float(info["actual"]), 2),
                    "remaining_budget": None,
                    "within_budget": None,
                    "basis": "overlap_unverified",
                }
                continue

            base_actual = float(info["actual"])
            if dept_key == "marketing":
                sim_spend = sim_marketing
                changed = marketing_change_pct != 0.0
                basis = "simulated" if changed else "held_constant"
            elif dept_key == "logistics":
                sim_spend = round(sim_shipping + sim_packaging, 2)
                changed = (
                    volume_change_pct != 0.0
                    or shipping_change_pct != 0.0
                    or packaging_change_pct != 0.0
                )
                basis = "simulated" if changed else "held_constant"
            elif dept_key == "operations":
                sim_spend = sim_operational
                changed = operational_change_pct != 0.0
                basis = "simulated" if changed else "held_constant"
            elif dept_key == "procurement":
                # Procurement PO spend is decoupled from COGS/sales volume unless explicitly simulated
                if procurement_change_pct is not None:
                    sim_spend = round(base_actual * (1.0 + procurement_change_pct / 100.0), 2)
                    changed = procurement_change_pct != 0.0
                    basis = "simulated_procurement_lever"
                else:
                    sim_spend = round(base_actual, 2)
                    changed = False
                    basis = "held_constant_po_baseline"
            else:
                sim_spend = round(base_actual, 2)
                changed = False
                basis = "held_constant"

            if changed:
                simulated_depts.append(dept)
            else:
                held_constant_depts.append(dept)

            rem = round(alloc - sim_spend, 2)
            dept_ok = sim_spend <= alloc
            if not dept_ok:
                over_budget_depts.append(dept)
            dept_budget_checks[dept] = {
                "allocated": round(alloc, 2),
                "simulated_spend": round(sim_spend, 2),
                "remaining_budget": rem,
                "within_budget": dept_ok,
                "basis": basis,
            }

        if over_budget_depts:
            budget_feasible = False
        elif overlapping_depts or unverified_overlap_depts or unavailable_depts:
            # Cannot certify budget compliance when any department has overlapping/unavailable budgets
            budget_feasible = None
        else:
            total_allocated = float(budget_info.get("total_allocated", 0.0))
            total_sim_tracked = round(
                sum(
                    float(c["simulated_spend"])
                    for c in dept_budget_checks.values()
                    if c["simulated_spend"] is not None
                ),
                2,
            )
            budget_feasible = total_sim_tracked <= total_allocated
    elif "total_allocated" in budget_info and budget_info.get("budget_verified", True):
        total_allocated = float(budget_info["total_allocated"])
        budget_feasible = sim_expenses <= total_allocated
        used_unsplit_company_budget = True

    profitable = sim_net_profit > 0
    margin_healthy = sim_net_margin >= target_min_margin_pct
    profitability_feasible = profitable and margin_healthy

    feasibility_notes: list[str] = []
    if revenue_floored_at_zero:
        feasibility_notes.append(
            "Simulated discounts and refunds exceed gross revenue; net revenue was floored at 0.0 EGP."
        )
    if not profitable:
        feasibility_notes.append("Scenario results in a net operating loss.")
    elif not margin_healthy:
        feasibility_notes.append(
            f"Scenario is profitable ({sim_net_profit:,.2f} EGP) but net margin ({sim_net_margin}%) "
            f"is below the {target_min_margin_pct}% commercial health target."
        )
    if over_budget_depts:
        feasibility_notes.append(
            f"Simulated spend exceeds departmental budget(s): {', '.join(over_budget_depts)}."
        )
    elif budget_feasible is False:
        feasibility_notes.append(
            f"Simulated expenses ({sim_expenses:,.2f} EGP) exceed total allocated budget."
        )
    if used_unsplit_company_budget:
        feasibility_notes.append(
            "Departmental budget breakdown unavailable; compared total company budget against "
            "total simulated expenses (including COGS)."
        )
    if unverified_overlap_depts:
        feasibility_notes.append(
            f"Budget feasibility cannot be certified due to overlapping budget periods in: "
            f"{', '.join(unverified_overlap_depts)}."
        )
    if unavailable_depts:
        feasibility_notes.append(
            f"Actual spend unavailable for department(s): {', '.join(unavailable_depts)}."
        )
    if held_constant_depts:
        feasibility_notes.append(
            f"Unaffected departments held at baseline actual spend: {', '.join(held_constant_depts)}."
        )
    if not baseline.get("profitability_verified", True):
        feasibility_notes.append(
            "Baseline COGS coverage is incomplete; treat simulated profit as an upper bound."
        )

    if not profitable or budget_feasible is False:
        overall_status = "not_feasible"
    elif (
        not margin_healthy
        or profit_impact < 0
        or revenue_floored_at_zero
        or (budget_feasible is None and bool(unverified_overlap_depts))
    ):
        overall_status = "caution"
    else:
        overall_status = "feasible"

    return {
        "discount_mode": discount_mode,
        "assumptions_pct": {
            "revenue_change_pct": revenue_change_pct,
            "price_change_pct": price_change_pct,
            "volume_change_pct": volume_change_pct,
            "discount_change_pct": discount_change_pct,
            "target_discount_rate_pct": target_discount_rate_pct,
            "discount_rate_delta_pts": discount_rate_delta_pts,
            "cogs_change_pct": cogs_change_pct,
            "shipping_change_pct": shipping_change_pct,
            "packaging_change_pct": packaging_change_pct,
            "marketing_change_pct": marketing_change_pct,
            "operational_change_pct": operational_change_pct,
            "procurement_change_pct": procurement_change_pct,
        },
        "baseline": {
            "gross_revenue": baseline["gross_revenue"],
            "total_discounts": baseline["total_discounts"],
            "total_refunds": baseline["total_refunds"],
            "discount_rate_pct": baseline["discount_rate_pct"],
            "total_revenue": baseline["total_revenue"],
            "total_expenses": baseline["total_expenses"],
            "net_profit": baseline["net_profit"],
            "net_margin_pct": baseline["net_margin_pct"],
        },
        "simulated": {
            "gross_revenue": sim_gross_rev,
            "total_discounts": sim_discounts,
            "total_refunds": sim_refunds,
            "discount_rate_pct": sim_discount_rate,
            "total_revenue": sim_revenue,
            "total_expenses": sim_expenses,
            "net_profit": sim_net_profit,
            "net_margin_pct": sim_net_margin,
        },
        "net_profit_impact": profit_impact,
        "net_profit_impact_pct": profit_impact_pct,
        "feasibility": {
            "overall_status": overall_status,
            "status": overall_status,
            "profitable": profitable,
            "margin_healthy": margin_healthy,
            "target_min_margin_pct": target_min_margin_pct,
            "profitability_feasible": profitability_feasible,
            "budget_feasible": budget_feasible,
            "within_budget": budget_feasible,
            "revenue_floored_at_zero": revenue_floored_at_zero,
            "by_department": dept_budget_checks,
            "over_budget_departments": over_budget_depts,
            "simulated_departments": simulated_depts,
            "held_constant_departments": held_constant_depts,
            "unavailable_departments": unavailable_depts,
            "unverified_overlap_departments": unverified_overlap_depts,
            "budget_coverage_note": (
                "Departments not targeted by simulation levers (including Procurement unless "
                "'procurement_change_pct' is supplied) are held constant at baseline actual spend. "
                "Comparison covers tracked departments with verified, non-overlapping budgets only."
            ),
            "is_cash_flow_forecast": False,
            "scope_disclaimer": (
                "Evaluates projected operating profitability and departmental budget compliance using "
                "deterministic accounting levers (price and volume changes are modeled independently without "
                "demand elasticity); does NOT verify actual cash-on-hand or liquidity runway."
            ),
            "notes": feasibility_notes,
        },
    }