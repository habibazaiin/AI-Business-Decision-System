
import math
from datetime import timedelta


PRODUCT_RISK_WEIGHTS = {
    "stockout_risk": 0.35,
    "overstock_risk": 0.25,
    "demand_uncertainty": 0.15,
    "supplier_dependency": 0.15,
}
MAX_PRODUCT_WEIGHT = sum(PRODUCT_RISK_WEIGHTS.values())


class InventoryRiskService:

    def __init__(self, repository):
        self.repository = repository

    def assess_risks(
        self,
        analysis_period_days: int = 30,
        max_days_of_supply: int = 120,
        minimum_confidence: float = 0.5,
        minimum_snapshot_coverage: float = 0.8,
        minimum_po_observations: int = 2,
    ) -> dict:

        if analysis_period_days <= 0:
            raise ValueError("analysis_period_days must be positive")

        if max_days_of_supply <= 0:
            raise ValueError("max_days_of_supply must be positive")

        if not (0 < minimum_confidence <= 1):
            raise ValueError("minimum_confidence must be in (0, 1]")

        if not (0 < minimum_snapshot_coverage <= 1):
            raise ValueError(
                "minimum_snapshot_coverage must be in (0, 1]"
            )

        if minimum_po_observations < 2:
            raise ValueError(
                "minimum_po_observations must be at least 2"
            )

        snapshots = self.repository.get_latest_snapshots()

        warehouse_usage_rows = (
            self.repository.get_warehouse_capacity_usage()
        )
        warehouse_capacity_summary, warehouse_by_id = (
            self._evaluate_warehouse_capacity(warehouse_usage_rows)
        )

        if not snapshots:
            return self._build_assessment_payload(
                risk_results=[],
                warehouse_capacity_summary=warehouse_capacity_summary,
                analysis_period_days=analysis_period_days,
                minimum_confidence=minimum_confidence,
                minimum_snapshot_coverage=minimum_snapshot_coverage,
                minimum_po_observations=minimum_po_observations,
            )

        policies = self.repository.get_replenishment_policies()
        policy_map = {
            (row["product_id"], row["warehouse_id"]): row
            for row in policies
        }

        product_flags = self.repository.get_product_active_flags()
        product_active_map = {
            row["product_id"]: row.get("is_active")
            for row in product_flags
        }

        snapshot_dates = [row["snapshot_date"] for row in snapshots]
        earliest_date = min(snapshot_dates)
        latest_date = max(snapshot_dates)

        sales_start = earliest_date - timedelta(
            days=analysis_period_days - 1
        )

        sales = self.repository.get_sales_history(
            start_date=sales_start,
            end_date=latest_date,
        )

        coverage_rows = self.repository.get_snapshot_coverage_counts(
            analysis_period_days=analysis_period_days
        )
        coverage_map = {
            (row["product_id"], row["warehouse_id"]): int(
                row["snapshot_days_count"]
            )
            for row in coverage_rows
        }

        shipments = self.repository.get_open_incoming_shipments(
            as_of_date=earliest_date
        )

        po_stats_rows = (
            self.repository.get_historical_po_supplier_stats()
        )
        po_stats_map = {
            (row["product_id"], row["warehouse_id"]): row
            for row in po_stats_rows
        }

        sales_by_pair: dict[tuple, list[dict]] = {}
        for sale in sales:
            pair = (sale["product_id"], sale["warehouse_id"])
            sales_by_pair.setdefault(pair, []).append(sale)

        shipments_by_pair: dict[tuple, list[dict]] = {}
        for shipment in shipments:
            pair = (shipment["product_id"], shipment["warehouse_id"])
            shipments_by_pair.setdefault(pair, []).append(shipment)

        risk_results = []

        for snapshot in snapshots:
            product_id = snapshot["product_id"]
            warehouse_id = snapshot["warehouse_id"]
            as_of_date = snapshot["snapshot_date"]

            on_hand = snapshot["on_hand_quantity"]
            reserved = snapshot["reserved_quantity"]
            available = on_hand - reserved

            pair = (product_id, warehouse_id)
            policy = policy_map.get(pair)
            safety_stock = (
                policy.get("safety_stock") if policy is not None else None
            )
            target_stock_level = (
                policy.get("target_stock_level")
                if policy is not None
                else None
            )
            is_active = product_active_map.get(product_id)

            pair_window_start = as_of_date - timedelta(
                days=analysis_period_days - 1
            )
            pair_sales = [
                sale
                for sale in sales_by_pair.get(pair, [])
                if pair_window_start <= sale["movement_day"] <= as_of_date
            ]

            has_sales_records = bool(pair_sales)
            total_sales = (
                sum(
                    float(sale["daily_sales_quantity"])
                    for sale in pair_sales
                )
                if has_sales_records
                else None
            )
            raw_avg_daily_demand = (
                (total_sales / analysis_period_days)
                if total_sales is not None and total_sales > 0
                else None
            )

            pair_shipments = [
                shipment
                for shipment in shipments_by_pair.get(pair, [])
                if shipment["expected_arrival_date"] > as_of_date
            ]
            incoming_quantity = sum(
                max(
                    shipment["ordered_quantity"]
                    - (shipment.get("received_quantity") or 0),
                    0,
                )
                for shipment in pair_shipments
            )

            # 1. Stockout risk (day-by-day PO arrival simulation)
            stockout_score = self._calculate_stockout_risk(
                available=available,
                safety_stock=safety_stock,
                raw_avg_daily_demand=raw_avg_daily_demand,
                as_of_date=as_of_date,
                analysis_period_days=analysis_period_days,
                pair_shipments=pair_shipments,
            )

            # 2. Overstock risk (distinguishable policy vs demand factors)
            overstock_score, overstock_factors = (
                self._calculate_overstock_risk(
                    available=available,
                    target_stock_level=target_stock_level,
                    is_active=is_active,
                    raw_avg_daily_demand=raw_avg_daily_demand,
                    max_days_of_supply=max_days_of_supply,
                )
            )

            # 3. Demand uncertainty (CV gated by confirmed daily coverage)
            snapshot_days_count = coverage_map.get(pair, 0)
            demand_uncertainty_score = (
                self._calculate_demand_uncertainty_risk(
                    pair_sales=pair_sales,
                    total_sales=total_sales,
                    pair_window_start=pair_window_start,
                    analysis_period_days=analysis_period_days,
                    snapshot_days_count=snapshot_days_count,
                    minimum_snapshot_coverage=minimum_snapshot_coverage,
                )
            )

            # 4. Supplier dependency (distinguishable factors)
            supplier_score, supplier_factors = (
                self._calculate_supplier_dependency_risk(
                    available=available,
                    incoming_quantity=incoming_quantity,
                    po_stat=po_stats_map.get(pair),
                    minimum_po_observations=minimum_po_observations,
                )
            )

            # 5. Warehouse capacity (contextual warehouse-level ONLY)
            wh_summary = warehouse_by_id.get(warehouse_id)
            warehouse_capacity_score = (
                wh_summary["warehouse_capacity_score"]
                if wh_summary is not None
                else None
            )
            warehouse_utilization_pct = (
                wh_summary["utilization_pct"]
                if wh_summary is not None
                else None
            )
            combined_overstock_capacity_pressure = (
                overstock_score is not None
                and overstock_score >= 55
                and warehouse_capacity_score is not None
                and warehouse_capacity_score >= 75
            )

            # Product-level aggregation (4 product dimensions ONLY)
            product_scores = {
                "stockout_risk": stockout_score,
                "overstock_risk": overstock_score,
                "demand_uncertainty": demand_uncertainty_score,
                "supplier_dependency": supplier_score,
            }
            available_dims = {
                dim: score
                for dim, score in product_scores.items()
                if score is not None
            }
            missing_dimensions = [
                dim
                for dim, score in product_scores.items()
                if score is None
            ]

            available_weight = sum(
                PRODUCT_RISK_WEIGHTS[dim] for dim in available_dims
            )
            data_confidence = round(
                available_weight / MAX_PRODUCT_WEIGHT, 2
            )
            if data_confidence >= 0.8:
                confidence_level = "high"
            elif data_confidence >= 0.5:
                confidence_level = "medium"
            else:
                confidence_level = "low"

            critical_dimension_detected = any(
                score >= 85 for score in available_dims.values()
            )

            if not available_dims:
                weighted_risk_score = None
                overall_risk_score = None
                critical_floor_applied = False
                status = "insufficient_data"
                primary_risk_driver = None
            else:
                raw_weighted = (
                    sum(
                        available_dims[dim] * PRODUCT_RISK_WEIGHTS[dim]
                        for dim in available_dims
                    )
                    / available_weight
                )
                weighted_risk_score = round(raw_weighted, 2)

                nonzero_dims = {
                    dim: score
                    for dim, score in available_dims.items()
                    if score > 0
                }
                primary_risk_driver = (
                    max(
                        nonzero_dims,
                        key=lambda d: (
                            nonzero_dims[d],
                            PRODUCT_RISK_WEIGHTS[d],
                        ),
                    )
                    if nonzero_dims
                    else None
                )

                if (
                    data_confidence < minimum_confidence
                    and not critical_dimension_detected
                ):
                    overall_risk_score = None
                    critical_floor_applied = False
                    status = "insufficient_data"
                elif critical_dimension_detected:
                    critical_floor_applied = raw_weighted < 75.0
                    overall_risk_score = round(
                        max(raw_weighted, 75.0), 2
                    )
                    status = "critical"
                else:
                    critical_floor_applied = False
                    overall_risk_score = weighted_risk_score
                    if raw_weighted >= 75.0:
                        status = "critical"
                    elif raw_weighted >= 50.0:
                        status = "high"
                    elif raw_weighted >= 25.0:
                        status = "medium"
                    else:
                        status = "low"

            risk_results.append({
                "product_id": product_id,
                "warehouse_id": warehouse_id,
                "as_of_date": as_of_date,
                "available_quantity": available,
                "stockout_risk_score": stockout_score,
                "overstock_risk_score": overstock_score,
                "demand_uncertainty_score": demand_uncertainty_score,
                "supplier_dependency_score": supplier_score,
                "warehouse_capacity_score": warehouse_capacity_score,
                "weighted_risk_score": weighted_risk_score,
                "overall_risk_score": overall_risk_score,
                "critical_dimension_detected": critical_dimension_detected,
                "critical_floor_applied": critical_floor_applied,
                "status": status,
                "primary_risk_driver": primary_risk_driver,
                "data_confidence": data_confidence,
                "confidence_level": confidence_level,
                "missing_dimensions": missing_dimensions,
                "risk_factors": {
                    "overstock": overstock_factors,
                    "supplier_dependency": supplier_factors,
                    "warehouse_capacity": {
                        "scope": "warehouse_level",
                        "utilization_pct": warehouse_utilization_pct,
                        "warehouse_capacity_score": (
                            warehouse_capacity_score
                        ),
                        "combined_overstock_capacity_pressure": (
                            combined_overstock_capacity_pressure
                        ),
                    },
                },
            })

        return self._build_assessment_payload(
            risk_results=risk_results,
            warehouse_capacity_summary=warehouse_capacity_summary,
            analysis_period_days=analysis_period_days,
            minimum_confidence=minimum_confidence,
            minimum_snapshot_coverage=minimum_snapshot_coverage,
            minimum_po_observations=minimum_po_observations,
        )

    def _calculate_stockout_risk(
        self,
        available: int | float,
        safety_stock: int | float | None,
        raw_avg_daily_demand: float | None,
        as_of_date,
        analysis_period_days: int,
        pair_shipments: list[dict],
    ) -> int | None:
        if available <= 0:
            return 100

        if safety_stock is not None and safety_stock > 0 and available <= safety_stock:
            return 85

        if raw_avg_daily_demand is None or raw_avg_daily_demand <= 0:
            return None

        shipments_by_date: dict = {}
        for shipment in pair_shipments:
            arrival_date = shipment["expected_arrival_date"]
            remaining = max(
                shipment["ordered_quantity"]
                - (shipment.get("received_quantity") or 0),
                0,
            )
            shipments_by_date[arrival_date] = (
                shipments_by_date.get(arrival_date, 0) + remaining
            )

        projected_stock = float(available)
        days_to_stockout = None

        for day in range(1, analysis_period_days + 1):
            current_date = as_of_date + timedelta(days=day)

            # Daily demand is consumed before shipments arriving on current_date.
            if projected_stock <= raw_avg_daily_demand:
                days_to_stockout = day
                break

            projected_stock -= raw_avg_daily_demand
            projected_stock += shipments_by_date.get(current_date, 0)

        if days_to_stockout is not None:
            if days_to_stockout <= 7:
                return 85
            if days_to_stockout <= 14:
                return 70
            return 55

        days_remaining = available / raw_avg_daily_demand
        if days_remaining <= 14:
            return 35

        return 0

    def _calculate_overstock_risk(
        self,
        available: int | float,
        target_stock_level: int | float | None,
        is_active: bool | None,
        raw_avg_daily_demand: float | None,
        max_days_of_supply: int,
    ) -> tuple[int | None, dict]:
        policy_score = None
        if target_stock_level is None or target_stock_level < 0:
            target_policy_status = "missing_or_invalid"
        elif target_stock_level == 0:
            if is_active is False:
                target_policy_status = "confirmed_discontinued_zero_target"
                policy_score = 80 if available > 0 else 0
            else:
                target_policy_status = "unconfirmed_zero_target"
                policy_score = None
        else:
            target_policy_status = "active_target"
            if available <= 0:
                policy_score = 0
            elif available >= 1.5 * target_stock_level:
                policy_score = 80
            elif available > target_stock_level:
                policy_score = 65
            elif available >= 0.9 * target_stock_level:
                policy_score = 25
            else:
                policy_score = 0

        demand_score = None
        if available <= 0:
            demand_score = 0
        elif raw_avg_daily_demand is not None and raw_avg_daily_demand > 0:
            raw_dos = available / raw_avg_daily_demand
            if raw_dos > 1.5 * max_days_of_supply:
                demand_score = 75
            elif raw_dos > max_days_of_supply:
                demand_score = 55
            elif raw_dos >= 0.85 * max_days_of_supply:
                demand_score = 25
            else:
                demand_score = 0

        if available <= 0:
            combined_score = 0
        elif (
            policy_score is not None
            and policy_score >= 65
            and demand_score is not None
            and demand_score >= 55
        ):
            combined_score = 90
        elif policy_score is not None or demand_score is not None:
            combined_score = max(
                score
                for score in (policy_score, demand_score)
                if score is not None
            )
        else:
            combined_score = None

        factors = {
            "policy_overstock_score": policy_score,
            "demand_overstock_score": demand_score,
            "target_policy_status": target_policy_status,
        }

        return combined_score, factors

    def _calculate_demand_uncertainty_risk(
        self,
        pair_sales: list[dict],
        total_sales: float | None,
        pair_window_start,
        analysis_period_days: int,
        snapshot_days_count: int,
        minimum_snapshot_coverage: float,
    ) -> int | None:
        if not pair_sales or total_sales is None or total_sales <= 0:
            return None

        snapshot_coverage = snapshot_days_count / analysis_period_days
        if snapshot_coverage < minimum_snapshot_coverage:
            return None

        sales_by_day: dict = {}
        for sale in pair_sales:
            day = sale["movement_day"]
            sales_by_day[day] = (
                sales_by_day.get(day, 0.0)
                + float(sale["daily_sales_quantity"])
            )

        daily_series = [
            sales_by_day.get(pair_window_start + timedelta(days=offset), 0.0)
            for offset in range(analysis_period_days)
        ]

        mean_daily = total_sales / analysis_period_days
        if mean_daily <= 0:
            return None

        variance = (
            sum((qty - mean_daily) ** 2 for qty in daily_series)
            / analysis_period_days
        )
        cv = math.sqrt(variance) / mean_daily

        if cv >= 1.0:
            return 90
        if cv >= 0.75:
            return 65
        if cv >= 0.50:
            return 35
        return 0

    def _calculate_supplier_dependency_risk(
        self,
        available: int | float,
        incoming_quantity: int | float,
        po_stat: dict | None,
        minimum_po_observations: int,
    ) -> tuple[int | None, dict]:
        po_count = (
            int(po_stat["po_count"])
            if po_stat is not None and po_stat.get("po_count") is not None
            else 0
        )
        supplier_count = (
            int(po_stat["supplier_count"])
            if po_stat is not None
            and po_stat.get("supplier_count") is not None
            else 0
        )
        if po_stat is None:
            lead_time_po_count = 0
        elif "lead_time_po_count" in po_stat:
            raw_lt_count = po_stat["lead_time_po_count"]
            lead_time_po_count = (
                int(raw_lt_count) if raw_lt_count is not None else 0
            )
        else:
            lead_time_po_count = po_count
        raw_lt_std = (
            po_stat.get("lead_time_std") if po_stat is not None else None
        )

        has_sufficient_supplier_history = po_count >= minimum_po_observations
        has_sufficient_lead_time_history = (
            lead_time_po_count >= minimum_po_observations
        )

        if has_sufficient_supplier_history and supplier_count > 0:
            concentration_score = 40 if supplier_count == 1 else 0
        else:
            concentration_score = None

        if has_sufficient_lead_time_history and raw_lt_std is not None:
            lt_std = float(raw_lt_std)
            if lt_std >= 2.0:
                lead_time_variability_score = 35
            elif lt_std > 0:
                lead_time_variability_score = 20
            else:
                lead_time_variability_score = 0
        else:
            lead_time_variability_score = None

        inventory_position = available + incoming_quantity
        if incoming_quantity > 0 and inventory_position > 0:
            incoming_ratio = incoming_quantity / inventory_position
            if incoming_ratio >= 0.5:
                incoming_dependency_score = 25
            elif incoming_ratio >= 0.25:
                incoming_dependency_score = 10
            else:
                incoming_dependency_score = 0
        elif (
            has_sufficient_supplier_history
            or has_sufficient_lead_time_history
        ):
            incoming_dependency_score = 0
        else:
            incoming_dependency_score = None

        available_sub_scores = [
            score
            for score in (
                concentration_score,
                lead_time_variability_score,
                incoming_dependency_score,
            )
            if score is not None
        ]

        combined_score = (
            min(100, sum(available_sub_scores))
            if available_sub_scores
            else None
        )

        factors = {
            "supplier_concentration_score": concentration_score,
            "lead_time_variability_score": lead_time_variability_score,
            "incoming_order_dependency_score": incoming_dependency_score,
        }

        return combined_score, factors

    def _evaluate_warehouse_capacity(
        self,
        warehouse_usage_rows: list[dict],
    ) -> tuple[list[dict], dict[str, dict]]:
        summary = []
        by_id: dict[str, dict] = {}

        for row in warehouse_usage_rows:
            warehouse_id = row["warehouse_id"]
            warehouse_name = row.get("warehouse_name")
            storage_capacity_m3 = row.get("storage_capacity_m3")
            used_volume_m3 = row.get("used_volume_m3")
            missing_vol_count = int(
                row.get("missing_volume_stocked_sku_count") or 0
            )

            if (
                storage_capacity_m3 is None
                or float(storage_capacity_m3) <= 0
                or used_volume_m3 is None
                or missing_vol_count > 0
            ):
                utilization_pct = None
                score = None
                wh_status = "insufficient_data"
                used_vol_val = (
                    round(float(used_volume_m3), 2)
                    if used_volume_m3 is not None
                    else None
                )
                cap_val = (
                    round(float(storage_capacity_m3), 2)
                    if storage_capacity_m3 is not None
                    else None
                )
            else:
                cap_val = round(float(storage_capacity_m3), 2)
                used_vol_val = round(float(used_volume_m3), 2)
                raw_util = (
                    float(used_volume_m3) / float(storage_capacity_m3)
                ) * 100.0
                utilization_pct = round(raw_util, 2)

                if raw_util >= 95.0:
                    score = 100
                    wh_status = "critical"
                elif raw_util >= 85.0:
                    score = 75
                    wh_status = "high"
                elif raw_util >= 75.0:
                    score = 45
                    wh_status = "medium"
                else:
                    score = 0
                    wh_status = "low"

            entry = {
                "warehouse_id": warehouse_id,
                "warehouse_name": warehouse_name,
                "used_volume_m3": used_vol_val,
                "storage_capacity_m3": cap_val,
                "utilization_pct": utilization_pct,
                "warehouse_capacity_score": score,
                "status": wh_status,
                "scope": "warehouse_level",
            }
            summary.append(entry)
            by_id[warehouse_id] = entry

        return summary, by_id

    def _build_assessment_payload(
        self,
        risk_results: list[dict],
        warehouse_capacity_summary: list[dict],
        analysis_period_days: int,
        minimum_confidence: float,
        minimum_snapshot_coverage: float,
        minimum_po_observations: int,
    ) -> dict:
        status_counts = {
            "critical": 0,
            "high": 0,
            "medium": 0,
            "low": 0,
            "insufficient_data": 0,
        }
        for row in risk_results:
            status_counts[row["status"]] += 1

        util_values = [
            wh["utilization_pct"]
            for wh in warehouse_capacity_summary
            if wh["utilization_pct"] is not None
        ]
        high_pressure_warehouses = [
            wh
            for wh in warehouse_capacity_summary
            if wh["warehouse_capacity_score"] is not None
            and wh["warehouse_capacity_score"] >= 75
        ]

        metrics = {
            "record_count": len(risk_results),
            "critical_count": status_counts["critical"],
            "high_count": status_counts["high"],
            "medium_count": status_counts["medium"],
            "low_count": status_counts["low"],
            "insufficient_data_count": status_counts["insufficient_data"],
            "warehouses_assessed": len(warehouse_capacity_summary),
            "high_pressure_warehouses": len(high_pressure_warehouses),
            "max_warehouse_utilization_pct": (
                max(util_values) if util_values else None
            ),
        }

        findings = []
        risks = []
        recommendations = []

        critical_rows = [
            r for r in risk_results if r["status"] == "critical"
        ]
        high_rows = [r for r in risk_results if r["status"] == "high"]
        combined_pressure_rows = [
            r
            for r in risk_results
            if r["risk_factors"]["warehouse_capacity"][
                "combined_overstock_capacity_pressure"
            ]
        ]

        if critical_rows:
            evidence = [
                (
                    f"{r['product_id']} @ {r['warehouse_id']}: "
                    f"overall_risk_score={r['overall_risk_score']} "
                    f"(weighted={r['weighted_risk_score']}, "
                    f"critical_floor_applied={r['critical_floor_applied']}, "
                    f"primary_driver={r['primary_risk_driver']})"
                )
                for r in critical_rows[:5]
            ]
            findings.append({
                "title": "Critical Product Inventory Risk Detected",
                "description": (
                    f"{len(critical_rows)} product-warehouse pair(s) "
                    f"classified as critical product-level risk."
                ),
                "evidence": evidence,
            })
            risks.append(
                f"{len(critical_rows)} product-warehouse pair(s) are at "
                f"critical product-level inventory risk."
            )

            critical_drivers = {
                r["primary_risk_driver"] for r in critical_rows
            }
            if "stockout_risk" in critical_drivers:
                recommendations.append({
                    "action": (
                        "Prioritize urgent replenishment review for "
                        "critical stockout-risk SKUs."
                    ),
                    "reason": (
                        "Critical stockout exposure risks immediate "
                        "lost sales and fulfillment disruption."
                    ),
                    "priority": "high",
                })
            if "overstock_risk" in critical_drivers:
                recommendations.append({
                    "action": (
                        "Review critical overstock SKUs for markdowns, "
                        "transfers, or replenishment holds."
                    ),
                    "reason": (
                        "Excess inventory ties up working capital and "
                        "increases holding costs."
                    ),
                    "priority": "high",
                })

        if high_rows:
            evidence = [
                (
                    f"{r['product_id']} @ {r['warehouse_id']}: "
                    f"overall_risk_score={r['overall_risk_score']}, "
                    f"primary_driver={r['primary_risk_driver']}"
                )
                for r in high_rows[:5]
            ]
            findings.append({
                "title": "High Product Inventory Risk Detected",
                "description": (
                    f"{len(high_rows)} product-warehouse pair(s) "
                    f"exhibit high product-level risk."
                ),
                "evidence": evidence,
            })
            risks.append(
                f"{len(high_rows)} product-warehouse pair(s) exhibit "
                f"high product-level inventory risk."
            )

        if high_pressure_warehouses:
            wh_evidence = [
                (
                    f"{wh['warehouse_id']}: utilization={wh['utilization_pct']}%, "
                    f"score={wh['warehouse_capacity_score']} (scope=warehouse_level)"
                )
                for wh in high_pressure_warehouses
            ]
            findings.append({
                "title": "Warehouse Capacity Pressure Detected",
                "description": (
                    f"{len(high_pressure_warehouses)} warehouse(s) exceed "
                    f"85% physical storage utilization."
                ),
                "evidence": wh_evidence,
            })
            risks.append(
                f"{len(high_pressure_warehouses)} warehouse(s) face high "
                f"or critical physical storage capacity pressure."
            )

        if combined_pressure_rows:
            comb_evidence = [
                (
                    f"{r['product_id']} @ {r['warehouse_id']}: "
                    f"overstock_risk_score={r['overstock_risk_score']}, "
                    f"warehouse_utilization={r['risk_factors']['warehouse_capacity']['utilization_pct']}%"
                )
                for r in combined_pressure_rows[:5]
            ]
            findings.append({
                "title": "Combined Overstock and Warehouse Capacity Pressure",
                "description": (
                    f"{len(combined_pressure_rows)} overstocked SKU-warehouse "
                    f"pair(s) sit in high-pressure warehouse(s)."
                ),
                "evidence": comb_evidence,
            })
            recommendations.append({
                "action": (
                    "De-prioritize incoming restocks and clear overstocked "
                    "SKUs in capacity-constrained warehouses."
                ),
                "reason": (
                    "Overstocked items are occupying scarce space in "
                    "warehouses above 85% utilization."
                ),
                "priority": "high",
            })

        if status_counts["insufficient_data"] > 0:
            findings.append({
                "title": "Incomplete Data for Subset of Products",
                "description": (
                    f"{status_counts['insufficient_data']} product-warehouse "
                    f"pair(s) had insufficient product-level data confidence "
                    f"(< {minimum_confidence}) and no critical breach."
                ),
                "evidence": [
                    f"{r['product_id']} @ {r['warehouse_id']}: missing={r['missing_dimensions']}"
                    for r in risk_results
                    if r["status"] == "insufficient_data"
                ][:5],
            })
            recommendations.append({
                "action": (
                    "Verify missing sales history, policies, or PO records "
                    "for products flagged with insufficient_data."
                ),
                "reason": (
                    "Missing signals reduce assessment confidence and "
                    "prevent full multi-dimensional risk scoring."
                ),
                "priority": "medium",
            })

        assumptions = [
            (
                "Product-level overall_risk_score uses 4 normalized product "
                "dimensions only (stockout=0.35, overstock=0.25, "
                "demand_uncertainty=0.15, supplier_dependency=0.15; max "
                "weight=0.90). Warehouse capacity is evaluated separately "
                "at warehouse scope using physical on_hand_quantity * volume_m3."
            ),
            (
                "Any product-level dimension score >= 85 triggers a "
                "critical floor of 75.0 while preserving weighted_risk_score "
                "for transparency."
            ),
            (
                f"Demand uncertainty CV requires at least "
                f"{int(minimum_snapshot_coverage * 100)}% daily snapshot "
                f"coverage over the {analysis_period_days}-day window; "
                f"supplier concentration and lead-time variability require "
                f"at least {minimum_po_observations} historical POs."
            ),
            (
                "Missing dimensions are excluded from weight normalization "
                "rather than treated as zero."
            ),
        ]

        summary = (
            f"Inventory risk assessment completed successfully. "
            f"Evaluated {len(risk_results)} records across "
            f"{len(warehouse_capacity_summary)} warehouses "
            f"({status_counts['critical']} critical, "
            f"{status_counts['high']} high, "
            f"{status_counts['medium']} medium, "
            f"{status_counts['low']} low, "
            f"{status_counts['insufficient_data']} insufficient_data)."
        )

        return {
            "record_count": len(risk_results),
            "risk_assessment_period_days": analysis_period_days,
            "risk_results": risk_results,
            "warehouse_capacity_summary": warehouse_capacity_summary,
            "summary": summary,
            "metrics": metrics,
            "findings": findings,
            "risks": risks,
            "recommendations": recommendations,
            "assumptions": assumptions,
        }
