
VALID_OPEN_PO_STATUSES = {"pending", "in_transit"}

SEVERITY_RANK = {
    "underutilized": 0,
    "optimal": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
    "over_capacity": 5,
}

BREACH_TIERS = {"high", "critical", "over_capacity"}


class WarehouseCapacityService:

    def __init__(self, repository):
        self.repository = repository

    def analyze_capacity(
        self,
        warning_utilization_pct: float = 75.0,
        high_utilization_pct: float = 85.0,
        critical_utilization_pct: float = 95.0,
        underutilized_threshold_pct: float = 20.0,
        top_space_consumers_limit: int = 5,
    ) -> dict:

        if not (
            0.0
            <= underutilized_threshold_pct
            < warning_utilization_pct
            < high_utilization_pct
            < critical_utilization_pct
            <= 100.0
        ):
            raise ValueError(
                "Utilization thresholds must satisfy "
                "0 <= underutilized < warning < high < critical <= 100"
            )

        if top_space_consumers_limit < 1:
            raise ValueError(
                "top_space_consumers_limit must be at least 1"
            )

        warehouses = self.repository.get_warehouses()
        snapshots = self.repository.get_latest_snapshots()
        products = self.repository.get_products_catalog()

        product_map = {
            row["product_id"]: row for row in products
        }

        distinct_snapshot_dates = {
            row["snapshot_date"]
            for row in snapshots
            if row.get("snapshot_date") is not None
        }
        analysis_as_of_date = (
            max(distinct_snapshot_dates)
            if distinct_snapshot_dates
            else None
        )
        snapshot_dates_consistent = len(distinct_snapshot_dates) <= 1

        shipments = (
            self.repository.get_open_incoming_shipments(
                as_of_date=analysis_as_of_date
            )
            if analysis_as_of_date is not None
            else []
        )

        snapshots_by_wh: dict[str, list[dict]] = {}
        for snap in snapshots:
            snapshots_by_wh.setdefault(snap["warehouse_id"], []).append(
                snap
            )

        shipments_by_wh: dict[str, list[dict]] = {}
        for shipment in shipments:
            shipments_by_wh.setdefault(
                shipment["warehouse_id"], []
            ).append(shipment)

        warehouse_results = []
        raw_total_capacity = 0.0
        raw_total_used = 0.0
        raw_total_incoming = 0.0
        raw_total_projected = 0.0

        for wh in warehouses:
            warehouse_id = wh["warehouse_id"]
            warehouse_name = wh.get("warehouse_name")
            region = wh.get("region")
            raw_capacity = wh.get("storage_capacity_m3")

            has_valid_capacity = (
                raw_capacity is not None and float(raw_capacity) > 0
            )
            storage_capacity_m3 = (
                round(float(raw_capacity), 2)
                if has_valid_capacity
                else None
            )

            wh_snaps = snapshots_by_wh.get(warehouse_id, [])
            wh_snap_dates = [
                s["snapshot_date"]
                for s in wh_snaps
                if s.get("snapshot_date") is not None
            ]
            warehouse_latest_snapshot_date = (
                max(wh_snap_dates) if wh_snap_dates else None
            )

            stocked_sku_count = 0
            total_on_hand_units = 0
            total_reserved_units = 0
            missing_stocked_volume = False
            raw_used_volume = 0.0
            raw_reserved_volume = 0.0
            sku_volumes = []
            category_volumes: dict[str, float] = {}

            for snap in wh_snaps:
                on_hand = snap["on_hand_quantity"]
                reserved = snap["reserved_quantity"]
                total_on_hand_units += on_hand
                total_reserved_units += reserved

                if on_hand <= 0:
                    continue

                stocked_sku_count += 1
                pid = snap["product_id"]
                product = product_map.get(pid)
                raw_vol = (
                    product.get("volume_m3")
                    if product is not None
                    else None
                )

                if raw_vol is None or float(raw_vol) <= 0:
                    missing_stocked_volume = True
                    continue

                unit_vol = float(raw_vol)
                occupied_vol = on_hand * unit_vol
                raw_used_volume += occupied_vol

                if reserved > 0:
                    raw_reserved_volume += reserved * unit_vol

                category = (
                    product.get("category") or "uncategorized"
                    if product is not None
                    else "uncategorized"
                )
                product_name = (
                    product.get("product_name")
                    if product is not None
                    else None
                )
                category_volumes[category] = (
                    category_volumes.get(category, 0.0) + occupied_vol
                )
                sku_volumes.append({
                    "product_id": pid,
                    "product_name": product_name,
                    "category": category,
                    "on_hand_quantity": on_hand,
                    "occupied_volume_m3": occupied_vol,
                })

            current_data_complete = (
                has_valid_capacity and not missing_stocked_volume
            )

            # Evaluate incoming shipments defensively
            incoming_units = 0
            raw_incoming_volume = 0.0
            incoming_volume_complete = True

            for shipment in shipments_by_wh.get(warehouse_id, []):
                po_status = (
                    str(shipment.get("status", "")).strip().lower()
                )
                if po_status not in VALID_OPEN_PO_STATUSES:
                    continue

                arrival_date = shipment.get("expected_arrival_date")
                if (
                    analysis_as_of_date is not None
                    and (
                        arrival_date is None
                        or arrival_date < analysis_as_of_date
                    )
                ):
                    continue

                ordered_qty = shipment["ordered_quantity"]
                received_qty = shipment.get("received_quantity") or 0
                outstanding_qty = ordered_qty - received_qty

                # Reject negative or zero outstanding quantities
                if outstanding_qty <= 0:
                    continue

                incoming_units += outstanding_qty

                product = product_map.get(shipment["product_id"])
                raw_vol = (
                    product.get("volume_m3")
                    if product is not None
                    else None
                )
                if raw_vol is None or float(raw_vol) <= 0:
                    incoming_volume_complete = False
                else:
                    raw_incoming_volume += outstanding_qty * float(raw_vol)

            projected_data_complete = (
                current_data_complete and incoming_volume_complete
            )

            # Determine insufficient_data_reason
            if not has_valid_capacity:
                insufficient_data_reason = "missing_or_invalid_capacity"
            elif missing_stocked_volume:
                insufficient_data_reason = "missing_product_volume"
            elif not incoming_volume_complete:
                insufficient_data_reason = (
                    "missing_incoming_product_volume"
                )
            else:
                insufficient_data_reason = None

            # Current occupancy metrics
            if current_data_complete:
                cap_float = float(raw_capacity)
                used_volume_m3 = round(raw_used_volume, 2)
                reserved_volume_m3 = round(raw_reserved_volume, 2)
                available_capacity_m3 = round(
                    max(cap_float - raw_used_volume, 0.0), 2
                )
                overflow_volume_m3 = round(
                    max(raw_used_volume - cap_float, 0.0), 2
                )
                raw_current_util = (raw_used_volume / cap_float) * 100.0
                current_utilization_pct = round(raw_current_util, 2)
                status = self._classify_utilization(
                    utilization_pct=raw_current_util,
                    underutilized_threshold_pct=underutilized_threshold_pct,
                    warning_utilization_pct=warning_utilization_pct,
                    high_utilization_pct=high_utilization_pct,
                    critical_utilization_pct=critical_utilization_pct,
                )

                # Top space consumers & category breakdown (zero-volume safe)
                sku_volumes.sort(
                    key=lambda item: (
                        -item["occupied_volume_m3"],
                        item["product_id"],
                    )
                )
                top_space_consumers = []
                for item in sku_volumes[:top_space_consumers_limit]:
                    share_pct = (
                        round(
                            (item["occupied_volume_m3"] / raw_used_volume)
                            * 100.0,
                            2,
                        )
                        if raw_used_volume > 0
                        else 0.0
                    )
                    top_space_consumers.append({
                        "product_id": item["product_id"],
                        "product_name": item["product_name"],
                        "category": item["category"],
                        "on_hand_quantity": item["on_hand_quantity"],
                        "occupied_volume_m3": round(
                            item["occupied_volume_m3"], 2
                        ),
                        "share_of_used_volume_pct": share_pct,
                    })

                category_volume_breakdown = {
                    cat: {
                        "occupied_volume_m3": round(vol, 2),
                        "share_of_used_volume_pct": (
                            round((vol / raw_used_volume) * 100.0, 2)
                            if raw_used_volume > 0
                            else 0.0
                        ),
                    }
                    for cat, vol in sorted(
                        category_volumes.items(),
                        key=lambda kv: (-kv[1], kv[0]),
                    )
                }

                raw_total_used += raw_used_volume
            else:
                used_volume_m3 = None
                reserved_volume_m3 = None
                available_capacity_m3 = None
                overflow_volume_m3 = None
                current_utilization_pct = None
                status = "insufficient_data"
                top_space_consumers = []
                category_volume_breakdown = {}

            if has_valid_capacity:
                raw_total_capacity += float(raw_capacity)

            # Incoming & projected occupancy metrics
            if incoming_volume_complete:
                incoming_volume_m3 = round(raw_incoming_volume, 2)
                raw_total_incoming += raw_incoming_volume
            else:
                incoming_volume_m3 = None

            if projected_data_complete:
                cap_float = float(raw_capacity)
                raw_projected_used = raw_used_volume + raw_incoming_volume
                projected_used_volume_m3 = round(raw_projected_used, 2)
                projected_available_capacity_m3 = round(
                    max(cap_float - raw_projected_used, 0.0), 2
                )
                projected_overflow_volume_m3 = round(
                    max(raw_projected_used - cap_float, 0.0), 2
                )
                raw_projected_util = (
                    raw_projected_used / cap_float
                ) * 100.0
                projected_utilization_pct = round(raw_projected_util, 2)
                projected_status = self._classify_utilization(
                    utilization_pct=raw_projected_util,
                    underutilized_threshold_pct=underutilized_threshold_pct,
                    warning_utilization_pct=warning_utilization_pct,
                    high_utilization_pct=high_utilization_pct,
                    critical_utilization_pct=critical_utilization_pct,
                )
                incoming_breach_risk = (
                    SEVERITY_RANK[projected_status] > SEVERITY_RANK[status]
                    and projected_status in BREACH_TIERS
                )
                raw_total_projected += raw_projected_used
            else:
                projected_used_volume_m3 = None
                projected_available_capacity_m3 = None
                projected_overflow_volume_m3 = None
                projected_utilization_pct = None
                projected_status = "insufficient_data"
                incoming_breach_risk = None

            warehouse_results.append({
                "warehouse_id": warehouse_id,
                "warehouse_name": warehouse_name,
                "region": region,
                "as_of_date": warehouse_latest_snapshot_date,
                "storage_capacity_m3": storage_capacity_m3,
                "stocked_sku_count": stocked_sku_count,
                "total_on_hand_units": total_on_hand_units,
                "total_reserved_units": total_reserved_units,
                "used_volume_m3": used_volume_m3,
                "reserved_volume_m3": reserved_volume_m3,
                "available_capacity_m3": available_capacity_m3,
                "overflow_volume_m3": overflow_volume_m3,
                "current_utilization_pct": current_utilization_pct,
                "status": status,
                "incoming_units": incoming_units,
                "incoming_volume_m3": incoming_volume_m3,
                "projected_used_volume_m3": projected_used_volume_m3,
                "projected_available_capacity_m3": (
                    projected_available_capacity_m3
                ),
                "projected_overflow_volume_m3": (
                    projected_overflow_volume_m3
                ),
                "projected_utilization_pct": projected_utilization_pct,
                "projected_status": projected_status,
                "incoming_breach_risk": incoming_breach_risk,
                "current_data_complete": current_data_complete,
                "incoming_volume_complete": incoming_volume_complete,
                "projected_data_complete": projected_data_complete,
                "insufficient_data_reason": insufficient_data_reason,
                "top_space_consumers": top_space_consumers,
                "category_volume_breakdown": category_volume_breakdown,
            })

        return self._build_payload(
            warehouse_results=warehouse_results,
            analysis_as_of_date=analysis_as_of_date,
            distinct_snapshot_dates=distinct_snapshot_dates,
            snapshot_dates_consistent=snapshot_dates_consistent,
            raw_total_capacity=raw_total_capacity,
            raw_total_used=raw_total_used,
            raw_total_incoming=raw_total_incoming,
            raw_total_projected=raw_total_projected,
        )

    def _classify_utilization(
        self,
        utilization_pct: float,
        underutilized_threshold_pct: float,
        warning_utilization_pct: float,
        high_utilization_pct: float,
        critical_utilization_pct: float,
    ) -> str:
        if utilization_pct > 100.0:
            return "over_capacity"
        if utilization_pct >= critical_utilization_pct:
            return "critical"
        if utilization_pct >= high_utilization_pct:
            return "high"
        if utilization_pct >= warning_utilization_pct:
            return "medium"
        if utilization_pct < underutilized_threshold_pct:
            return "underutilized"
        return "optimal"

    def _build_payload(
        self,
        warehouse_results: list[dict],
        analysis_as_of_date,
        distinct_snapshot_dates: set,
        snapshot_dates_consistent: bool,
        raw_total_capacity: float,
        raw_total_used: float,
        raw_total_incoming: float,
        raw_total_projected: float,
    ) -> dict:
        status_counts = {
            "over_capacity": 0,
            "critical": 0,
            "high": 0,
            "medium": 0,
            "optimal": 0,
            "underutilized": 0,
            "insufficient_data": 0,
        }
        for row in warehouse_results:
            status_counts[row["status"]] += 1

        incomplete_capacity_warehouses = sum(
            1
            for row in warehouse_results
            if row["storage_capacity_m3"] is None
            or row["storage_capacity_m3"] <= 0
        )
        incomplete_current_warehouses = sum(
            1 for row in warehouse_results if not row["current_data_complete"]
        )
        incomplete_incoming_warehouses = sum(
            1
            for row in warehouse_results
            if not row["incoming_volume_complete"]
        )
        incomplete_projected_warehouses = sum(
            1
            for row in warehouse_results
            if not row["projected_data_complete"]
        )
        incoming_breach_warehouses = [
            row
            for row in warehouse_results
            if row["incoming_breach_risk"] is True
        ]

        has_warehouses = len(warehouse_results) > 0

        total_storage_capacity_m3 = (
            round(raw_total_capacity, 2)
            if has_warehouses and incomplete_capacity_warehouses == 0
            else None
        )
        total_used_volume_m3 = (
            round(raw_total_used, 2)
            if has_warehouses and incomplete_current_warehouses == 0
            else None
        )
        network_utilization_pct = (
            round((raw_total_used / raw_total_capacity) * 100.0, 2)
            if (
                total_storage_capacity_m3 is not None
                and raw_total_capacity > 0
                and total_used_volume_m3 is not None
            )
            else None
        )

        total_incoming_volume_m3 = (
            round(raw_total_incoming, 2)
            if has_warehouses and incomplete_incoming_warehouses == 0
            else None
        )
        total_projected_used_volume_m3 = (
            round(raw_total_projected, 2)
            if has_warehouses and incomplete_projected_warehouses == 0
            else None
        )
        network_projected_utilization_pct = (
            round((raw_total_projected / raw_total_capacity) * 100.0, 2)
            if (
                total_storage_capacity_m3 is not None
                and raw_total_capacity > 0
                and total_projected_used_volume_m3 is not None
            )
            else None
        )

        metrics = {
            "record_count": len(warehouse_results),
            "total_storage_capacity_m3": total_storage_capacity_m3,
            "total_used_volume_m3": total_used_volume_m3,
            "total_incoming_volume_m3": total_incoming_volume_m3,
            "total_projected_used_volume_m3": total_projected_used_volume_m3,
            "network_utilization_pct": network_utilization_pct,
            "network_projected_utilization_pct": (
                network_projected_utilization_pct
            ),
            "over_capacity_warehouses": status_counts["over_capacity"],
            "critical_warehouses": status_counts["critical"],
            "high_utilization_warehouses": status_counts["high"],
            "medium_utilization_warehouses": status_counts["medium"],
            "optimal_warehouses": status_counts["optimal"],
            "underutilized_warehouses": status_counts["underutilized"],
            "insufficient_data_warehouses": status_counts[
                "insufficient_data"
            ],
            "incoming_breach_warehouses": len(incoming_breach_warehouses),
            "incomplete_capacity_warehouses": incomplete_capacity_warehouses,
            "incomplete_current_warehouses": incomplete_current_warehouses,
            "incomplete_incoming_warehouses": incomplete_incoming_warehouses,
            "incomplete_projected_warehouses": (
                incomplete_projected_warehouses
            ),
        }

        findings = []
        risks = []
        recommendations = []

        constrained = [
            row
            for row in warehouse_results
            if row["status"] in {"over_capacity", "critical", "high"}
        ]
        if constrained:
            findings.append({
                "title": "Constrained Warehouse Capacity Detected",
                "description": (
                    f"{len(constrained)} warehouse(s) are currently at high, "
                    f"critical, or over-capacity utilization."
                ),
                "evidence": [
                    (
                        f"{r['warehouse_id']}: status={r['status']}, "
                        f"utilization={r['current_utilization_pct']}%, "
                        f"used={r['used_volume_m3']}/{r['storage_capacity_m3']} m3"
                    )
                    for r in constrained
                ],
            })
            risks.append(
                f"{len(constrained)} warehouse(s) face immediate physical "
                f"storage capacity constraints."
            )
            recommendations.append({
                "action": (
                    "Rebalance inventory or redirect incoming purchase orders "
                    "away from constrained warehouses."
                ),
                "reason": (
                    "High or over-capacity warehouses risk receiving delays "
                    "and overflow storage costs."
                ),
                "priority": "high",
            })

        if incoming_breach_warehouses:
            findings.append({
                "title": "Incoming Shipments Projected to Breach Capacity Threshold",
                "description": (
                    f"{len(incoming_breach_warehouses)} warehouse(s) are "
                    f"projected to cross into high, critical, or over-capacity "
                    f"utilization once open POs arrive."
                ),
                "evidence": [
                    (
                        f"{r['warehouse_id']}: current={r['current_utilization_pct']}% "
                        f"({r['status']}) -> projected={r['projected_utilization_pct']}% "
                        f"({r['projected_status']})"
                    )
                    for r in incoming_breach_warehouses
                ],
            })
            risks.append(
                f"{len(incoming_breach_warehouses)} warehouse(s) are "
                f"projected to breach capacity thresholds upon PO arrival."
            )
            recommendations.append({
                "action": (
                    "Review expected arrival schedules and warehouse "
                    "assignments for open purchase orders."
                ),
                "reason": (
                    "Pending and in-transit deliveries will push warehouse "
                    "utilization into a higher constraint tier."
                ),
                "priority": "high",
            })

        underutilized = [
            row
            for row in warehouse_results
            if row["status"] == "underutilized"
        ]
        if underutilized:
            findings.append({
                "title": "Underutilized Warehouse Capacity Available",
                "description": (
                    f"{len(underutilized)} warehouse(s) currently have low "
                    f"physical space utilization."
                ),
                "evidence": [
                    (
                        f"{r['warehouse_id']}: utilization={r['current_utilization_pct']}%, "
                        f"available_capacity={r['available_capacity_m3']} m3"
                    )
                    for r in underutilized
                ],
            })

        if incomplete_projected_warehouses > 0:
            findings.append({
                "title": "Incomplete Capacity or Product Volume Data",
                "description": (
                    f"{incomplete_projected_warehouses} warehouse(s) have "
                    f"incomplete current or incoming volume data."
                ),
                "evidence": [
                    (
                        f"{r['warehouse_id']}: reason={r['insufficient_data_reason']}, "
                        f"current_complete={r['current_data_complete']}, "
                        f"incoming_complete={r['incoming_volume_complete']}"
                    )
                    for r in warehouse_results
                    if not r["projected_data_complete"]
                ],
            })
            recommendations.append({
                "action": (
                    "Populate missing warehouse storage capacities or product "
                    "unit volumes."
                ),
                "reason": (
                    "Incomplete volume or capacity metadata prevents complete "
                    "warehouse and network utilization reporting."
                ),
                "priority": "medium",
            })

        assumptions = [
            (
                "Physical warehouse occupancy is calculated from "
                "SUM(on_hand_quantity * product.volume_m3) because reserved "
                "stock still physically occupies warehouse space. "
                "reserved_volume_m3 is reported separately as informational."
            ),
            (
                "Projected occupancy includes only open pending and in_transit "
                "purchase orders with positive outstanding quantity and "
                "expected_arrival_date on or after the analysis as_of_date."
            ),
            (
                "Network utilization is volume-weighted "
                "(SUM(used_volume_m3) / SUM(storage_capacity_m3) * 100) and "
                "is withheld (None) whenever any warehouse has incomplete "
                "capacity or volume data."
            ),
        ]

        if not snapshot_dates_consistent and distinct_snapshot_dates:
            min_d = min(distinct_snapshot_dates).isoformat()
            max_d = max(distinct_snapshot_dates).isoformat()
            assumptions.append(
                f"Latest snapshot dates differed across warehouses/SKUs "
                f"({min_d} to {max_d}); {max_d} was used as the unified "
                f"analysis_as_of_date for incoming shipment filtering while "
                f"each warehouse preserves its own latest snapshot date."
            )

        summary = (
            f"Warehouse capacity analysis completed successfully. "
            f"Analyzed {len(warehouse_results)} warehouses "
            f"({status_counts['over_capacity']} over_capacity, "
            f"{status_counts['critical']} critical, "
            f"{status_counts['high']} high, "
            f"{status_counts['medium']} medium, "
            f"{status_counts['optimal']} optimal, "
            f"{status_counts['underutilized']} underutilized, "
            f"{status_counts['insufficient_data']} insufficient_data)."
        )

        return {
            "record_count": len(warehouse_results),
            "as_of_date": analysis_as_of_date,
            "snapshot_dates_consistent": snapshot_dates_consistent,
            "warehouse_results": warehouse_results,
            "summary": summary,
            "metrics": metrics,
            "findings": findings,
            "risks": risks,
            "recommendations": recommendations,
            "assumptions": assumptions,
        }
