from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Define output directory for raw datasets inside the project
    project_root = Path(__file__).resolve().parent
    output_dir = project_root / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. Define master catalog for products, warehouses, regions, and channels
    products = [
        {"product_id": "PRD_001", "category": "Electronics", "base_price": 4500.0, "base_cost": 3100.0, "warehouse_id": "WH_01", "supplier_id": "SUP_01", "lead_time": 7, "demand_weight": 1.4},
        {"product_id": "PRD_002", "category": "Electronics", "base_price": 2200.0, "base_cost": 1450.0, "warehouse_id": "WH_01", "supplier_id": "SUP_02", "lead_time": 5, "demand_weight": 1.1},
        {"product_id": "PRD_003", "category": "Home & Kitchen", "base_price": 1600.0, "base_cost": 980.0, "warehouse_id": "WH_02", "supplier_id": "SUP_03", "lead_time": 10, "demand_weight": 0.9},
        {"product_id": "PRD_004", "category": "Home & Kitchen", "base_price": 950.0, "base_cost": 620.0, "warehouse_id": "WH_02", "supplier_id": "SUP_03", "lead_time": 6, "demand_weight": 1.25},
        {"product_id": "PRD_005", "category": "Fashion", "base_price": 850.0, "base_cost": 420.0, "warehouse_id": "WH_01", "supplier_id": "SUP_04", "lead_time": 8, "demand_weight": 1.3},
        {"product_id": "PRD_006", "category": "Fashion", "base_price": 1200.0, "base_cost": 780.0, "warehouse_id": "WH_02", "supplier_id": "SUP_04", "lead_time": 9, "demand_weight": 0.65},
        {"product_id": "PRD_007", "category": "Beauty & Care", "base_price": 650.0, "base_cost": 310.0, "warehouse_id": "WH_01", "supplier_id": "SUP_05", "lead_time": 4, "demand_weight": 1.5},
        {"product_id": "PRD_008", "category": "Sports & Fitness", "base_price": 1850.0, "base_cost": 1250.0, "warehouse_id": "WH_02", "supplier_id": "SUP_06", "lead_time": 12, "demand_weight": 0.75},
    ]
    products_df = pd.DataFrame(products)

    regions = ["Cairo", "Giza", "Alexandria", "Mansoura"]
    channels = ["Facebook", "Google", "Instagram", "Email"]
    dates = pd.date_range("2026-09-01", "2026-11-30", freq="D")

    # Monthly budget aligned with each period
    monthly_budgets = {
        "2026-09": 450000.0,
        "2026-10": 480000.0,
        "2026-11": 500000.0,
    }

    # 3. Generate sales dataset (sales.csv)
    sales_rows = []
    order_counter = 10001

    for dt in dates:
        date_str = dt.strftime("%Y-%m-%d")
        month_key = dt.strftime("%Y-%m")
        # Mild seasonality boost on weekends and month-end days
        season_factor = 1.20 if dt.dayofweek in (3, 4) else 1.0
        if dt.day >= 25:
            season_factor *= 1.15

        for _, prod in products_df.iterrows():
            expected_orders = rng.poisson(lam=1.8 * prod["demand_weight"] * season_factor)
            for _ in range(expected_orders):
                order_counter += 1
                qty = int(rng.integers(1, 5))
                unit_price = round(float(prod["base_price"] * rng.uniform(0.95, 1.05)), 2)
                discount_rate = float(rng.choice([0.0, 0.05, 0.10, 0.15], p=[0.5, 0.25, 0.15, 0.10]))
                gross_amount = qty * unit_price
                discount_amount = round(gross_amount * discount_rate, 2)
                net_revenue = round(gross_amount - discount_amount, 2)

                sales_rows.append({
                    "order_id": f"ORD_{order_counter}",
                    "order_date": date_str,
                    "product_id": prod["product_id"],
                    "quantity": qty,
                    "unit_price": unit_price,
                    "discount": discount_amount,
                    "revenue": net_revenue,
                    "category": prod["category"],
                    "region": str(rng.choice(regions)),
                    "_month": month_key,
                    "_unit_cost": float(prod["base_cost"]),
                })

    sales_full_df = pd.DataFrame(sales_rows)

    # 4. Generate marketing dataset (marketing.csv) aligned with dates, channels, and sales
    marketing_rows = []
    camp_counter = 201

    for dt in dates:
        date_str = dt.strftime("%Y-%m-%d")
        day_sales = sales_full_df[sales_full_df["order_date"] == date_str]["revenue"].sum()

        for ch in channels:
            camp_counter += 1
            if ch == "Facebook":
                spend = round(float(rng.uniform(2200, 4200)), 2)
                cpm, ctr, cvr = 95.0, 0.022, 0.045
            elif ch == "Google":
                spend = round(float(rng.uniform(2500, 4800)), 2)
                cpm, ctr, cvr = 120.0, 0.032, 0.055
            elif ch == "Instagram":
                spend = round(float(rng.uniform(1500, 3200)), 2)
                cpm, ctr, cvr = 85.0, 0.025, 0.038
            else:  # Email
                spend = round(float(rng.uniform(400, 900)), 2)
                cpm, ctr, cvr = 25.0, 0.045, 0.075

            impressions = int(max(500, (spend / cpm) * 1000 * rng.uniform(0.85, 1.15)))
            clicks = min(impressions, int(max(10, impressions * ctr * rng.uniform(0.8, 1.2))))
            conversions = min(clicks, int(max(1, clicks * cvr * rng.uniform(0.75, 1.25))))
            new_customers = min(conversions, int(round(conversions * rng.uniform(0.40, 0.85))))

            # Keep attributed revenue consistent with daily sales and ad spend
            roas_multiplier = rng.uniform(1.4, 4.2) if ch != "Instagram" else rng.uniform(0.9, 3.0)
            attributed_revenue = round(float(min(spend * roas_multiplier, max(spend * 0.8, day_sales * 0.35))), 2)

            # Estimate attributed profit using an approximate gross margin minus ad spend
            gross_margin = float(rng.uniform(0.32, 0.45))
            attributed_profit = round(float(attributed_revenue * gross_margin - spend), 2)

            marketing_rows.append({
                "campaign_id": f"CMP_{camp_counter}",
                "campaign_name": f"{ch}_{dt.strftime('%b')}_Campaign",
                "channel": ch,
                "campaign_date": date_str,
                "ad_spend": spend,
                "impressions": impressions,
                "clicks": clicks,
                "conversions": conversions,
                "attributed_revenue": attributed_revenue,
                "new_customers": new_customers,
                "attributed_profit": attributed_profit,
                "currency": "EGP",
            })

    marketing_df = pd.DataFrame(marketing_rows)

    # 5. Generate finance dataset (finance.csv) linked to products, dates, sales, and marketing
    finance_rows = []
    tx_counter = 50001

    # Aggregate daily ad spend to link as marketing_cost
    daily_mkt_spend = marketing_df.groupby("campaign_date")["ad_spend"].sum().to_dict()

    for dt in dates:
        date_str = dt.strftime("%Y-%m-%d")
        month_key = dt.strftime("%Y-%m")
        day_df = sales_full_df[sales_full_df["order_date"] == date_str]
        total_day_rev = float(day_df["revenue"].sum()) if len(day_df) > 0 else 1.0
        total_day_mkt = float(daily_mkt_spend.get(date_str, 0.0))

        for _, prod in products_df.iterrows():
            pid = prod["product_id"]
            p_sales = day_df[day_df["product_id"] == pid]
            qty_sold = int(p_sales["quantity"].sum()) if len(p_sales) > 0 else 0
            rev = float(p_sales["revenue"].sum()) if len(p_sales) > 0 else 0.0
            disc = float(p_sales["discount"].sum()) if len(p_sales) > 0 else 0.0

            product_cost = round(float(qty_sold * prod["base_cost"]), 2)
            # Shipping cost scales with units sold
            shipping_cost = round(float(qty_sold * rng.uniform(28.0, 55.0)), 2)
            # Allocate daily marketing spend proportionally to each product's revenue share
            rev_share = (rev / total_day_rev) if total_day_rev > 0 else (1.0 / len(products_df))
            marketing_cost = round(float(total_day_mkt * rev_share), 2)
            operational_cost = round(float(1200.0 / len(products_df) + qty_sold * 12.0), 2)

            tx_counter += 1
            finance_rows.append({
                "transaction_id": f"TXN_{tx_counter}",
                "date": date_str,
                "product_id": pid,
                "product_cost": product_cost,
                "shipping_cost": shipping_cost,
                "marketing_cost": marketing_cost,
                "operational_cost": operational_cost,
                "discounts": round(disc, 2),
                "revenue": round(rev, 2),
                "budget": monthly_budgets[month_key],
            })

    finance_df = pd.DataFrame(finance_rows)

    # 6. Generate inventory dataset (inventory.csv) linked to products, warehouses, and costs
    warehouse_capacities = {
        "WH_01": 4500,
        "WH_02": 4000,
    }

    # Estimate recent average daily demand (last 30 days) to model realistic stock levels
    recent_sales = sales_full_df[sales_full_df["order_date"] >= "2026-11-01"]
    avg_daily_demand = recent_sales.groupby("product_id")["quantity"].sum() / 30.0

    inventory_rows = []
    for idx, prod in products_df.iterrows():
        pid = prod["product_id"]
        wh_id = prod["warehouse_id"]
        lead_time = int(prod["lead_time"])
        daily_d = float(avg_daily_demand.get(pid, 2.0))

        safety_stock = int(max(15, round(daily_d * (lead_time * 0.5))))
        reorder_level = int(max(safety_stock + 20, round(daily_d * lead_time + safety_stock)))

        # Seed varied stock conditions: stockout risk, overstock risk, and normal levels
        if idx in (0, 6):  # Stockout risk
            stock_qty = int(max(5, round(reorder_level * 0.55)))
        elif idx in (5, 7):  # Overstock risk
            stock_qty = int(round(reorder_level * 2.8))
        else:
            stock_qty = int(round(reorder_level * rng.uniform(1.1, 1.7)))

        unit_cost = round(float(prod["base_cost"] * rng.uniform(0.98, 1.04)), 2)

        inventory_rows.append({
            "product_id": pid,
            "warehouse_id": wh_id,
            "stock_quantity": stock_qty,
            "reorder_level": reorder_level,
            "safety_stock": safety_stock,
            "supplier_id": prod["supplier_id"],
            "lead_time": lead_time,
            "unit_cost": unit_cost,
            "storage_capacity": warehouse_capacities[wh_id],
        })

    inventory_df = pd.DataFrame(inventory_rows)

    # Drop internal helper columns before saving sales.csv
    sales_df = sales_full_df.drop(columns=["_month", "_unit_cost"])

    # 7. Save all four CSV files
    sales_df.to_csv(output_dir / "sales.csv", index=False)
    marketing_df.to_csv(output_dir / "marketing.csv", index=False)
    finance_df.to_csv(output_dir / "finance.csv", index=False)
    inventory_df.to_csv(output_dir / "inventory.csv", index=False)

    print("Generated connected datasets in:", output_dir)
    print(f"- sales.csv: {len(sales_df)} rows")
    print(f"- marketing.csv: {len(marketing_df)} rows")
    print(f"- finance.csv: {len(finance_df)} rows")
    print(f"- inventory.csv: {len(inventory_df)} rows")


if __name__ == "__main__":
    main()