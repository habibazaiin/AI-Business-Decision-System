# BASEER (بصير) — AI Business Decision System (E-Commerce Inventory & Profit Optimization)

An AI-powered **Business Decision Support and Optimization System** designed for an e-commerce retail company. Instead of producing disconnected department reports, the system coordinates domain-specific agents, machine learning demand forecasting, and operations research (OR) optimization to generate actionable, constraint-aware business scenarios.

## Problem & Use Case

An online retail business managing warehouses, marketing campaigns, and order fulfillment often faces competing operational and financial pressures, such as:

- **Stockouts** on high-demand products leading to lost sales.
- **Overstock** tying up capital and warehouse capacity.
- **Inefficient marketing spend** with low return on ad spend (ROAS) or conversion.
- **Rising shipping and operational costs** impacting profit margins.

Given a business goal (e.g., increasing profit by a target percentage over a given period) and constraints (e.g., a fixed budget, warehouse capacity, and stock availability), the system analyzes department data, formulates an optimization problem, and compares actionable scenarios (such as marketing focus, inventory replenishment focus, or a balanced allocation).

## System Architecture & Workflow

1. **Supervisor / Orchestrator**: Parses natural-language business requests into structured goals, constraints, time periods, and required capabilities; plans tasks and dependencies; routes work via an agent registry; aggregates results; validates feasibility; and compiles the final decision report.
2. **Sales Agent**: Analyzes sales performance, revenue trends, seasonality, and product growth, and performs ML-based demand forecasting per product.
3. **Marketing Agent**: Evaluates campaign and channel performance, ROAS/ROI, conversion rates, and acquisition efficiency, and recommends budget allocation.
4. **Finance Agent**: Tracks revenue, product/shipping/marketing/operational costs, profit margins, budget utilization, and financial feasibility.
5. **Inventory / Operations Agent**: Monitors stock levels, stockout/overstock risks, reorder points, safety stock, lead times, replenishment needs, and warehouse capacity.
6. **Operations Research (OR) & Scenario Engine**: Models the objective function and constraints to produce and compare feasible decision scenarios.

## Data Layer & Connected Synthetic Dataset

Rather than forcing all department data into a single flat file, each department maintains its own dataset aligned through shared identifiers (such as `product_id`, `warehouse_id`, and `supplier_id`), standardized date formats (`YYYY-MM-DD`), and consistent financial/operational logic.

Because public e-commerce datasets rarely include all required inventory, marketing attribution, and financial cost fields with coherent cross-table relationships, this repository includes a synthetic connected data generator (`generate_data.py`) that produces aligned datasets under `data/raw/`:

- `data/raw/sales.csv` (`order_id`, `order_date`, `product_id`, `quantity`, `unit_price`, `discount`, `revenue`, `category`, `region`)
- `data/raw/marketing.csv` (`campaign_id`, `campaign_name`, `channel`, `campaign_date`, `ad_spend`, `impressions`, `clicks`, `conversions`, `attributed_revenue`)
- `data/raw/finance.csv` (`transaction_id`, `date`, `product_id`, `product_cost`, `shipping_cost`, `marketing_cost`, `operational_cost`, `discounts`, `revenue`, `budget`)
- `data/raw/inventory.csv` (`product_id`, `warehouse_id`, `stock_quantity`, `reorder_level`, `safety_stock`, `supplier_id`, `lead_time`, `unit_cost`, `storage_capacity`)

> Note: Raw CSV files can be generated locally by each team member so they stay out of version control if ignored in `.gitignore`.

## Project Structure

```text
AI-Business-Decision-System/
├── app/
│   ├── agents/
│   ├── contracts/
│   ├── core/
│   ├── data/
│   ├── ml/
│   ├── optimization/
│   ├── orchestration/
│   └── shared/
├── tests/
├── generate_data.py
├── pyproject.toml
├── requirements.txt
└── README.md
Setup & Data Generation
Install dependencies:


pip install -r requirements.txt
Generate the connected datasets:


python generate_data.py
This creates data/raw/ automatically if it does not exist and populates the four CSV files.