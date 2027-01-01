import { useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  BarChart3,
  Boxes,
  CheckCircle2,
  DollarSign,
  Lightbulb,
  Megaphone,
  ShieldAlert,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { DepartmentSummary, FinalResponseData } from "../types";

interface DepartmentInsightsProps {
  finalData: FinalResponseData | null;
  rawAgentResults?: Record<string, any>;
}

export function sanitizeDiagnosticText(text: string): string {
  const raw = String(text ?? "").trim();
  if (!raw) return "";

  let cleaned = raw
    .replace(/Execution failed on sql '[\s\S]*?':\s*/gi, "")
    .replace(/\[SQL:\s*[\s\S]*?\]/gi, "")
    .replace(/\[SQL:\s*[\s\S]*$/gi, "")
    .replace(/\[parameters:\s*[\s\S]*?\]/gi, "")
    .replace(/\(Background on this error at:[^)]*\)/gi, "")
    .replace(/(Tool execution failed:\s*){2,}/gi, "Tool execution failed: ")
    .replace(/\s+/g, " ")
    .trim();

  if (!cleaned) {
    return raw.length > 300 ? `${raw.slice(0, 297).trimEnd()}...` : raw;
  }
  return cleaned;
}

interface SalesChartSpec {
  kind: "line" | "bar";
  title: string;
  subtitle?: string;
  valueLabel: string;
  unit: "EGP" | "units";
  data: Array<{ name: string; value: number }>;
}

function extractSalesChart(
  rawAgentResults?: Record<string, any>
): SalesChartSpec | null {
  if (!rawAgentResults) return null;

  for (const val of Object.values(rawAgentResults)) {
    if (
      !val ||
      (val.agent_name !== "SalesAgent" && val.agent_name !== "sales_agent")
    ) {
      continue;
    }

    const res = val?.data?.result || val?.data;
    if (!res || typeof res !== "object") continue;

    if (Array.isArray(res.series) && res.series.length > 0) {
      const step = Math.max(1, Math.ceil(res.series.length / 31));
      const sampled = res.series.filter((_: any, i: number) => i % step === 0);
      return {
        kind: "line",
        title: "Sales Revenue Trend (EGP)",
        subtitle: res.direction ? `Direction: ${res.direction}` : undefined,
        valueLabel: "Net Revenue",
        unit: "EGP",
        data: sampled.map((r: any) => ({
          name: String(r.period || ""),
          value: Number(r.net_revenue ?? r.gross_revenue ?? 0),
        })),
      };
    }

    if (Array.isArray(res.highest_revenue) && res.highest_revenue.length > 0) {
      return {
        kind: "bar",
        title: "Top Products by Revenue (EGP)",
        valueLabel: "Net Revenue",
        unit: "EGP",
        data: res.highest_revenue.slice(0, 8).map((p: any) => ({
          name: String(p.product_name || p.product_id || "SKU"),
          value: Number(p.net_revenue ?? 0),
        })),
      };
    }

    if (
      Array.isArray(res.best_selling_by_quantity) &&
      res.best_selling_by_quantity.length > 0
    ) {
      return {
        kind: "bar",
        title: "Top Selling Products (Units)",
        valueLabel: "Units Sold",
        unit: "units",
        data: res.best_selling_by_quantity.slice(0, 8).map((p: any) => ({
          name: String(p.product_name || p.product_id || "SKU"),
          value: Number(p.total_quantity ?? 0),
        })),
      };
    }

    if (Array.isArray(res.by_category) && res.by_category.length > 0) {
      return {
        kind: "bar",
        title: "Sales Revenue by Category (EGP)",
        valueLabel: "Net Revenue",
        unit: "EGP",
        data: res.by_category.slice(0, 8).map((c: any) => ({
          name: String(c.category || "Category"),
          value: Number(c.net_revenue ?? 0),
        })),
      };
    }

    if (Array.isArray(res.by_day_of_week) && res.by_day_of_week.length > 0) {
      return {
        kind: "bar",
        title: "Sales Seasonality by Day (EGP)",
        valueLabel: "Net Revenue",
        unit: "EGP",
        data: res.by_day_of_week.map((d: any) => ({
          name: String(d.day_of_week || "").slice(0, 3),
          value: Number(d.net_revenue ?? 0),
        })),
      };
    }

    if (Array.isArray(res.segments) && res.segments.length > 0) {
      return {
        kind: "bar",
        title: "Revenue by Customer Segment (EGP)",
        valueLabel: "Net Revenue",
        unit: "EGP",
        data: res.segments.map((s: any) => ({
          name: String(s.customer_segment || s.segment || "Segment"),
          value: Number(s.net_revenue ?? 0),
        })),
      };
    }

    if (res.current_period && res.previous_period) {
      const prevRev = Number(res.previous_period.net_revenue ?? 0);
      const currRev = Number(res.current_period.net_revenue ?? 0);
      const growth = res.growth_rates_pct?.net_revenue_growth_pct;
      return {
        kind: "bar",
        title: "Sales Period Growth (EGP)",
        subtitle:
          growth !== undefined && growth !== null
            ? `Net revenue change: ${growth}%`
            : undefined,
        valueLabel: "Net Revenue",
        unit: "EGP",
        data: [
          { name: "Previous", value: prevRev },
          { name: "Current", value: currRev },
        ],
      };
    }

    if (Array.isArray(res.forecasts) && res.forecasts.length > 0) {
      return {
        kind: "bar",
        title: "Predicted Demand by Product (Units)",
        subtitle: res.forecast_period
          ? `Forecast period: ${res.forecast_period}`
          : undefined,
        valueLabel: "Predicted Demand",
        unit: "units",
        data: res.forecasts.slice(0, 8).map((f: any) => ({
          name: String(f.product_id || "SKU"),
          value: Number(f.predicted_demand ?? 0),
        })),
      };
    }

    if (res.gross_revenue !== undefined || res.net_revenue !== undefined) {
      const rows = [
        { name: "Gross Rev", value: Number(res.gross_revenue ?? 0) },
        { name: "Discounts", value: Number(res.total_discount ?? 0) },
        { name: "Net Rev", value: Number(res.net_revenue ?? 0) },
      ].filter((d) => d.value > 0);
      if (rows.length > 0) {
        const subParts: string[] = [];
        if (res.total_orders !== undefined) {
          subParts.push(`Orders: ${Number(res.total_orders).toLocaleString()}`);
        }
        if (res.avg_order_value !== undefined) {
          subParts.push(`AOV: ${Number(res.avg_order_value).toLocaleString()} EGP`);
        }
        return {
          kind: "bar",
          title: "Sales Revenue Breakdown (EGP)",
          subtitle: subParts.length > 0 ? subParts.join(" • ") : undefined,
          valueLabel: "Amount",
          unit: "EGP",
          data: rows,
        };
      }
    }
  }

  return null;
}

function fmtCurrency(val: number): string {
  if (Math.abs(val) >= 1_000_000) return `${(val / 1_000_000).toFixed(2)}M`;
  if (Math.abs(val) >= 1_000) return `${(val / 1_000).toFixed(1)}K`;
  return val.toFixed(0);
}

function extractMarketingChannels(
  dept: DepartmentSummary,
  rawAgentResults?: Record<string, any>
): Array<{ channel: string; roas: number; roi: number; spend: number; revenue: number }> {
  // Look inside raw agent_results first (has data.tool_calls), then metrics
  const candidates: any[] = [];
  if (rawAgentResults) {
    for (const val of Object.values(rawAgentResults)) {
      if (
        val &&
        val.agent_name === "MarketingAgent" &&
        (!dept.task_id || val.task_id === dept.task_id)
      ) {
        candidates.push(val);
      }
    }
  }
  candidates.push(dept);

  for (const cand of candidates) {
    const toolCalls = cand?.data?.tool_calls || [];
    for (const tc of toolCalls) {
      let parsed = tc?.result;
      if (typeof parsed === "string") {
        try {
          parsed = JSON.parse(parsed);
        } catch {
          continue;
        }
      }
      const rows = parsed?.data?.channels || parsed?.channels;
      if (Array.isArray(rows) && rows.length > 0 && rows[0]?.channel) {
        return rows.map((r: any) => ({
          channel: String(r.channel),
          roas: Number(r.roas ?? r.ROAS ?? 0),
          roi: Number(r.roi_pct ?? r.marketing_roi_pct ?? r.roi ?? 0),
          spend: Number(r.ad_spend ?? r.total_spend ?? r.spend ?? 0),
          revenue: Number(r.attributed_revenue ?? r.revenue ?? 0),
        }));
      }
    }
  }
  return [];
}

const PRIORITY_STYLES: Record<string, string> = {
  high: "bg-rose-500/15 text-rose-400 border-rose-500/25",
  medium: "bg-amber-500/15 text-amber-400 border-amber-500/25",
  low: "bg-emerald-500/15 text-emerald-400 border-emerald-500/25",
};

const CHART_PALETTE = ["#10b981", "#6366f1", "#8b5cf6", "#0ea5e9", "#f59e0b"];

export function DepartmentInsights({
  finalData,
  rawAgentResults,
}: DepartmentInsightsProps) {
  const summaries = finalData?.department_summaries || [];
  const [selectedIdx, setSelectedIdx] = useState(0);

  const active = summaries[selectedIdx] || summaries[0];

  const financePnl = useMemo(() => {
    for (const s of summaries) {
      if (s.agent_name === "FinanceAgent" && s.metrics?.pnl) {
        return s.metrics.pnl;
      }
    }
    return null;
  }, [summaries]);

  const financeCostBars = useMemo(() => {
    if (!financePnl) return [];
    return [
      { name: "Net Rev", value: Number(financePnl.total_revenue || 0) },
      { name: "COGS", value: Number(financePnl.total_cogs || 0) },
      { name: "Ops", value: Number(financePnl.total_operational_cost || 0) },
      { name: "Shipping", value: Number(financePnl.total_shipping_cost || 0) },
      { name: "Marketing", value: Number(financePnl.total_marketing_cost || 0) },
      { name: "Net Profit", value: Number(financePnl.net_profit || 0) },
    ].filter((d) => d.value > 0);
  }, [financePnl]);

  const marketingChannels = useMemo(() => {
    for (const s of summaries) {
      if (s.agent_name === "MarketingAgent") {
        const ch = extractMarketingChannels(s, rawAgentResults);
        if (ch.length > 0) return ch;
      }
    }
    return [];
  }, [summaries, rawAgentResults]);

  const inventoryWarehouses = useMemo(() => {
    const sources: any[] = [];
    if (rawAgentResults) {
      for (const val of Object.values(rawAgentResults)) {
        if (val && val.agent_name === "InventoryAgent") {
          sources.push(val);
        }
      }
    }
    for (const src of sources) {
      const rows =
        src?.data?.warehouse_results ||
        src?.data?.warehouse_capacity_summary ||
        [];
      if (Array.isArray(rows) && rows.length > 0) {
        return rows.map((w: any) => ({
          warehouse: String(w.warehouse_name || w.warehouse_id || "WH"),
          utilization: Number(
            w.current_utilization_pct ??
              w.utilization_pct ??
              w.capacity_utilization_pct ??
              0
          ),
        }));
      }
    }
    return [];
  }, [rawAgentResults]);

  const salesChart = useMemo(
    () => extractSalesChart(rawAgentResults),
    [rawAgentResults]
  );

  if (!finalData || summaries.length === 0) {
    if (finalData?.executive_summary) {
      return (
        <div className="surface-card rounded-2xl p-6 space-y-2">
          <div className="text-xs font-bold uppercase tracking-wider text-indigo-400">
            {finalData.overview || "BASEER Response"}
          </div>
          <p
            dir="auto"
            className="text-sm leading-relaxed whitespace-pre-line"
            style={{ color: "var(--text-primary)" }}
          >
            {finalData.executive_summary}
          </p>
        </div>
      );
    }
    return (
      <div className="surface-card rounded-2xl p-10 text-center">
        <BarChart3
          className="w-8 h-8 mx-auto mb-3 opacity-40"
          style={{ color: "var(--text-muted)" }}
        />
        <p className="font-semibold text-sm">No department insights yet</p>
        <p
          className="text-xs mt-1"
          style={{ color: "var(--text-muted)" }}
        >
          Run a decision request or select a stored workflow from BASEER Memory.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      {/* Top Executive KPI Ribbon (from Finance PnL when available) */}
      {financePnl && (
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
          {[
            {
              label: "Net Revenue",
              value: `${fmtCurrency(Number(financePnl.total_revenue || 0))} EGP`,
              sub: `Gross: ${fmtCurrency(Number(financePnl.gross_revenue || 0))}`,
              icon: DollarSign,
              accent: "#10b981",
            },
            {
              label: "Net Profit",
              value: `${fmtCurrency(Number(financePnl.net_profit || 0))} EGP`,
              sub: "After COGS, Ops & Ads",
              icon: TrendingUp,
              accent: "#6366f1",
            },
            {
              label: "Net Margin",
              value: `${Number(financePnl.net_margin_pct || 0).toFixed(2)}%`,
              sub: `Gross: ${Number(financePnl.gross_margin_pct || 0).toFixed(1)}%`,
              icon: BarChart3,
              accent: "#8b5cf6",
            },
            {
              label: "Total Expenses",
              value: `${fmtCurrency(Number(financePnl.total_expenses || 0))} EGP`,
              sub: `Discounts: ${Number(financePnl.discount_rate_pct || 0).toFixed(1)}%`,
              icon: AlertTriangle,
              accent: "#f59e0b",
            },
          ].map((kpi) => {
            const Icon = kpi.icon;
            return (
              <motion.div
                key={kpi.label}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                className="surface-card rounded-2xl p-4 min-w-0 overflow-hidden"
              >
                <div className="flex items-center justify-between gap-2 mb-2 min-w-0">
                  <span
                    className="text-xs font-medium truncate"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {kpi.label}
                  </span>
                  <div
                    className="p-1.5 rounded-lg shrink-0"
                    style={{ backgroundColor: `${kpi.accent}1f`, color: kpi.accent }}
                  >
                    <Icon className="w-3.5 h-3.5" />
                  </div>
                </div>
                <div
                  title={kpi.value}
                  className="text-xl font-bold font-mono-num tracking-tight truncate"
                >
                  {kpi.value}
                </div>
                <div
                  title={kpi.sub}
                  className="text-[15px] mt-1 font-mono-num truncate"
                  style={{ color: "var(--text-muted)" }}
                >
                  {kpi.sub}
                </div>
              </motion.div>
            );
          })}
        </div>
      )}

      {/* Side-by-Side Analytics Charts */}
      {(financeCostBars.length > 0 ||
        marketingChannels.length > 0 ||
        inventoryWarehouses.length > 0 ||
        salesChart !== null) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {financeCostBars.length > 0 && (
            <div className="surface-card rounded-2xl p-5 min-w-0 overflow-hidden">
              <div className="flex items-center gap-2 mb-4 min-w-0">
                <DollarSign className="w-4 h-4 text-emerald-400 shrink-0" />
                <h3 className="text-sm font-bold truncate">
                  Finance Revenue vs. Cost Structure (EGP)
                </h3>
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={financeCostBars}
                    margin={{ top: 8, right: 12, left: 4, bottom: 4 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                    <XAxis
                      dataKey="name"
                      tick={{ fill: "#94a3b8", fontSize: 12.5 }}
                      minTickGap={16}
                      interval="preserveStartEnd"
                    />
                    <YAxis
                      tickFormatter={fmtCurrency}
                      tick={{ fill: "#94a3b8", fontSize: 12.5 }}
                    />
                    <Tooltip
                      formatter={(val: number) => [
                        `${val.toLocaleString()} EGP`,
                        "Amount",
                      ]}
                      contentStyle={{
                        backgroundColor: "var(--bg-surface-elevated)",
                        border: "1px solid var(--border-strong)",
                        borderRadius: "12px",
                        fontSize: "14.5px",
                      }}
                    />
                    <Bar dataKey="value" radius={[8, 8, 0, 0]}>
                      {financeCostBars.map((_, idx) => (
                        <Cell
                          key={idx}
                          fill={CHART_PALETTE[idx % CHART_PALETTE.length]}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {marketingChannels.length > 0 && (
            <div className="surface-card rounded-2xl p-5 min-w-0 overflow-hidden">
              <div className="flex items-center gap-2 mb-4 min-w-0">
                <Megaphone className="w-4 h-4 text-violet-400 shrink-0" />
                <h3 className="text-sm font-bold truncate">
                  Marketing Channel ROAS Comparison
                </h3>
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={marketingChannels}
                    margin={{ top: 8, right: 12, left: 4, bottom: 4 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                    <XAxis
                      dataKey="channel"
                      tick={{ fill: "#94a3b8", fontSize: 12.5 }}
                      minTickGap={16}
                      interval="preserveStartEnd"
                    />
                    <YAxis tick={{ fill: "#94a3b8", fontSize: 12.5 }} />
                    <Tooltip
                      formatter={(val: number) => [`${val.toFixed(2)}x`, "ROAS"]}
                      contentStyle={{
                        backgroundColor: "var(--bg-surface-elevated)",
                        border: "1px solid var(--border-strong)",
                        borderRadius: "12px",
                        fontSize: "14.5px",
                      }}
                    />
                    <Bar dataKey="roas" radius={[8, 8, 0, 0]}>
                      {marketingChannels.map((_, idx) => (
                        <Cell
                          key={idx}
                          fill={CHART_PALETTE[(idx + 1) % CHART_PALETTE.length]}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
          {inventoryWarehouses.length > 0 && (
            <div className="surface-card rounded-2xl p-5 min-w-0 overflow-hidden">
              <div className="flex items-center gap-2 mb-4 min-w-0">
                <Boxes className="w-4 h-4 text-amber-400 shrink-0" />
                <h3 className="text-sm font-bold truncate">
                  Warehouse Capacity Utilization (%)
                </h3>
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={inventoryWarehouses}
                    margin={{ top: 8, right: 12, left: 4, bottom: 4 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                    <XAxis
                      dataKey="warehouse"
                      tick={{ fill: "#94a3b8", fontSize: 12.5 }}
                      minTickGap={16}
                      interval="preserveStartEnd"
                    />
                    <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 12.5 }} />
                    <Tooltip
                      formatter={(val: number) => [`${val.toFixed(1)}%`, "Utilization"]}
                      contentStyle={{
                        backgroundColor: "var(--bg-surface-elevated)",
                        border: "1px solid var(--border-strong)",
                        borderRadius: "12px",
                        fontSize: "14.5px",
                      }}
                    />
                    <Bar dataKey="utilization" radius={[8, 8, 0, 0]}>
                      {inventoryWarehouses.map((_, idx) => (
                        <Cell
                          key={idx}
                          fill={
                            _.utilization >= 85
                              ? "#f43f5e"
                              : _.utilization >= 70
                              ? "#f59e0b"
                              : "#10b981"
                          }
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {salesChart && (
            <div className="surface-card rounded-2xl p-5 min-w-0 overflow-hidden">
              <div className="flex items-center justify-between gap-2 mb-4 min-w-0">
                <div className="flex items-center gap-2 min-w-0">
                  <TrendingUp className="w-4 h-4 text-sky-400 shrink-0" />
                  <h3 className="text-sm font-bold truncate">
                    {salesChart.title}
                  </h3>
                </div>
                {salesChart.subtitle && (
                  <span
                    className="text-[13.5px] font-mono-num shrink-0 whitespace-nowrap"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {salesChart.subtitle}
                  </span>
                )}
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  {salesChart.kind === "line" ? (
                    <LineChart
                      data={salesChart.data}
                      margin={{ top: 8, right: 12, left: 4, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                      <XAxis
                        dataKey="name"
                        tick={{ fill: "#94a3b8", fontSize: 12.5 }}
                        minTickGap={16}
                        interval="preserveStartEnd"
                      />
                      <YAxis
                        tickFormatter={fmtCurrency}
                        tick={{ fill: "#94a3b8", fontSize: 12.5 }}
                      />
                      <Tooltip
                        formatter={(val: number) => [
                          `${val.toLocaleString()} ${salesChart.unit}`,
                          salesChart.valueLabel,
                        ]}
                        contentStyle={{
                          backgroundColor: "var(--bg-surface-elevated)",
                          border: "1px solid var(--border-strong)",
                          borderRadius: "12px",
                          fontSize: "14.5px",
                        }}
                      />
                      <Line
                        type="monotone"
                        dataKey="value"
                        stroke="#0ea5e9"
                        strokeWidth={3}
                        dot={{ r: 3, fill: "#0ea5e9" }}
                        activeDot={{ r: 5 }}
                      />
                    </LineChart>
                  ) : (
                    <BarChart
                      data={salesChart.data}
                      margin={{ top: 8, right: 12, left: 4, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                      <XAxis
                        dataKey="name"
                        tick={{ fill: "#94a3b8", fontSize: 12.5 }}
                        minTickGap={16}
                        interval="preserveStartEnd"
                      />
                      <YAxis
                        tickFormatter={fmtCurrency}
                        tick={{ fill: "#94a3b8", fontSize: 12.5 }}
                      />
                      <Tooltip
                        formatter={(val: number) => [
                          `${val.toLocaleString()} ${salesChart.unit}`,
                          salesChart.valueLabel,
                        ]}
                        contentStyle={{
                          backgroundColor: "var(--bg-surface-elevated)",
                          border: "1px solid var(--border-strong)",
                          borderRadius: "12px",
                          fontSize: "14.5px",
                        }}
                      />
                      <Bar dataKey="value" radius={[8, 8, 0, 0]}>
                        {salesChart.data.map((_, idx) => (
                          <Cell
                            key={idx}
                            fill={
                              idx === 0
                                ? "#0ea5e9"
                                : CHART_PALETTE[(idx + 2) % CHART_PALETTE.length]
                            }
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  )}
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Department Task Tabs + Details */}
      <div className="surface-card rounded-2xl overflow-hidden">
        <div
          className="px-4 py-3 border-b flex items-center gap-2 overflow-x-auto"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          {summaries.map((s, idx) => {
            const isSel = idx === selectedIdx;
            return (
              <button
                key={`${s.agent_name}-${s.task_id || idx}`}
                onClick={() => setSelectedIdx(idx)}
                className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold shrink-0 whitespace-nowrap transition cursor-pointer flex items-center gap-2 border ${
                  isSel
                    ? "bg-indigo-500/18 border-indigo-400/50 text-indigo-300"
                    : "border-transparent hover:bg-indigo-500/10"
                }`}
                style={!isSel ? { color: "var(--text-secondary)" } : undefined}
              >
                <CheckCircle2
                  className={`w-3.5 h-3.5 shrink-0 ${
                    s.status === "completed"
                      ? "text-emerald-400"
                      : s.status === "partial"
                      ? "text-amber-400"
                      : "text-rose-400"
                  }`}
                />
                {s.agent_name.replace("Agent", "")}
                {s.task_id && (
                  <span
                    title={s.task_id}
                    className="font-mono-num text-[13.5px] opacity-70 max-w-[240px] truncate"
                  >
                    {s.task_id}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {active && (
          <div className="p-5 space-y-5">
            <div>
              <div className="flex items-center gap-2 mb-1.5">
                <h4 className="font-bold text-sm">{active.agent_name}</h4>
                <span
                  className={`text-[13.5px] font-semibold uppercase px-2 py-0.5 rounded-full ${
                    active.status === "completed"
                      ? "bg-emerald-500/15 text-emerald-400"
                      : active.status === "partial"
                      ? "bg-amber-500/15 text-amber-400"
                      : "bg-rose-500/15 text-rose-400"
                  }`}
                >
                  {active.status}
                </span>
              </div>
              <p
                className="text-sm leading-relaxed"
                style={{ color: "var(--text-secondary)" }}
              >
                {active.summary}
              </p>
            </div>

            {active.findings?.length > 0 && (
              <div>
                <h5
                  className="text-xs font-semibold uppercase tracking-wider mb-2.5"
                  style={{ color: "var(--text-muted)" }}
                >
                  Key Findings
                </h5>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {active.findings.map((f, i) => (
                    <div key={i} className="surface-elevated rounded-xl p-3.5 min-w-0 overflow-hidden">
                      <div className="font-semibold text-xs mb-1 break-words">{f.title}</div>
                      <p
                        className="text-xs leading-relaxed break-words"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        {f.description}
                      </p>
                      {f.evidence?.length > 0 && (
                        <div className="flex flex-wrap gap-1.5 mt-2 min-w-0">
                          {f.evidence.slice(0, 4).map((ev, j) => (
                            <span
                              key={j}
                              className="text-[13.5px] font-mono-num px-2 py-0.5 rounded bg-indigo-500/10 text-indigo-300 max-w-full [overflow-wrap:anywhere]"
                            >
                              {ev}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {active.recommendations?.length > 0 && (
              <div>
                <h5
                  className="text-xs font-semibold uppercase tracking-wider mb-2.5 flex items-center gap-1.5"
                  style={{ color: "var(--text-muted)" }}
                >
                  <Lightbulb className="w-3.5 h-3.5 text-amber-400" />
                  Department Recommendations
                </h5>
                <div className="space-y-2">
                  {active.recommendations.map((rec, i) => (
                    <div
                      key={i}
                      className="surface-elevated rounded-xl p-3.5 flex items-start justify-between gap-3 overflow-hidden"
                    >
                      <div className="min-w-0 flex-1 break-words">
                        <p className="text-xs font-semibold">{rec.action}</p>
                        <p
                          className="text-xs mt-0.5"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          {rec.reason}
                        </p>
                      </div>
                      <span
                        className={`shrink-0 text-[13.5px] font-bold uppercase px-2 py-0.5 rounded-full border ${
                          PRIORITY_STYLES[rec.priority] || PRIORITY_STYLES.medium
                        }`}
                      >
                        {rec.priority}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {active.risks?.length > 0 && (
              <div>
                <h5
                  className="text-xs font-semibold uppercase tracking-wider mb-2.5 flex items-center gap-1.5"
                  style={{ color: "var(--text-muted)" }}
                >
                  <ShieldAlert className="w-3.5 h-3.5 text-rose-400" />
                  Detected Risks & Caveats
                </h5>
                <ul className="space-y-1.5">
                  {active.risks.map((risk, i) => (
                    <li
                      key={i}
                      className="text-xs px-3 py-2 rounded-lg border border-rose-500/20 bg-rose-500/5 break-words [overflow-wrap:anywhere]"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {sanitizeDiagnosticText(risk)}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
