import { useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Loader2,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Star,
  X,
  XCircle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { OptimizationOutput, Scenario } from "../types";

interface ScenarioDeckProps {
  optimization: OptimizationOutput | null;
  requestId?: string;
  existingDecision?: {
    scenario_id: string;
    decision: string;
    notes: string;
    decided_at: string;
  } | null;
  onDecisionSubmit: (
    scenarioId: string,
    decision: "approved" | "rejected" | "revision_requested",
    notes: string
  ) => Promise<void>;
  onReoptimize?: (constraints: {
    budget?: number;
    marketing_budget?: number;
    warehouse_capacity?: number;
    min_margin_pct?: number;
    min_revenue?: number;
  }) => Promise<void>;
  onEnablePreview: () => void;
}

function fmtCompact(num: number): string {
  if (Math.abs(num) >= 1_000_000) return `${(num / 1_000_000).toFixed(2)}M`;
  if (Math.abs(num) >= 1_000) return `${(num / 1_000).toFixed(0)}K`;
  return num.toFixed(0);
}

function prettyKey(key: string): string {
  return key
    .replace(/_pct$/g, " (%)")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function ScenarioDeck({
  optimization,
  requestId,
  existingDecision,
  onDecisionSubmit,
  onReoptimize,
  onEnablePreview,
}: ScenarioDeckProps) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [notes, setNotes] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [showRevisePanel, setShowRevisePanel] = useState(false);
  const [reviseTargetId, setReviseTargetId] = useState<string | null>(null);
  const [reoptimizing, setReoptimizing] = useState(false);
  const [reoptError, setReoptError] = useState<string | null>(null);
  const [budgetInput, setBudgetInput] = useState("");
  const [marketingBudgetInput, setMarketingBudgetInput] = useState("");
  const [warehouseCapInput, setWarehouseCapInput] = useState("");
  const [minMarginInput, setMinMarginInput] = useState("");
  const [minRevenueInput, setMinRevenueInput] = useState("");

  useEffect(() => {
    const cap = optimization?.evaluation?.budget_cap;
    const wh = optimization?.evaluation?.warehouse_capacity_m3;
    setBudgetInput(typeof cap === "number" && Number.isFinite(cap) ? String(Math.round(cap)) : "");
    setWarehouseCapInput(typeof wh === "number" && Number.isFinite(wh) ? String(Math.round(wh)) : "");
  }, [optimization?.evaluation?.budget_cap, optimization?.evaluation?.warehouse_capacity_m3]);

  const scenarios = optimization?.scenarios || [];
  const activeScenarioId =
    selectedId || optimization?.recommended_scenario_id || scenarios[0]?.scenario_id || null;

  const chartData = useMemo(
    () =>
      scenarios.map((s) => ({
        name: s.name.split(" ")[0],
        Profit: Number(s.metrics?.projected_profit ?? s.objective_value ?? 0),
        Budget: Number(s.metrics?.budget_used ?? 0),
        ROI: Number(s.metrics?.projected_roi_pct ?? 0),
      })),
    [scenarios]
  );

  if (!optimization || scenarios.length === 0) {
    return (
      <div className="surface-card rounded-2xl p-10 text-center max-w-2xl mx-auto">
        <div className="w-14 h-14 rounded-2xl mx-auto mb-4 bg-gradient-to-br from-indigo-500/20 to-violet-500/20 flex items-center justify-center">
          <Sparkles className="w-7 h-7 text-indigo-400" />
        </div>
        <h3 className="text-lg font-bold mb-2">
          Optimization Scenario Engine Pending
        </h3>
        <p
          className="text-sm leading-relaxed mb-6"
          style={{ color: "var(--text-secondary)" }}
        >
          Your OR solver module isn&apos;t connected yet, so real mathematical
          scenarios will appear here automatically once integrated. Want to
          preview the interactive Scenario Comparison & Approval Deck right now?
        </p>
        <button
          onClick={onEnablePreview}
          className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white font-semibold text-sm inline-flex items-center gap-2 shadow-lg shadow-indigo-500/20 cursor-pointer transition"
        >
          <Sparkles className="w-4 h-4" />
          Turn On Scenario Preview Mode
        </button>
      </div>
    );
  }

  const handleAction = async (
    scenario: Scenario,
    decision: "approved" | "rejected" | "revision_requested"
  ) => {
    setSubmitting(true);
    try {
      await onDecisionSubmit(scenario.scenario_id, decision, notes);
      setNotes("");
    } finally {
      setSubmitting(false);
    }
  };

  const parseOptNum = (raw: string): number | undefined => {
    const cleaned = raw.replace(/,/g, "").trim();
    if (!cleaned) return undefined;
    const n = Number(cleaned);
    return Number.isFinite(n) ? n : undefined;
  };

  const handleReoptimizeSubmit = async () => {
    if (!onReoptimize) return;
    setReoptError(null);
    setReoptimizing(true);
    try {
      await onReoptimize({
        budget: parseOptNum(budgetInput),
        marketing_budget: parseOptNum(marketingBudgetInput),
        warehouse_capacity: parseOptNum(warehouseCapInput),
        min_margin_pct: parseOptNum(minMarginInput),
        min_revenue: parseOptNum(minRevenueInput),
      });
    } catch (err) {
      setReoptError(err instanceof Error ? err.message : "Re-optimization failed");
    } finally {
      setReoptimizing(false);
    }
  };

  const isPreview = Boolean(optimization.evaluation?.preview_mode);
  const solverName =
    typeof optimization.evaluation?.solver === "string"
      ? optimization.evaluation.solver
      : null;

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="surface-card rounded-2xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <ShieldCheck className="w-5 h-5 text-emerald-400 shrink-0" />
            <h2 className="text-base font-bold">
              Optimization Scenarios & Executive Approval
            </h2>
            {isPreview ? (
              <span className="shrink-0 whitespace-nowrap text-[13.5px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-400 border border-amber-500/30">
                Simulated Preview
              </span>
            ) : solverName ? (
              <span className="shrink-0 whitespace-nowrap text-[13.5px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
                {solverName}
              </span>
            ) : null}
          </div>
          <p
            className="text-xs mt-1 max-w-2xl"
            style={{ color: "var(--text-secondary)" }}
          >
            {optimization.evaluation?.rationale ||
              "Compare feasible constraint-aware strategies before signing off on an executive decision."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {onReoptimize && (
            <button
              onClick={() => {
                setReviseTargetId(activeScenarioId);
                setShowRevisePanel((v) => !v);
              }}
              className="whitespace-nowrap px-3.5 py-2 rounded-xl text-xs font-semibold surface-elevated hover:border-indigo-400/60 inline-flex items-center gap-1.5 transition cursor-pointer"
            >
              <SlidersHorizontal className="w-3.5 h-3.5 text-indigo-400" />
              Adjust Constraints
            </button>
          )}
          {existingDecision && (
            <div className="shrink-0 px-4 py-2 rounded-xl bg-emerald-500/12 border border-emerald-500/35 flex items-center gap-2.5">
              <CheckCircle2 className="w-5 h-5 text-emerald-400" />
              <div>
                <div className="text-xs font-bold text-emerald-400 uppercase">
                  {existingDecision.decision.replace("_", " ")}
                </div>
                <div
                  className="text-[13.5px] font-mono-num"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {existingDecision.scenario_id}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Inline Constraint Adjustment & Re-Solve Panel */}
      {showRevisePanel && onReoptimize && (
        <div className="surface-card rounded-2xl p-5 border border-indigo-500/35 space-y-4 min-w-0 overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold flex items-center gap-2">
                <SlidersHorizontal className="w-4 h-4 text-indigo-400" />
                Revise Constraints & Re-Solve with Google OR-Tools
              </h3>
              <p className="text-xs mt-0.5" style={{ color: "var(--text-muted)" }}>
                Modify budget, capacity, margin, or revenue constraints to immediately recompute all 3 scenarios — or save a revision note to memory.
              </p>
            </div>
            <button
              onClick={() => setShowRevisePanel(false)}
              className="p-1.5 rounded-lg surface-elevated hover:border-indigo-400/50 cursor-pointer"
              title="Close panel"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            <label className="space-y-1 min-w-0">
              <span className="text-[13px] font-semibold block truncate" style={{ color: "var(--text-secondary)" }}>
                Total Budget (EGP)
              </span>
              <input
                type="number"
                value={budgetInput}
                onChange={(e) => setBudgetInput(e.target.value)}
                placeholder="e.g. 100000"
                className="w-full rounded-xl px-3 py-2 text-xs font-mono-num outline-none focus:ring-1 focus:ring-indigo-500 surface-elevated"
                style={{ color: "var(--text-primary)" }}
              />
            </label>
            <label className="space-y-1 min-w-0">
              <span className="text-[13px] font-semibold block truncate" style={{ color: "var(--text-secondary)" }}>
                Marketing Cap (EGP)
              </span>
              <input
                type="number"
                value={marketingBudgetInput}
                onChange={(e) => setMarketingBudgetInput(e.target.value)}
                placeholder="Optional"
                className="w-full rounded-xl px-3 py-2 text-xs font-mono-num outline-none focus:ring-1 focus:ring-indigo-500 surface-elevated"
                style={{ color: "var(--text-primary)" }}
              />
            </label>
            <label className="space-y-1 min-w-0">
              <span className="text-[13px] font-semibold block truncate" style={{ color: "var(--text-secondary)" }}>
                Warehouse Cap (m3)
              </span>
              <input
                type="number"
                value={warehouseCapInput}
                onChange={(e) => setWarehouseCapInput(e.target.value)}
                placeholder="e.g. 300"
                className="w-full rounded-xl px-3 py-2 text-xs font-mono-num outline-none focus:ring-1 focus:ring-indigo-500 surface-elevated"
                style={{ color: "var(--text-primary)" }}
              />
            </label>
            <label className="space-y-1 min-w-0">
              <span className="text-[13px] font-semibold block truncate" style={{ color: "var(--text-secondary)" }}>
                Min Margin (%)
              </span>
              <input
                type="number"
                value={minMarginInput}
                onChange={(e) => setMinMarginInput(e.target.value)}
                placeholder="e.g. 20"
                className="w-full rounded-xl px-3 py-2 text-xs font-mono-num outline-none focus:ring-1 focus:ring-indigo-500 surface-elevated"
                style={{ color: "var(--text-primary)" }}
              />
            </label>
            <label className="space-y-1 min-w-0">
              <span className="text-[13px] font-semibold block truncate" style={{ color: "var(--text-secondary)" }}>
                Min Revenue (EGP)
              </span>
              <input
                type="number"
                value={minRevenueInput}
                onChange={(e) => setMinRevenueInput(e.target.value)}
                placeholder="Optional"
                className="w-full rounded-xl px-3 py-2 text-xs font-mono-num outline-none focus:ring-1 focus:ring-indigo-500 surface-elevated"
                style={{ color: "var(--text-primary)" }}
              />
            </label>
          </div>

          {reoptError && (
            <div className="text-xs text-rose-400 bg-rose-500/10 border border-rose-500/25 rounded-lg px-3 py-2">
              {reoptError}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              disabled={reoptimizing}
              onClick={handleReoptimizeSubmit}
              className="whitespace-nowrap px-4 py-2 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 disabled:opacity-50 text-white text-xs font-bold inline-flex items-center gap-2 cursor-pointer transition"
            >
              {reoptimizing ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Sparkles className="w-3.5 h-3.5" />
              )}
              {reoptimizing ? "Solving..." : "Re-Solve with OR-Tools"}
            </button>
            <button
              disabled={submitting || !requestId || !(reviseTargetId || activeScenarioId)}
              onClick={() => {
                const target = scenarios.find(
                  (s) => s.scenario_id === (reviseTargetId || activeScenarioId)
                );
                if (target) handleAction(target, "revision_requested");
              }}
              className="whitespace-nowrap px-4 py-2 rounded-xl text-xs font-semibold surface-elevated hover:border-amber-400/60 disabled:opacity-40 transition cursor-pointer"
            >
              Save Revision Note
            </button>
          </div>
        </div>
      )}

      {/* Scenario Cards Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        {scenarios.map((scenario, idx) => {
          const isRecommended =
            scenario.scenario_id === optimization.recommended_scenario_id;
          const isSelected = scenario.scenario_id === activeScenarioId;
          const solverStatus =
            scenario.solver_status ||
            (scenario.feasible ? "feasible" : "infeasible");

          return (
            <motion.div
              key={scenario.scenario_id}
              initial={{ opacity: 0, y: 18 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: idx * 0.08 }}
              onClick={() => setSelectedId(scenario.scenario_id)}
              className="surface-card rounded-2xl p-5 flex flex-col cursor-pointer relative min-w-0 overflow-hidden transition"
              style={{
                borderColor: isRecommended
                  ? "#10b981"
                  : isSelected
                  ? "#6366f1"
                  : "var(--border-subtle)",
                boxShadow: isRecommended
                  ? "0 0 0 1px rgba(16,185,129,0.28), 0 18px 40px -16px rgba(16,185,129,0.35)"
                  : "var(--shadow-card)",
              }}
            >
              {isRecommended && (
                <div className="absolute top-0 inset-x-0 h-1 bg-gradient-to-r from-emerald-400 via-teal-400 to-indigo-500" />
              )}

              {/* Badges Row */}
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3 min-w-0">
                {isRecommended ? (
                  <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-bold uppercase tracking-wider px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-400 border border-emerald-500/35">
                    <Star className="w-3 h-3 fill-emerald-400" />
                    Recommended
                  </span>
                ) : (
                  <span
                    title={scenario.scenario_id}
                    className="min-w-0 truncate text-[13.5px] font-mono-num uppercase tracking-wider"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {scenario.scenario_id}
                  </span>
                )}

                {solverStatus === "optimal" ? (
                  <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-semibold px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-400">
                    <CheckCircle2 className="w-3 h-3" />
                    Optimal
                  </span>
                ) : solverStatus === "feasible" ? (
                  <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-semibold px-2 py-0.5 rounded-full bg-sky-500/15 text-sky-400">
                    <CheckCircle2 className="w-3 h-3" />
                    Feasible
                  </span>
                ) : solverStatus === "unbounded" ? (
                  <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-semibold px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-400">
                    <AlertTriangle className="w-3 h-3" />
                    Unbounded
                  </span>
                ) : (
                  <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-semibold px-2 py-0.5 rounded-full bg-rose-500/15 text-rose-400">
                    <XCircle className="w-3 h-3" />
                    {solverStatus === "error" ? "Error" : "Infeasible"}
                  </span>
                )}
              </div>

              <h3 className="text-base font-bold">{scenario.name}</h3>
              <p
                className="text-xs mt-1 leading-relaxed"
                style={{ color: "var(--text-secondary)" }}
              >
                {scenario.description}
              </p>

              {/* Headline Metric */}
              <div className="mt-4 p-3.5 rounded-xl surface-elevated flex flex-wrap items-end justify-between gap-2">
                <div className="min-w-0">
                  <div
                    className="text-[13.5px] uppercase tracking-wider font-semibold"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Projected Profit
                  </div>
                  <div className="text-xl font-extrabold font-mono-num mt-0.5 truncate">
                    {fmtCompact(
                      Number(
                        scenario.metrics?.projected_profit ??
                          scenario.objective_value ??
                          0
                      )
                    )}{" "}
                    <span className="text-xs font-medium opacity-70">EGP</span>
                  </div>
                </div>
                {scenario.metrics?.profit_uplift_pct !== undefined && (
                  <span className="shrink-0 whitespace-nowrap text-xs font-bold font-mono-num text-emerald-400 bg-emerald-500/12 px-2 py-0.5 rounded-lg">
                    +{scenario.metrics.profit_uplift_pct}%
                  </span>
                )}
              </div>

              {/* Secondary Metrics */}
              <div className="grid grid-cols-3 gap-2 mt-3 text-center">
                <div className="surface-elevated rounded-lg py-2 px-1 min-w-0 overflow-hidden">
                  <div
                    className="text-[13.5px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    ROI
                  </div>
                  <div className="text-xs font-bold font-mono-num truncate">
                    {scenario.metrics?.projected_roi_pct ?? "—"}%
                  </div>
                </div>
                <div className="surface-elevated rounded-lg py-2 px-1 min-w-0 overflow-hidden">
                  <div
                    className="text-[13.5px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Margin
                  </div>
                  <div className="text-xs font-bold font-mono-num truncate">
                    {scenario.metrics?.margin_pct ?? "—"}%
                  </div>
                </div>
                <div className="surface-elevated rounded-lg py-2 px-1 min-w-0 overflow-hidden">
                  <div
                    className="text-[13.5px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Risk
                  </div>
                  <div
                    className={`text-xs font-bold font-mono-num truncate ${
                      Number(scenario.metrics?.risk_score || 0) >= 60
                        ? "text-rose-400"
                        : Number(scenario.metrics?.risk_score || 0) >= 35
                        ? "text-amber-400"
                        : "text-emerald-400"
                    }`}
                  >
                    {scenario.metrics?.risk_score ?? "—"}/100
                  </div>
                </div>
              </div>

              {/* Decision Allocation Bars */}
              <div className="mt-4 space-y-2">
                <div
                  className="text-[13.5px] font-semibold uppercase tracking-wider"
                  style={{ color: "var(--text-muted)" }}
                >
                  Decision Variables
                </div>
                {(() => {
                  const decisionEntries = Object.entries(scenario.decisions || {}).slice(0, 6);
                  const maxDecisionVal = Math.max(
                    ...decisionEntries.map(([, v]) => {
                      const n = Number(v);
                      return Number.isFinite(n) && n > 0 ? n : 0;
                    }),
                    1
                  );
                  return decisionEntries.map(([key, val]) => {
                    const num = Number(val);
                    const pct = Number.isFinite(num)
                      ? num <= 0
                        ? 0
                        : Math.min(100, Math.max(6, (num / maxDecisionVal) * 100))
                      : 50;
                    const displayVal = Number.isFinite(num)
                      ? num.toLocaleString(undefined, { maximumFractionDigits: 2 })
                      : String(val);
                    return (
                      <div key={key}>
                        <div className="flex justify-between gap-2 min-w-0 text-[15px] mb-1">
                          <span
                            title={prettyKey(key)}
                            className="truncate min-w-0"
                            style={{ color: "var(--text-secondary)" }}
                          >
                            {prettyKey(key)}
                          </span>
                          <span className="font-mono-num font-semibold shrink-0">
                            {displayVal}
                          </span>
                        </div>
                        <div
                          className="h-1.5 rounded-full overflow-hidden"
                          style={{ backgroundColor: "var(--bg-surface-hover)" }}
                        >
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${pct}%` }}
                            transition={{ duration: 0.7, delay: idx * 0.1 }}
                            className="h-full rounded-full"
                            style={{
                              backgroundColor: isRecommended
                                ? "#10b981"
                                : scenario.feasible
                                ? "#6366f1"
                                : "#f43f5e",
                            }}
                          />
                        </div>
                      </div>
                    );
                  });
                })()}
              </div>

              {/* Constraint Verification Matrix */}
              <div className="mt-4 pt-3 border-t" style={{ borderColor: "var(--border-subtle)" }}>
                <div
                  className="text-[13.5px] font-semibold uppercase tracking-wider mb-2"
                  style={{ color: "var(--text-muted)" }}
                >
                  Constraints Check
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(scenario.constraint_results || {}).map(
                    ([cKey, ok]) => (
                      <span
                        key={cKey}
                        className={`inline-flex items-center gap-1 text-[13.5px] font-medium px-2 py-0.5 rounded-md max-w-full break-words ${
                          ok
                            ? "bg-emerald-500/12 text-emerald-400"
                            : "bg-rose-500/15 text-rose-400"
                        }`}
                      >
                        {ok ? (
                          <Check className="w-2.5 h-2.5" />
                        ) : (
                          <X className="w-2.5 h-2.5" />
                        )}
                        {prettyKey(cKey)}
                      </span>
                    )
                  )}
                </div>
              </div>

              {/* Infeasibility / Unbounded Warning */}
              {!scenario.feasible &&
                (scenario.infeasibility_reasons?.length > 0 ||
                  solverStatus === "unbounded") && (
                  <div className="mt-3 p-2.5 rounded-lg bg-rose-500/10 border border-rose-500/25 text-[15px] text-rose-300 space-y-1">
                    {scenario.infeasibility_reasons?.length > 0 ? (
                      scenario.infeasibility_reasons.map((reason, rIdx) => (
                        <div key={rIdx} className="flex items-start gap-1.5">
                          <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5" />
                          <span>{reason}</span>
                        </div>
                      ))
                    ) : (
                      <div className="flex items-start gap-1.5">
                        <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5" />
                        <span>
                          Model is unbounded — add upper/lower bounds or tighten business constraints.
                        </span>
                      </div>
                    )}
                  </div>
                )}

              {/* Actions */}
              <div className="mt-auto pt-4 flex flex-wrap items-center gap-2">
                <button
                  disabled={!scenario.feasible || submitting || !requestId}
                  onClick={(e) => {
                    e.stopPropagation();
                    handleAction(scenario, "approved");
                  }}
                  className={`flex-1 whitespace-nowrap py-2 rounded-xl text-xs font-bold transition ${
                    scenario.feasible && requestId
                      ? isRecommended
                        ? "bg-emerald-600 hover:bg-emerald-500 text-white cursor-pointer"
                        : "bg-indigo-600 hover:bg-indigo-500 text-white cursor-pointer"
                      : "bg-slate-600/30 text-slate-400 cursor-not-allowed"
                  }`}
                >
                  Approve Plan
                </button>
                <button
                  disabled={submitting || (!requestId && !onReoptimize)}
                  onClick={(e) => {
                    e.stopPropagation();
                    if (onReoptimize) {
                      setReviseTargetId(scenario.scenario_id);
                      setShowRevisePanel(true);
                    } else {
                      handleAction(scenario, "revision_requested");
                    }
                  }}
                  className="whitespace-nowrap px-3 py-2 rounded-xl text-xs font-semibold surface-elevated hover:border-amber-400/50 transition cursor-pointer"
                >
                  Revise
                </button>
              </div>
            </motion.div>
          );
        })}
      </div>

      {/* Trade-Off Chart + Manager Notes */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="surface-card rounded-2xl p-5 lg:col-span-2 min-w-0 overflow-hidden">
          <h3 className="text-sm font-bold mb-4">
            Profit vs. Budget Trade-Off Comparison
          </h3>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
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
                  tickFormatter={fmtCompact}
                  tick={{ fill: "#94a3b8", fontSize: 12.5 }}
                />
                <Tooltip
                  formatter={(v: number) => `${v.toLocaleString()} EGP`}
                  contentStyle={{
                    backgroundColor: "var(--bg-surface-elevated)",
                    border: "1px solid var(--border-strong)",
                    borderRadius: "12px",
                    fontSize: "14.5px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "14.5px" }} />
                <Bar dataKey="Profit" fill="#10b981" radius={[8, 8, 0, 0]} />
                <Bar dataKey="Budget" fill="#6366f1" radius={[8, 8, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="surface-card rounded-2xl p-5 flex flex-col min-w-0 overflow-hidden">
          <h3 className="text-sm font-bold mb-2">Executive Approval Notes</h3>
          <p
            className="text-xs mb-3"
            style={{ color: "var(--text-muted)" }}
          >
            Decisions are permanently recorded in Qdrant business memory for
            future audit & follow-up workflows.
          </p>
          <textarea
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            rows={4}
            placeholder="Add rationale, guardrails, or conditions for approving/revising..."
            className="w-full rounded-xl p-3 text-xs outline-none focus:ring-1 focus:ring-indigo-500 surface-elevated resize-none flex-1"
            style={{ color: "var(--text-primary)" }}
          />
        </div>
      </div>
    </div>
  );
}
