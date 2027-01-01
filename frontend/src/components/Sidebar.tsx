import { useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  CheckCircle2,
  Clock,
  Inbox,
  Plus,
  Search,
  AlertTriangle,
  XCircle,
  RefreshCw,
} from "lucide-react";
import { BaseerLogo } from "./BaseerLogo";
import type { HealthResponse, WorkflowHistoryItem } from "../types";

interface SidebarProps {
  health: HealthResponse | null;
  workflows: WorkflowHistoryItem[];
  activeWorkflowId: string | null;
  loadingHistory: boolean;
  onSelectWorkflow: (requestId: string) => void;
  onNewRequest: () => void;
  onRefreshHistory: () => void;
}

const DEPT_COLORS: Record<string, string> = {
  Finance: "bg-emerald-500",
  FinanceAgent: "bg-emerald-500",
  Marketing: "bg-violet-500",
  MarketingAgent: "bg-violet-500",
  Sales: "bg-sky-500",
  SalesAgent: "bg-sky-500",
  Inventory: "bg-amber-500",
  InventoryAgent: "bg-amber-500",
};

function formatDate(iso: string): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export function Sidebar({
  health,
  workflows,
  activeWorkflowId,
  loadingHistory,
  onSelectWorkflow,
  onNewRequest,
  onRefreshHistory,
}: SidebarProps) {
  const [search, setSearch] = useState("");

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return workflows;
    return workflows.filter(
      (w) =>
        w.user_query.toLowerCase().includes(q) ||
        w.objective.toLowerCase().includes(q) ||
        w.departments.some((d) => d.toLowerCase().includes(q))
    );
  }, [workflows, search]);

  const implemented = new Set(health?.implemented_agents || []);
  const agentChips = [
    { key: "FinanceAgent", label: "Finance", dot: "bg-emerald-500" },
    { key: "MarketingAgent", label: "Marketing", dot: "bg-violet-500" },
    { key: "SalesAgent", label: "Sales", dot: "bg-sky-500" },
    { key: "InventoryAgent", label: "Inventory", dot: "bg-amber-500" },
  ];

  return (
    <aside
      className="w-84 shrink-0 flex flex-col h-screen sticky top-0 border-r"
      style={{
        backgroundColor: "var(--bg-sidebar)",
        borderColor: "var(--border-subtle)",
      }}
    >
      {/* Brand */}
      <div
        className="px-5 py-5 border-b flex items-center gap-3"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <div className="w-11 h-11 rounded-xl bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center shrink-0">
          <BaseerLogo className="w-9 h-9" />
        </div>
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="font-bold tracking-tight text-base">BASEER</span>
            <span
              dir="rtl"
              className="shrink-0 whitespace-nowrap text-[15px] font-bold px-1.5 py-0.5 rounded bg-indigo-500/15 text-indigo-400"
              style={{ fontFamily: "'Cairo', sans-serif" }}
            >
              بصير
            </span>
          </div>
          <p
            className="text-xs truncate"
            style={{ color: "var(--text-muted)" }}
          >
            AI Business Decision System
          </p>
        </div>
      </div>

      {/* New Request CTA */}
      <div className="p-4 pb-3">
        <button
          onClick={onNewRequest}
          className="w-full py-2.5 px-4 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white font-semibold text-sm flex items-center justify-center gap-2 shadow-lg shadow-indigo-500/20 transition cursor-pointer"
        >
          <Plus className="w-4 h-4" />
          New Decision Request
        </button>
      </div>

      {/* Agent Readiness */}
      <div className="px-4 pb-3">
        <div
          className="text-[13.5px] font-semibold uppercase tracking-wider mb-2 px-1"
          style={{ color: "var(--text-muted)" }}
        >
          Department Agents
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          {agentChips.map((chip) => {
            const online = implemented.has(chip.key);
            return (
              <div
                key={chip.key}
                className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-xs surface-elevated min-w-0 overflow-hidden"
                style={{ opacity: online ? 1 : 0.55 }}
              >
                <span
                  className={`shrink-0 w-2 h-2 rounded-full ${
                    online ? chip.dot : "bg-slate-500"
                  }`}
                />
                <span className="font-medium truncate min-w-0">{chip.label}</span>
                {online ? (
                  <span className="ml-auto shrink-0 text-[13.5px] text-emerald-400 font-mono-num">
                    ON
                  </span>
                ) : (
                  <span
                    className="ml-auto shrink-0 text-[13.5px] font-mono-num"
                    style={{ color: "var(--text-muted)" }}
                  >
                    ...
                  </span>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Search + Memory Header */}
      <div
        className="px-4 pt-3 pb-2 border-t flex items-center justify-between"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <div
          className="flex items-center gap-1.5 text-[15px] font-semibold uppercase tracking-wider"
          style={{ color: "var(--text-muted)" }}
        >
          <Inbox className="w-3.5 h-3.5" />
          Decision Memory ({workflows.length})
        </div>
        <button
          onClick={onRefreshHistory}
          title="Refresh memory"
          className="p-1 rounded-md hover:bg-indigo-500/10 transition cursor-pointer"
          style={{ color: "var(--text-muted)" }}
        >
          <RefreshCw
            className={`w-3.5 h-3.5 ${loadingHistory ? "animate-spin" : ""}`}
          />
        </button>
      </div>

      <div className="px-4 pb-3">
        <div className="relative">
          <Search
            className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2"
            style={{ color: "var(--text-muted)" }}
          />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search past decisions..."
            className="w-full pl-8 pr-3 py-1.5 rounded-lg text-xs outline-none focus:ring-1 focus:ring-indigo-500 surface-elevated"
            style={{ color: "var(--text-primary)" }}
          />
        </div>
      </div>

      {/* History List */}
      <div className="flex-1 overflow-y-auto px-3 pb-4 space-y-1.5">
        {filtered.length === 0 ? (
          <div
            className="text-center text-xs py-10 px-4"
            style={{ color: "var(--text-muted)" }}
          >
            {loadingHistory
              ? "Loading Qdrant memory..."
              : "No stored decisions match your filter."}
          </div>
        ) : (
          filtered.map((item) => {
            const active = activeWorkflowId === item.request_id;
            return (
              <motion.button
                key={item.request_id}
                onClick={() => onSelectWorkflow(item.request_id)}
                className="w-full text-left p-3 rounded-xl transition cursor-pointer border min-w-0 overflow-hidden"
                style={{
                  backgroundColor: active
                    ? "rgba(99, 102, 241, 0.14)"
                    : "transparent",
                  borderColor: active
                    ? "rgba(99, 102, 241, 0.45)"
                    : "transparent",
                }}
              >
                <div className="flex items-start justify-between gap-2 mb-1 min-w-0">
                  <p className="min-w-0 flex-1 break-words text-xs font-semibold line-clamp-2 leading-snug">
                    {item.user_query || item.objective || item.request_id}
                  </p>
                  <span
                    className="text-[13.5px] shrink-0 whitespace-nowrap font-mono-num"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {formatDate(item.created_at)}
                  </span>
                </div>

                <div className="flex items-center justify-between gap-2 mt-2 min-w-0">
                  <div className="flex items-center gap-1 flex-wrap min-w-0">
                    {item.departments.slice(0, 4).map((d) => (
                      <span
                        key={d}
                        title={d}
                        className={`shrink-0 w-2 h-2 rounded-full ${
                          DEPT_COLORS[d] || "bg-slate-400"
                        }`}
                      />
                    ))}
                    <span
                      className="text-[13.5px] ml-1 whitespace-nowrap"
                      style={{ color: "var(--text-muted)" }}
                    >
                      {item.records_count} rec
                    </span>
                  </div>

                  {item.decision_status === "approved" ? (
                    <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-semibold px-1.5 py-0.5 rounded-full bg-emerald-500/15 text-emerald-400">
                      <CheckCircle2 className="w-2.5 h-2.5" />
                      Approved
                    </span>
                  ) : item.decision_status === "revision_requested" ? (
                    <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-semibold px-1.5 py-0.5 rounded-full bg-amber-500/15 text-amber-400">
                      <AlertTriangle className="w-2.5 h-2.5" />
                      Revision
                    </span>
                  ) : item.decision_status === "rejected" ? (
                    <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-semibold px-1.5 py-0.5 rounded-full bg-rose-500/15 text-rose-400">
                      <XCircle className="w-2.5 h-2.5" />
                      Rejected
                    </span>
                  ) : item.workflow_status === "partial" ? (
                    <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-medium px-1.5 py-0.5 rounded-full bg-amber-500/10 text-amber-400">
                      <Clock className="w-2.5 h-2.5" />
                      Partial
                    </span>
                  ) : (
                    <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-medium px-1.5 py-0.5 rounded-full bg-indigo-500/10 text-indigo-400">
                      {item.workflow_status}
                    </span>
                  )}
                </div>
              </motion.button>
            );
          })
        )}
      </div>
    </aside>
  );
}
