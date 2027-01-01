import { Fragment, useMemo } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  ArrowRight,
  BrainCircuit,
  Boxes,
  CheckCircle2,
  CircleDashed,
  Clock,
  DollarSign,
  GitBranch,
  Loader2,
  Megaphone,
  AlertTriangle,
  TrendingUp,
  XCircle,
} from "lucide-react";
import {
  LANGGRAPH_NODES,
  type MemoryContextData,
  type TaskItem,
} from "../types";

interface AgentExecutionCanvasProps {
  isRunning: boolean;
  completedNodes: string[];
  activeNode: string | null;
  tasks: TaskItem[];
  implementedAgents: string[];
  pendingComponents: string[];
  memoryContext?: MemoryContextData;
  onSelectMemoryWorkflow?: (requestId: string) => void;
}

const AGENT_META = [
  {
    name: "FinanceAgent",
    label: "Finance",
    subtitle: "P&L, Margins & Budgets",
    icon: DollarSign,
    color: "#10b981",
    bg: "rgba(16,185,129,0.12)",
  },
  {
    name: "MarketingAgent",
    label: "Marketing",
    subtitle: "ROAS, Channels & Spend",
    icon: Megaphone,
    color: "#8b5cf6",
    bg: "rgba(139,92,246,0.12)",
  },
  {
    name: "SalesAgent",
    label: "Sales",
    subtitle: "Revenue & Product Velocity",
    icon: TrendingUp,
    color: "#0ea5e9",
    bg: "rgba(14,165,233,0.12)",
  },
  {
    name: "InventoryAgent",
    label: "Inventory",
    subtitle: "Stock, Reorder & Capacity",
    icon: Boxes,
    color: "#f59e0b",
    bg: "rgba(245,158,11,0.12)",
  },
];

function computeDagLayers(tasks: TaskItem[]): TaskItem[][] {
  if (tasks.length === 0) return [];
  const byId = new Map(tasks.map((t) => [t.task_id, t]));
  const depthMemo = new Map<string, number>();

  const getDepth = (id: string, visiting = new Set<string>()): number => {
    if (depthMemo.has(id)) return depthMemo.get(id)!;
    if (visiting.has(id)) return 0;
    visiting.add(id);
    const task = byId.get(id);
    if (!task || !task.dependencies?.length) {
      depthMemo.set(id, 0);
      return 0;
    }
    const maxParent = Math.max(
      ...task.dependencies
        .filter((dep) => byId.has(dep))
        .map((dep) => getDepth(dep, visiting)),
      -1
    );
    const depth = maxParent + 1;
    depthMemo.set(id, depth);
    return depth;
  };

  const layers: TaskItem[][] = [];
  for (const task of tasks) {
    const d = getDepth(task.task_id);
    if (!layers[d]) layers[d] = [];
    layers[d].push(task);
  }
  return layers.filter(Boolean);
}

function StatusBadge({ status }: { status: TaskItem["status"] }) {
  switch (status) {
    case "running":
      return (
        <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-semibold px-2 py-0.5 rounded-full bg-indigo-500/20 text-indigo-400">
          <Loader2 className="w-2.5 h-2.5 animate-spin" />
          Running
        </span>
      );
    case "completed":
      return (
        <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-semibold px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-400">
          <CheckCircle2 className="w-2.5 h-2.5" />
          Completed
        </span>
      );
    case "partial":
      return (
        <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-semibold px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-400">
          <AlertTriangle className="w-2.5 h-2.5" />
          Partial
        </span>
      );
    case "failed":
    case "blocked":
      return (
        <span className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-semibold px-2 py-0.5 rounded-full bg-rose-500/15 text-rose-400">
          <XCircle className="w-2.5 h-2.5" />
          {status === "blocked" ? "Blocked" : "Failed"}
        </span>
      );
    default:
      return (
        <span
          className="shrink-0 whitespace-nowrap inline-flex items-center gap-1 text-[13.5px] font-semibold px-2 py-0.5 rounded-full surface-elevated"
          style={{ color: "var(--text-muted)" }}
        >
          <Clock className="w-2.5 h-2.5" />
          Pending
        </span>
      );
  }
}

export function AgentExecutionCanvas({
  isRunning,
  completedNodes,
  activeNode,
  tasks,
  implementedAgents,
  pendingComponents,
  memoryContext,
  onSelectMemoryWorkflow,
}: AgentExecutionCanvasProps) {
  const completedSet = useMemo(() => new Set(completedNodes), [completedNodes]);
  const implementedSet = useMemo(
    () => new Set(implementedAgents),
    [implementedAgents]
  );
  const dagLayers = useMemo(() => computeDagLayers(tasks), [tasks]);

  const getAgentState = (agentName: string) => {
    const agentTasks = tasks.filter((t) => t.assigned_agent === agentName);
    if (!implementedSet.has(agentName)) {
      return {
        label: pendingComponents.includes(agentName)
          ? "Requested • Pending Build"
          : "Pending Integration",
        status: "unimplemented" as const,
        currentCap: "",
        count: 0,
      };
    }
    if (agentTasks.length === 0) {
      return { label: "Standby", status: "idle" as const, currentCap: "", count: 0 };
    }
    const runningTask = agentTasks.find((t) => t.status === "running");
    if (runningTask) {
      return {
        label: "Executing",
        status: "running" as const,
        currentCap: runningTask.required_capability.replace(/_/g, " "),
        count: agentTasks.length,
      };
    }
    if (agentTasks.some((t) => t.status === "failed")) {
      return { label: "Failed", status: "failed" as const, currentCap: "", count: agentTasks.length };
    }
    if (agentTasks.some((t) => t.status === "partial")) {
      return { label: "Partial", status: "partial" as const, currentCap: "", count: agentTasks.length };
    }
    if (agentTasks.every((t) => t.status === "completed")) {
      return { label: "Completed", status: "completed" as const, currentCap: "", count: agentTasks.length };
    }
    return { label: "Queued", status: "queued" as const, currentCap: "", count: agentTasks.length };
  };

  return (
    <div className="space-y-5">
      {/* Memory Context Linked Banner */}
      <AnimatePresence>
        {memoryContext?.resolution_status === "resolved" &&
          memoryContext.selected_request_id && (
            <motion.div
              initial={{ opacity: 0, y: -8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              className="rounded-2xl p-4 border flex flex-wrap sm:flex-nowrap items-center justify-between gap-4"
              style={{
                backgroundColor: "rgba(16, 185, 129, 0.08)",
                borderColor: "rgba(16, 185, 129, 0.35)",
              }}
            >
              <div className="flex items-start gap-3 min-w-0">
                <div className="p-2 rounded-xl bg-emerald-500/20 text-emerald-400 shrink-0">
                  <BrainCircuit className="w-4 h-4" />
                </div>
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-emerald-400">
                    Linked to Historical Business Memory
                  </p>
                  <p
                    className="text-xs mt-0.5 break-words"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    {memoryContext.resolution_reason ||
                      `Resolved ${memoryContext.total_memories || 0} relevant memory record(s).`}
                  </p>
                </div>
              </div>
              {onSelectMemoryWorkflow && (
                <button
                  onClick={() =>
                    onSelectMemoryWorkflow(memoryContext.selected_request_id!)
                  }
                  className="shrink-0 whitespace-nowrap text-xs font-semibold px-3 py-1.5 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-400 transition cursor-pointer"
                >
                  Open Previous
                </button>
              )}
            </motion.div>
          )}
      </AnimatePresence>

      {/* LangGraph 8-Node Live Pipeline Stepper */}
      <div className="surface-card rounded-2xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider">
            <GitBranch className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
            LangGraph Supervisor Pipeline
          </div>
          {isRunning && (
            <span className="inline-flex items-center gap-1.5 text-[15px] font-medium text-indigo-400 whitespace-nowrap">
              <span className="w-2 h-2 rounded-full bg-indigo-400 animate-pulse" />
              Streaming live...
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
          {LANGGRAPH_NODES.map((node, i) => {
            const done = completedSet.has(node.id);
            const active = activeNode === node.id && isRunning;
            return (
              <div key={node.id} className="flex items-center gap-1.5 shrink-0">
                <motion.div
                  animate={active ? { scale: [1, 1.04, 1] } : { scale: 1 }}
                  transition={active ? { duration: 1.4, repeat: Infinity } : {}}
                  className={`whitespace-nowrap px-3 py-1.5 rounded-lg text-[15px] font-semibold flex items-center gap-1.5 border transition ${
                    done
                      ? "bg-emerald-500/12 border-emerald-500/35 text-emerald-400"
                      : active
                      ? "bg-indigo-500/20 border-indigo-400 text-indigo-300 agent-pulse"
                      : "surface-elevated"
                  }`}
                  style={
                    !done && !active ? { color: "var(--text-muted)" } : undefined
                  }
                >
                  {done ? (
                    <CheckCircle2 className="w-3 h-3" />
                  ) : active ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <CircleDashed className="w-3 h-3" />
                  )}
                  {node.label}
                </motion.div>
                {i < LANGGRAPH_NODES.length - 1 && (
                  <ArrowRight
                    className="w-3 h-3 shrink-0"
                    style={{
                      color: done ? "#10b981" : "var(--text-muted)",
                      opacity: done ? 0.9 : 0.4,
                    }}
                  />
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* 4 Department Agent Pods */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
        {AGENT_META.map((agent) => {
          const Icon = agent.icon;
          const st = getAgentState(agent.name);
          const isActive = st.status === "running";
          return (
            <motion.div
              key={agent.name}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              className={`surface-card rounded-2xl p-4 relative min-w-0 overflow-hidden transition ${
                isActive ? "agent-pulse" : ""
              }`}
              style={{
                borderColor: isActive
                  ? agent.color
                  : st.status === "completed"
                  ? `${agent.color}55`
                  : "var(--border-subtle)",
                opacity: st.status === "unimplemented" ? 0.6 : 1,
              }}
            >
              {isActive && (
                <motion.div
                  className="absolute inset-x-0 top-0 h-0.5"
                  style={{ backgroundColor: agent.color }}
                  animate={{ opacity: [0.3, 1, 0.3] }}
                  transition={{ duration: 1.2, repeat: Infinity }}
                />
              )}

              <div className="flex items-start justify-between gap-2 mb-3">
                <div
                  className="w-10 h-10 rounded-xl flex items-center justify-center shrink-0"
                  style={{ backgroundColor: agent.bg, color: agent.color }}
                >
                  <Icon className="w-5 h-5" />
                </div>
                <span
                  className="shrink-0 whitespace-nowrap text-[13.5px] font-semibold px-2 py-0.5 rounded-full"
                  style={{
                    backgroundColor:
                      st.status === "completed"
                        ? "rgba(16,185,129,0.14)"
                        : st.status === "running"
                        ? agent.bg
                        : st.status === "partial"
                        ? "rgba(245,158,11,0.14)"
                        : st.status === "failed"
                        ? "rgba(244,63,94,0.14)"
                        : "var(--bg-surface-elevated)",
                    color:
                      st.status === "completed"
                        ? "#10b981"
                        : st.status === "running"
                        ? agent.color
                        : st.status === "partial"
                        ? "#f59e0b"
                        : st.status === "failed"
                        ? "#f43f5e"
                        : "var(--text-muted)",
                  }}
                >
                  {st.status === "running" && (
                    <Loader2 className="w-2.5 h-2.5 inline mr-1 animate-spin" />
                  )}
                  {st.label}
                </span>
              </div>

              <h3 className="font-bold text-sm truncate">{agent.label} Agent</h3>
              <p
                title={st.currentCap || agent.subtitle}
                className="text-[15px] mt-0.5 truncate"
                style={{ color: "var(--text-muted)" }}
              >
                {st.currentCap || agent.subtitle}
              </p>

              {st.count > 0 && (
                <div
                  className="mt-3 pt-2.5 border-t flex items-center justify-between text-[15px]"
                  style={{ borderColor: "var(--border-subtle)" }}
                >
                  <span style={{ color: "var(--text-muted)" }}>Assigned</span>
                  <span className="font-mono-num font-semibold">
                    {st.count} task{st.count > 1 ? "s" : ""}
                  </span>
                </div>
              )}
            </motion.div>
          );
        })}
      </div>

      {/* Live Task Dependency DAG */}
      {dagLayers.length > 0 && (
        <div className="surface-card dot-grid rounded-2xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div className="min-w-0">
              <h3 className="text-sm font-bold flex items-center gap-2">
                Task Decomposition & Dependency DAG
              </h3>
              <p
                className="text-xs mt-0.5"
                style={{ color: "var(--text-muted)" }}
              >
                Tasks run in parallel within each stage and hand off context to
                dependent downstream agents.
              </p>
            </div>
            <span className="shrink-0 whitespace-nowrap text-xs font-mono-num px-2.5 py-1 rounded-lg surface-elevated">
              {dagLayers.length} stage{dagLayers.length > 1 ? "s" : ""} •{" "}
              {tasks.length} task{tasks.length > 1 ? "s" : ""}
            </span>
          </div>

          <div className="flex flex-col lg:flex-row items-stretch gap-4 overflow-x-auto pb-3">
            {dagLayers.map((layer, layerIdx) => (
              <Fragment key={layerIdx}>
                <div className="w-full lg:flex-1 lg:shrink-0 lg:basis-[340px] lg:min-w-[340px] min-w-0 space-y-3">
                  <div
                    className="text-[13.5px] font-semibold uppercase tracking-wider"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Stage {layerIdx + 1}
                  </div>
                  {layer.map((task) => {
                    const meta = AGENT_META.find(
                      (a) => a.name === task.assigned_agent
                    );
                    const color = meta?.color || "#6366f1";
                    return (
                      <motion.div
                        key={task.task_id}
                        initial={{ opacity: 0, scale: 0.96 }}
                        animate={{ opacity: 1, scale: 1 }}
                        className="rounded-xl p-3.5 border surface-elevated relative min-w-0 overflow-hidden"
                        style={{
                          borderLeftWidth: "3px",
                          borderLeftColor: color,
                          borderColor:
                            task.status === "running"
                              ? color
                              : "var(--border-subtle)",
                        }}
                      >
                        <div className="flex items-start justify-between gap-2 mb-1.5 min-w-0">
                          <span
                            title={task.task_id}
                            className="font-mono-num text-[14.5px] font-bold min-w-0 flex-1 [overflow-wrap:anywhere] leading-snug"
                          >
                            {task.task_id}
                          </span>
                          <StatusBadge status={task.status} />
                        </div>
                        <div
                          className="text-xs font-semibold truncate"
                          style={{ color }}
                        >
                          {meta?.label || task.assigned_agent || "Unassigned"}
                        </div>
                        <p
                          title={task.required_capability}
                          className="text-[15px] font-mono-num mt-0.5 truncate"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          {task.required_capability}
                        </p>
                        <p
                          className="text-[15px] mt-1.5 line-clamp-2 break-words"
                          style={{ color: "var(--text-muted)" }}
                        >
                          {task.description}
                        </p>
                        {task.dependencies.length > 0 && (
                          <div
                            className="mt-2 pt-2 border-t flex items-center gap-1 flex-wrap min-w-0 text-[13.5px]"
                            style={{ borderColor: "var(--border-subtle)" }}
                          >
                            <span style={{ color: "var(--text-muted)" }}>
                              Depends on:
                            </span>
                            {task.dependencies.map((d) => (
                              <span
                                key={d}
                                title={d}
                                className="font-mono-num px-1.5 py-0.5 rounded bg-indigo-500/12 text-indigo-400 max-w-full [overflow-wrap:anywhere]"
                              >
                                {d}
                              </span>
                            ))}
                          </div>
                        )}
                      </motion.div>
                    );
                  })}
                </div>

                {layerIdx < dagLayers.length - 1 && (
                  <div className="hidden lg:flex items-center justify-center shrink-0 self-center">
                    <svg width="36" height="24" viewBox="0 0 36 24">
                      <line
                        x1="2"
                        y1="12"
                        x2="28"
                        y2="12"
                        stroke="#6366f1"
                        strokeWidth="2"
                        className="flow-line"
                      />
                      <polygon points="26,7 35,12 26,17" fill="#6366f1" />
                    </svg>
                  </div>
                )}
              </Fragment>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
