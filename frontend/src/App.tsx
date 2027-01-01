import { useCallback, useEffect, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  BarChart3,
  BrainCircuit,
  GitBranch,
  Moon,
  Send,
  Sparkles,
  Square,
  Sun,
} from "lucide-react";
import {
  fetchHealth,
  fetchMermaid,
  fetchWorkflowDetail,
  fetchWorkflows,
  reoptimizeWorkflow,
  streamWorkflow,
  submitDecision,
  type ReoptimizeConstraints,
} from "./api";
import { AgentExecutionCanvas } from "./components/AgentExecutionCanvas";
import {
  DepartmentInsights,
  sanitizeDiagnosticText,
} from "./components/DepartmentInsights";
import { GraphTopologyView } from "./components/GraphTopologyView";
import { ScenarioDeck } from "./components/ScenarioDeck";
import { Sidebar } from "./components/Sidebar";
import {
  LANGGRAPH_NODES,
  type FinalResponseData,
  type HealthResponse,
  type MemoryContextData,
  type OptimizationOutput,
  type TaskItem,
  type TaskLiveEvent,
  type ThemeMode,
  type WorkflowHistoryItem,
} from "./types";

type ActiveTab = "execution" | "insights" | "scenarios" | "graph";

const QUICK_PROMPTS = [
  {
    label: "Profit + Channels",
    text: "Analyze our Q3 2017 financial profit margin and compare marketing channel performance",
  },
  {
    label: "3-Step DAG Chain",
    text: "Analyze our Q3 2017 product profitability to identify our highest-margin products, then recommend a marketing budget allocation across channels, and finally assess the financial feasibility of increasing marketing spend by 20%",
  },
  {
    label: "Memory Follow-Up",
    text: "Continue from our previous finance analysis and check Q3 2017 departmental budget monitoring",
  },
  {
    label: "3-Agent: Finance + Marketing + Inventory",
    text: "Check our warehouse capacity and stockout risks, analyze Q3 2017 financial profitability, and compare marketing channel performance",
  },
  {
    label: "All 4 Agents: Full Company",
    text: "Analyze Q3 2017 financial profit margins, compare marketing channel ROAS, check warehouse capacity utilization, and analyze Q3 2017 sales revenue trend",
  },
];

export default function App() {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved =
      localStorage.getItem("baseer-theme") ||
      localStorage.getItem("baser-theme") ||
      localStorage.getItem("ai-inbox-theme");
    return saved === "light" ? "light" : "dark";
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("baseer-theme", theme);
  }, [theme]);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [mermaid, setMermaid] = useState("");
  const [workflows, setWorkflows] = useState<WorkflowHistoryItem[]>([]);
  const [loadingHistory, setLoadingHistory] = useState(false);

  const [query, setQuery] = useState("");
  const [useMemory, setUseMemory] = useState(true);
  const [previewScenarios, setPreviewScenarios] = useState(true);
  const [activeTab, setActiveTab] = useState<ActiveTab>("execution");

  const [isRunning, setIsRunning] = useState(false);
  const [activeRequestId, setActiveRequestId] = useState<string | null>(null);
  const [completedNodes, setCompletedNodes] = useState<string[]>([]);
  const [activeNode, setActiveNode] = useState<string | null>(null);
  const [tasks, setTasks] = useState<TaskItem[]>([]);
  const [memoryContext, setMemoryContext] = useState<MemoryContextData>({});
  const [pendingComponents, setPendingComponents] = useState<string[]>([]);
  const [errors, setErrors] = useState<string[]>([]);
  const [rawAgentResults, setRawAgentResults] = useState<Record<string, any>>({});
  const [finalData, setFinalData] = useState<FinalResponseData | null>(null);
  const [requestIntent, setRequestIntent] = useState<
    | "business_analysis"
    | "greeting_or_help"
    | "needs_clarification"
    | "out_of_scope"
    | "security_blocked"
    | "unsupported_action"
    | null
  >(null);
  const [complexityLevel, setComplexityLevel] = useState<
    "low" | "medium" | "high" | null
  >(null);
  const maxQueryChars = health?.context_window?.max_query_chars ?? 2000;
  const [optimization, setOptimization] = useState<OptimizationOutput | null>(null);
  const [existingDecision, setExistingDecision] = useState<{
    scenario_id: string;
    decision: string;
    notes: string;
    decided_at: string;
  } | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const showToast = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(null), 3200);
  };

  const refreshHistory = useCallback(async () => {
    setLoadingHistory(true);
    try {
      const list = await fetchWorkflows();
      setWorkflows(list);
    } catch {
      // ignore if backend starting up
    } finally {
      setLoadingHistory(false);
    }
  }, []);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => {});
    fetchMermaid().then(setMermaid).catch(() => {});
    refreshHistory();
  }, [refreshHistory]);

  const resetCanvas = () => {
    abortRef.current?.abort();
    setIsRunning(false);
    setActiveRequestId(null);
    setCompletedNodes([]);
    setActiveNode(null);
    setTasks([]);
    setMemoryContext({});
    setPendingComponents([]);
    setErrors([]);
    setRawAgentResults({});
    setFinalData(null);
    setRequestIntent(null);
    setComplexityLevel(null);
    setOptimization(null);
    setExistingDecision(null);
    setActiveTab("execution");
  };

  const handleSelectWorkflow = async (requestId: string) => {
    abortRef.current?.abort();
    setIsRunning(false);
    try {
      const detail = await fetchWorkflowDetail(requestId);
      setActiveRequestId(detail.request_id);
      setQuery(detail.user_query || "");
      setRawAgentResults(detail.department_results || {});
      setFinalData(detail.final_response_data || null);
      setRequestIntent(
        detail.request?.intent_type ||
          (detail.final_response_data?.workflow_status === "out_of_scope" ||
          detail.final_response_data?.workflow_status === "needs_clarification" ||
          detail.final_response_data?.workflow_status === "security_blocked" ||
          detail.final_response_data?.workflow_status === "unsupported_action"
            ? detail.final_response_data.workflow_status
            : null)
      );
      setComplexityLevel(
        detail.final_response_data?.complexity_level ||
          detail.request?.complexity_level ||
          null
      );
      setOptimization(
        detail.optimization ||
          detail.final_response_data?.optimization ||
          null
      );
      setPendingComponents(
        detail.final_response_data?.pending_components || []
      );
      setErrors(detail.final_response_data?.errors || []);
      setCompletedNodes(LANGGRAPH_NODES.map((n) => n.id));
      setActiveNode(null);

      // Reconstruct task list from department_results
      const reconstructed: TaskItem[] = Object.entries(
        detail.department_results || {}
      ).map(([tid, res]: [string, any]) => ({
        task_id: res?.task_id || tid,
        description: res?.summary || "",
        required_capability: res?.task_type || "department_analysis",
        assigned_agent: res?.agent_name || null,
        dependencies: [],
        status: res?.status || "completed",
      }));
      setTasks(reconstructed);
      setMemoryContext({});
      const latestDec =
        detail.decisions?.length > 0
          ? detail.decisions[detail.decisions.length - 1]
          : null;
      setExistingDecision(latestDec);
      setActiveTab("insights");
    } catch (err) {
      showToast(
        err instanceof Error ? err.message : "Could not load workflow detail"
      );
    }
  };

  const handleRunQuery = async (overrideQuery?: string) => {
    const q = (overrideQuery ?? query).trim();
    if (!q || isRunning) return;
    if (q.length > maxQueryChars) {
      showToast(
        `Query is too long (${q.length}/${maxQueryChars} chars). Please shorten it.`
      );
      return;
    }
    if (overrideQuery !== undefined) setQuery(overrideQuery);

    resetCanvas();
    setIsRunning(true);
    setActiveNode("resolve_memory");

    const controller = new AbortController();
    abortRef.current = controller;

    await streamWorkflow(
      { userQuery: q, useMemory, previewScenarios },
      {
        signal: controller.signal,
        onEvent: (eventType, payload) => {
          if (eventType === "node_completed") {
            const node = payload.node as string;
            const update = payload.update || {};
            if (payload.request_id) setActiveRequestId(payload.request_id);

            setCompletedNodes((prev) =>
              prev.includes(node) ? prev : [...prev, node]
            );
            const idx = LANGGRAPH_NODES.findIndex((n) => n.id === node);
            setActiveNode(
              idx >= 0 && idx < LANGGRAPH_NODES.length - 1
                ? LANGGRAPH_NODES[idx + 1].id
                : null
            );

            if (update.request?.intent_type)
              setRequestIntent(update.request.intent_type);
            if (update.request?.complexity_level)
              setComplexityLevel(update.request.complexity_level);
            if (update.memory_context) setMemoryContext(update.memory_context);
            if (update.execution_plan) setTasks(update.execution_plan);
            if (update.pending_components)
              setPendingComponents(update.pending_components);
            if (update.errors) setErrors(update.errors);
            if (update.agent_results) setRawAgentResults(update.agent_results);
            if (update.final_response_data) {
              setFinalData(update.final_response_data);
              if (update.final_response_data.complexity_level)
                setComplexityLevel(update.final_response_data.complexity_level);
            }
            if (update.optimization_results?.scenarios?.length)
              setOptimization(update.optimization_results);
          } else if (eventType === "task_event") {
            const te = payload as TaskLiveEvent;
            setTasks((prev) =>
              prev.map((t) => {
                if (t.task_id !== te.task_id) return t;
                if (te.event === "task_started")
                  return { ...t, status: "running" };
                if (te.event === "task_completed")
                  return {
                    ...t,
                    status: (te.status as TaskItem["status"]) || "completed",
                  };
                if (te.event === "task_failed")
                  return { ...t, status: "failed" };
                if (te.event === "task_blocked")
                  return { ...t, status: "blocked" };
                return t;
              })
            );
          } else if (eventType === "workflow_completed") {
            setIsRunning(false);
            setActiveNode(null);
            if (payload.request_id) setActiveRequestId(payload.request_id);
            if (payload.execution_plan) setTasks(payload.execution_plan);
            if (payload.request?.intent_type)
              setRequestIntent(payload.request.intent_type);
            if (payload.request?.complexity_level)
              setComplexityLevel(payload.request.complexity_level);
            if (payload.memory_context) setMemoryContext(payload.memory_context);
            if (payload.pending_components)
              setPendingComponents(payload.pending_components);
            if (payload.errors) setErrors(payload.errors);
            if (payload.agent_results) setRawAgentResults(payload.agent_results);
            if (payload.final_response_data) {
              setFinalData(payload.final_response_data);
              if (payload.final_response_data.complexity_level)
                setComplexityLevel(payload.final_response_data.complexity_level);
            }
            if (payload.optimization_results?.scenarios?.length) {
              setOptimization(payload.optimization_results);
            }
            refreshHistory();
            showToast("Decision workflow completed");
          } else if (eventType === "workflow_error") {
            setIsRunning(false);
            setActiveNode(null);
            setErrors((prev) => [...prev, payload.error || "Workflow failed"]);
          }
        },
        onError: (err) => {
          setIsRunning(false);
          setActiveNode(null);
          setErrors((prev) => [...prev, err.message]);
        },
      }
    );
  };

  const handleDecisionSubmit = async (
    scenarioId: string,
    decision: "approved" | "rejected" | "revision_requested",
    notes: string
  ) => {
    if (!activeRequestId) return;
    const res = await submitDecision({
      requestId: activeRequestId,
      scenarioId,
      decision,
      notes,
      userQuery: query,
      objective: finalData?.overview || "",
    });
    setExistingDecision(res.decision);
    refreshHistory();
    showToast(`Scenario ${scenarioId} marked as ${decision.replace("_", " ")}`);
  };

  const handleReoptimize = async (constraints: ReoptimizeConstraints) => {
    const res = await reoptimizeWorkflow({
      requestId: activeRequestId || "interactive-or",
      objective: finalData?.overview || query,
      agentResults: rawAgentResults,
      ...constraints,
    });
    setOptimization(res.optimization);
    showToast("Re-solved scenarios with Google OR-Tools!");
  };

  const tabs: Array<{ id: ActiveTab; label: string; icon: any; badge?: string }> = [
    {
      id: "execution",
      label: "Live Execution",
      icon: Activity,
      badge: tasks.length > 0 ? String(tasks.length) : undefined,
    },
    {
      id: "insights",
      label: "Department Insights",
      icon: BarChart3,
      badge: finalData?.department_summaries?.length
        ? String(finalData.department_summaries.length)
        : undefined,
    },
    {
      id: "scenarios",
      label: "Scenarios & Approval",
      icon: Sparkles,
      badge: optimization?.scenarios?.length
        ? String(optimization.scenarios.length)
        : undefined,
    },
    { id: "graph", label: "LangGraph", icon: GitBranch },
  ];

  return (
    <div className="min-h-screen flex overflow-x-clip">
      <Sidebar
        health={health}
        workflows={workflows}
        activeWorkflowId={activeRequestId}
        loadingHistory={loadingHistory}
        onSelectWorkflow={handleSelectWorkflow}
        onNewRequest={() => {
          resetCanvas();
          setQuery("");
        }}
        onRefreshHistory={refreshHistory}
      />

      <main className="flex-1 min-w-0 flex flex-col">
        {/* Top Command Header */}
        <header
          className="px-6 py-4 border-b flex flex-wrap items-center justify-between gap-4 gap-y-2 sticky top-0 z-20 backdrop-blur-md"
          style={{
            backgroundColor:
              theme === "dark"
                ? "rgba(7, 9, 15, 0.82)"
                : "rgba(244, 246, 251, 0.86)",
            borderColor: "var(--border-subtle)",
          }}
        >
          <div className="flex flex-wrap items-center gap-3 min-w-0">
            <div className="text-sm font-bold truncate">
              BASEER • Executive Decision Workspace
            </div>
            {finalData && (
              <span
                className={`shrink-0 whitespace-nowrap text-[13.5px] font-bold uppercase tracking-wider px-2.5 py-0.5 rounded-full ${
                  finalData.workflow_status === "completed"
                    ? "bg-emerald-500/15 text-emerald-400"
                    : finalData.workflow_status === "partial" ||
                      finalData.workflow_status === "needs_clarification" ||
                      finalData.workflow_status === "unsupported_action"
                    ? "bg-amber-500/15 text-amber-400"
                    : finalData.workflow_status === "out_of_scope"
                    ? "bg-sky-500/15 text-sky-400"
                    : "bg-rose-500/15 text-rose-400"
                }`}
              >
                {finalData.workflow_status.replace(/_/g, " ")}
              </span>
            )}
            {(finalData?.complexity_level || complexityLevel) &&
              finalData?.workflow_status !== "out_of_scope" &&
              finalData?.workflow_status !== "security_blocked" &&
              finalData?.workflow_status !== "unsupported_action" && (() => {
                const lvl = finalData?.complexity_level || complexityLevel;
                const badgeClass =
                  lvl === "high"
                    ? "bg-purple-500/15 text-purple-300"
                    : lvl === "medium"
                    ? "bg-indigo-500/15 text-indigo-300"
                    : "bg-slate-500/15 text-slate-300";
                return (
                  <span
                    className={`shrink-0 whitespace-nowrap text-[13.5px] font-bold uppercase tracking-wider px-2.5 py-0.5 rounded-full ${badgeClass}`}
                  >
                    {lvl} complexity
                  </span>
                );
              })()}
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {/* Memory Toggle */}
            <button
              onClick={() => setUseMemory((v) => !v)}
              className={`whitespace-nowrap px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 border transition cursor-pointer ${
                useMemory
                  ? "bg-emerald-500/12 border-emerald-500/35 text-emerald-400"
                  : "surface-elevated"
              }`}
              style={!useMemory ? { color: "var(--text-muted)" } : undefined}
            >
              <BrainCircuit className="w-3.5 h-3.5" />
              Memory
            </button>

            {/* Scenario Preview Toggle */}
            <button
              onClick={() => setPreviewScenarios((v) => !v)}
              className={`whitespace-nowrap px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 border transition cursor-pointer ${
                previewScenarios
                  ? "bg-violet-500/15 border-violet-500/40 text-violet-400"
                  : "surface-elevated"
              }`}
              style={
                !previewScenarios ? { color: "var(--text-muted)" } : undefined
              }
            >
              <Sparkles className="w-3.5 h-3.5" />
              Scenario Preview
            </button>

            {/* Dark / Light Toggle */}
            <button
              onClick={() =>
                setTheme((t) => (t === "dark" ? "light" : "dark"))
              }
              title="Toggle theme"
              className="p-2 rounded-lg surface-elevated hover:border-indigo-400/50 transition cursor-pointer"
            >
              {theme === "dark" ? (
                <Sun className="w-4 h-4 text-amber-400" />
              ) : (
                <Moon className="w-4 h-4 text-indigo-500" />
              )}
            </button>
          </div>
        </header>

        {/* Scrollable Content */}
        <div className="flex-1 px-6 py-6 max-w-7xl w-full mx-auto space-y-6">
          {/* Prompt Composer */}
          <div className="surface-card rounded-2xl p-4 sm:p-5">
            <div className="flex flex-col sm:flex-row gap-3">
              <div className="flex-1 flex flex-col gap-1">
                <textarea
                  rows={2}
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      handleRunQuery();
                    }
                  }}
                  placeholder="Ask a strategic business question across Finance, Marketing, Sales, or Inventory..."
                  className="w-full rounded-xl px-4 py-3 text-sm outline-none focus:ring-2 focus:ring-indigo-500/60 surface-elevated resize-none"
                  style={{ color: "var(--text-primary)" }}
                />
                <div className="flex justify-end px-1">
                  <span
                    className={`text-[13.5px] font-mono-num ${
                      query.trim().length > maxQueryChars ? "text-rose-400 font-semibold" : ""
                    }`}
                    style={
                      query.trim().length > maxQueryChars
                        ? undefined
                        : { color: "var(--text-muted)" }
                    }
                  >
                    {query.trim().length} / {maxQueryChars}
                  </span>
                </div>
              </div>
              {isRunning ? (
                <button
                  onClick={() => {
                    abortRef.current?.abort();
                    setIsRunning(false);
                    setActiveNode(null);
                  }}
                  className="sm:w-32 rounded-xl bg-rose-600 hover:bg-rose-500 text-white font-semibold text-sm flex items-center justify-center gap-2 transition cursor-pointer px-4 py-3"
                >
                  <Square className="w-4 h-4 fill-white" />
                  Stop
                </button>
              ) : (
                <button
                  onClick={() => handleRunQuery()}
                  disabled={!query.trim()}
                  className="sm:w-36 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 disabled:opacity-40 text-white font-semibold text-sm flex items-center justify-center gap-2 shadow-lg shadow-indigo-500/20 transition cursor-pointer px-4 py-3"
                >
                  <Send className="w-4 h-4" />
                  Analyze
                </button>
              )}
            </div>

            {/* Quick Example Chips */}
            <div className="flex flex-wrap items-center gap-2 mt-3">
              <span
                className="text-[15px] font-medium"
                style={{ color: "var(--text-muted)" }}
              >
                Try:
              </span>
              {QUICK_PROMPTS.map((qp) => (
                <button
                  key={qp.label}
                  onClick={() => handleRunQuery(qp.text)}
                  disabled={isRunning}
                  className="text-[15px] font-medium px-2.5 py-1 rounded-full surface-elevated hover:border-indigo-400/50 transition cursor-pointer disabled:opacity-40"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {qp.label}
                </button>
              ))}
            </div>
          </div>

          {/* Error Strip */}
          {errors.length > 0 && (
            <div className="rounded-xl p-3.5 border border-rose-500/30 bg-rose-500/10 text-xs text-rose-300 space-y-1 overflow-hidden">
              {errors.map((err, i) => (
                <div key={i} className="flex items-start gap-2 min-w-0">
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span className="min-w-0 break-words [overflow-wrap:anywhere]">{sanitizeDiagnosticText(err)}</span>
                </div>
              ))}
            </div>
          )}

          {/* Escalation Banner */}
          {finalData &&
            finalData.escalation_required &&
            finalData.workflow_status !== "out_of_scope" &&
            finalData.workflow_status !== "security_blocked" &&
            finalData.workflow_status !== "unsupported_action" &&
            finalData.workflow_status !== "needs_clarification" && (() => {
              const isRequired = finalData.escalation_level === "required";
              return (
                <motion.div
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="surface-card rounded-2xl p-4 border"
                  style={{
                    borderColor: isRequired
                      ? "rgba(244, 63, 94, 0.5)"
                      : "rgba(245, 158, 11, 0.5)",
                  }}
                >
                  <div className="flex items-start gap-3">
                    <AlertTriangle
                      className={`w-5 h-5 shrink-0 mt-0.5 ${
                        isRequired ? "text-rose-400" : "text-amber-400"
                      }`}
                    />
                    <div className="min-w-0 flex-1 space-y-1.5">
                      <div
                        className={`text-xs font-bold uppercase tracking-wider ${
                          isRequired ? "text-rose-400" : "text-amber-400"
                        }`}
                      >
                        {isRequired
                          ? "Human Escalation Required"
                          : "Advisory Review Recommended"}
                      </div>
                      <ul
                        className="list-disc pl-5 space-y-1 text-sm"
                        style={{ color: "var(--text-primary)" }}
                      >
                        {(finalData.escalation_reasons || []).map((reason, idx) => (
                          <li key={idx} className="break-words">{reason}</li>
                        ))}
                      </ul>
                    </div>
                  </div>
                </motion.div>
              );
            })()}

          {/* Direct Assistant / Guardrail Notice */}
          {finalData &&
            (finalData.workflow_status === "out_of_scope" ||
              finalData.workflow_status === "needs_clarification" ||
              finalData.workflow_status === "security_blocked" ||
              finalData.workflow_status === "unsupported_action" ||
              (requestIntent !== null &&
                requestIntent !== "business_analysis")) && (() => {
              const noticeMeta =
                requestIntent === "security_blocked" ||
                finalData.workflow_status === "security_blocked"
                  ? {
                      title: "Security Policy Notice",
                      border: "rgba(244, 63, 94, 0.45)",
                      badgeBg: "bg-rose-500/15 text-rose-400",
                      color: "#fb7185",
                    }
                  : requestIntent === "unsupported_action" ||
                    finalData.workflow_status === "unsupported_action"
                  ? {
                      title: "Read-Only System Notice",
                      border: "rgba(245, 158, 11, 0.45)",
                      badgeBg: "bg-amber-500/15 text-amber-400",
                      color: "#fbbf24",
                    }
                  : requestIntent === "needs_clarification" ||
                    finalData.workflow_status === "needs_clarification"
                  ? {
                      title: "Clarification Needed",
                      border: "rgba(245, 158, 11, 0.45)",
                      badgeBg: "bg-amber-500/15 text-amber-400",
                      color: "#fbbf24",
                    }
                  : requestIntent === "out_of_scope" ||
                    finalData.workflow_status === "out_of_scope"
                  ? {
                      title: "Outside BASEER's Domain",
                      border: "rgba(14, 165, 233, 0.45)",
                      badgeBg: "bg-sky-500/15 text-sky-400",
                      color: "#38bdf8",
                    }
                  : {
                      title: "BASEER Assistant",
                      border: "rgba(99, 102, 241, 0.45)",
                      badgeBg: "bg-indigo-500/15 text-indigo-400",
                      color: "#818cf8",
                    };
              return (
                <motion.div
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="surface-card rounded-2xl p-5 border"
                  style={{ borderColor: noticeMeta.border }}
                >
                  <div className="flex items-start gap-3">
                    <div
                      className={`p-2 rounded-xl shrink-0 ${noticeMeta.badgeBg}`}
                    >
                      <Sparkles className="w-5 h-5" />
                    </div>
                    <div className="min-w-0 flex-1 space-y-2.5">
                      <div
                        className="text-xs font-bold uppercase tracking-wider"
                        style={{ color: noticeMeta.color }}
                      >
                        {noticeMeta.title}
                      </div>
                      <p
                        dir="auto"
                        className="text-sm leading-relaxed whitespace-pre-line break-words"
                        style={{ color: "var(--text-primary)" }}
                      >
                        {finalData.executive_summary}
                      </p>
                      <div className="flex flex-wrap gap-2 pt-1">
                        {QUICK_PROMPTS.slice(0, 3).map((qp) => (
                          <button
                            key={qp.label}
                            onClick={() => handleRunQuery(qp.text)}
                            disabled={isRunning}
                            className="text-[13.5px] font-medium px-3 py-1.5 rounded-full surface-elevated hover:border-indigo-400/50 transition cursor-pointer disabled:opacity-40"
                            style={{ color: "var(--text-secondary)" }}
                          >
                            {qp.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                </motion.div>
              );
            })()}

          {/* View Switcher Tabs */}
          <div
            className="flex items-center gap-2 border-b overflow-x-auto"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`relative px-4 py-2.5 text-xs font-semibold flex items-center gap-2 shrink-0 whitespace-nowrap transition cursor-pointer ${
                    active ? "text-indigo-400" : ""
                  }`}
                  style={
                    !active ? { color: "var(--text-secondary)" } : undefined
                  }
                >
                  <Icon className="w-3.5 h-3.5" />
                  {tab.label}
                  {tab.badge && (
                    <span className="font-mono-num text-[13.5px] px-1.5 py-0.5 rounded-full bg-indigo-500/15 text-indigo-400">
                      {tab.badge}
                    </span>
                  )}
                  {active && (
                    <motion.div
                      layoutId="activeTabIndicator"
                      className="absolute inset-x-0 bottom-0 h-0.5 bg-indigo-500 rounded-full"
                    />
                  )}
                </button>
              );
            })}
          </div>

          {/* Tab Content */}
          <AnimatePresence mode="wait">
            <motion.div
              key={activeTab}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.18 }}
            >
              {activeTab === "execution" && (
                <AgentExecutionCanvas
                  isRunning={isRunning}
                  completedNodes={completedNodes}
                  activeNode={activeNode}
                  tasks={tasks}
                  implementedAgents={
                    health?.implemented_agents || [
                      "FinanceAgent",
                      "MarketingAgent",
                      "InventoryAgent",
                      "SalesAgent",
                    ]
                  }
                  pendingComponents={pendingComponents}
                  memoryContext={memoryContext}
                  onSelectMemoryWorkflow={handleSelectWorkflow}
                />
              )}

              {activeTab === "insights" && (
                <DepartmentInsights
                  finalData={finalData}
                  rawAgentResults={rawAgentResults}
                />
              )}

              {activeTab === "scenarios" && (
                <ScenarioDeck
                  optimization={optimization}
                  requestId={activeRequestId || undefined}
                  existingDecision={existingDecision}
                  onDecisionSubmit={handleDecisionSubmit}
                  onReoptimize={handleReoptimize}
                  onEnablePreview={() => {
                    setPreviewScenarios(true);
                    showToast(
                      "Scenario Preview enabled — run any query to see simulated scenarios!"
                    );
                  }}
                />
              )}

              {activeTab === "graph" && (
                <GraphTopologyView
                  mermaid={mermaid}
                  completedNodes={completedNodes}
                  activeNode={activeNode}
                />
              )}
            </motion.div>
          </AnimatePresence>
        </div>
      </main>

      {/* Toast */}
      <AnimatePresence>
        {toast && (
          <motion.div
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 12 }}
            className="fixed bottom-6 right-6 z-50 px-4 py-2.5 rounded-xl bg-indigo-600 text-white text-xs font-semibold shadow-2xl"
          >
            {toast}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
