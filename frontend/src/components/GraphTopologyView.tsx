import { useState } from "react";
import { motion } from "framer-motion";
import { Check, Copy, GitGraph } from "lucide-react";
import { LANGGRAPH_NODES } from "../types";

interface GraphTopologyViewProps {
  mermaid: string;
  completedNodes: string[];
  activeNode: string | null;
}

export function GraphTopologyView({
  mermaid,
  completedNodes,
  activeNode,
}: GraphTopologyViewProps) {
  const [copied, setCopied] = useState(false);
  const completed = new Set(completedNodes);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(mermaid);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div className="surface-card dot-grid rounded-2xl p-6 min-w-0 overflow-hidden">
        <div className="flex items-center gap-2 mb-5">
          <GitGraph className="w-4 h-4 text-indigo-400" />
          <h3 className="text-sm font-bold">
            Live LangGraph Supervisor Topology
          </h3>
        </div>

        <div className="flex flex-col items-center gap-2">
          <div
            className="px-4 py-1.5 rounded-full text-[15px] font-mono-num border"
            style={{ borderColor: "var(--border-strong)", color: "var(--text-muted)" }}
          >
            __start__
          </div>

          {LANGGRAPH_NODES.map((node, idx) => {
            const done = completed.has(node.id);
            const active = activeNode === node.id;
            const conditional = [
              "understand_request",
              "plan_tasks",
              "route_tasks",
            ].includes(node.id);

            return (
              <div key={node.id} className="flex flex-col items-center w-full">
                <div
                  className="w-0.5 h-5"
                  style={{
                    backgroundColor: done ? "#10b981" : "var(--border-strong)",
                  }}
                />
                <motion.div
                  animate={active ? { scale: [1, 1.05, 1] } : { scale: 1 }}
                  transition={active ? { duration: 1.2, repeat: Infinity } : {}}
                  className={`w-full max-w-[320px] px-4 py-2.5 rounded-xl border flex items-center justify-between gap-2 text-xs font-semibold ${
                    done
                      ? "bg-emerald-500/12 border-emerald-500/40 text-emerald-400"
                      : active
                      ? "bg-indigo-500/20 border-indigo-400 text-indigo-300 agent-pulse"
                      : "surface-elevated"
                  }`}
                >
                  <span title={node.id} className="font-mono-num truncate min-w-0">
                    {node.id}
                  </span>
                  {conditional && (
                    <span
                      className="shrink-0 whitespace-nowrap text-[13.5px] uppercase px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-400"
                      title="Short-circuits to aggregate_response on failure"
                    >
                      cond
                    </span>
                  )}
                </motion.div>
                {idx === LANGGRAPH_NODES.length - 1 && (
                  <>
                    <div
                      className="w-0.5 h-5"
                      style={{
                        backgroundColor: done
                          ? "#10b981"
                          : "var(--border-strong)",
                      }}
                    />
                    <div
                      className="px-4 py-1.5 rounded-full text-[15px] font-mono-num border"
                      style={{
                        borderColor: "var(--border-strong)",
                        color: "var(--text-muted)",
                      }}
                    >
                      __end__
                    </div>
                  </>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <div className="surface-card rounded-2xl p-6 flex flex-col min-w-0 overflow-hidden">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-bold">Mermaid Definition</h3>
          <button
            onClick={handleCopy}
            className="text-xs font-semibold px-3 py-1.5 rounded-lg surface-elevated inline-flex items-center gap-1.5 hover:border-indigo-400/50 transition cursor-pointer"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-400" />
                Copied
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                Copy
              </>
            )}
          </button>
        </div>
        <pre
          className="flex-1 p-4 rounded-xl text-xs font-mono-num max-w-full overflow-auto surface-elevated leading-relaxed"
          style={{ color: "var(--text-secondary)" }}
        >
          {mermaid || "Loading Mermaid graph..."}
        </pre>
      </div>
    </div>
  );
}
