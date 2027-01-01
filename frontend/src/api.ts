import type {
  HealthResponse,
  WorkflowDetail,
  WorkflowHistoryItem,
} from "./types";

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchMermaid(): Promise<string> {
  const res = await fetch("/api/graph/mermaid");
  if (!res.ok) throw new Error(`Mermaid fetch failed (${res.status})`);
  const data = await res.json();
  return data.mermaid;
}

export async function fetchWorkflows(): Promise<WorkflowHistoryItem[]> {
  const res = await fetch("/api/memory/workflows");
  if (!res.ok) throw new Error(`Memory list failed (${res.status})`);
  const data = await res.json();
  return data.workflows || [];
}

export async function fetchWorkflowDetail(
  requestId: string
): Promise<WorkflowDetail> {
  const res = await fetch(
    `/api/memory/workflows/${encodeURIComponent(requestId)}`
  );
  if (!res.ok) throw new Error(`Workflow detail failed (${res.status})`);
  return res.json();
}

export async function submitDecision(params: {
  requestId: string;
  scenarioId: string;
  decision: "approved" | "rejected" | "revision_requested";
  notes: string;
  userQuery: string;
  objective: string;
}) {
  const res = await fetch(
    `/api/workflows/${encodeURIComponent(params.requestId)}/decision`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenario_id: params.scenarioId,
        decision: params.decision,
        notes: params.notes,
        user_query: params.userQuery,
        objective: params.objective,
      }),
    }
  );
  if (!res.ok) throw new Error(`Decision save failed (${res.status})`);
  return res.json();
}

export interface StreamHandlers {
  onEvent: (eventType: string, payload: any) => void;
  onError: (err: Error) => void;
  signal?: AbortSignal;
}

export async function streamWorkflow(
  params: {
    userQuery: string;
    useMemory: boolean;
    previewScenarios: boolean;
  },
  handlers: StreamHandlers
): Promise<void> {
  const res = await fetch("/api/workflows/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      user_query: params.userQuery,
      use_memory: params.useMemory,
      preview_scenarios: params.previewScenarios,
    }),
    signal: handlers.signal,
  });

  if (!res.ok || !res.body) {
    throw new Error(`Stream request failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let splitIdx = buffer.indexOf("\n\n");
      while (splitIdx !== -1) {
        const rawBlock = buffer.slice(0, splitIdx);
        buffer = buffer.slice(splitIdx + 2);
        splitIdx = buffer.indexOf("\n\n");

        let eventType = "message";
        const dataLines: string[] = [];
        for (const line of rawBlock.split("\n")) {
          if (line.startsWith("event:")) {
            eventType = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (dataLines.length > 0) {
          try {
            const parsed = JSON.parse(dataLines.join("\n"));
            handlers.onEvent(eventType, parsed);
          } catch (e) {
            handlers.onError(
              e instanceof Error ? e : new Error("Malformed SSE payload")
            );
          }
        }
      }
    }
  } catch (err) {
    if ((err as DOMException)?.name === "AbortError") return;
    handlers.onError(err instanceof Error ? err : new Error(String(err)));
  }
}

export interface ReoptimizeConstraints {
  budget?: number;
  marketing_budget?: number;
  warehouse_capacity?: number;
  min_margin_pct?: number;
  min_revenue?: number;
  allow_unbounded?: boolean;
}

export async function reoptimizeWorkflow(params: {
  requestId: string;
  objective?: string;
  agentResults?: Record<string, any>;
} & ReoptimizeConstraints): Promise<{
  status: string;
  optimization: import("./types").OptimizationOutput;
}> {
  const { requestId, objective = "", agentResults = {}, ...constraints } = params;
  const res = await fetch(
    `/api/workflows/${encodeURIComponent(requestId)}/reoptimize`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...constraints,
        objective,
        agent_results: agentResults,
      }),
    }
  );
  if (!res.ok) {
    let detail = `Re-optimization failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = errBody.detail;
    } catch {
      // keep default
    }
    throw new Error(detail);
  }
  return res.json();
}
