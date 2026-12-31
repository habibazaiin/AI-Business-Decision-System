export type ThemeMode = "dark" | "light";

export type AgentName =
  | "FinanceAgent"
  | "MarketingAgent"
  | "SalesAgent"
  | "InventoryAgent";

export interface HealthResponse {
  status: string;
  implemented_agents: string[];
  agents: Record<
    string,
    {
      capabilities_count: number;
      capabilities: string[];
      implemented: boolean;
    }
  >;
  env_status: {
    groq: boolean;
    gemini: boolean;
    openrouter: boolean;
    database: boolean;
  };
  context_window?: {
    max_context_tokens: number;
    max_query_chars: number;
    max_prompt_chars: number;
  };
}

export interface TaskItem {
  task_id: string;
  description: string;
  required_capability: string;
  assigned_agent: string | null;
  dependencies: string[];
  status: "pending" | "running" | "completed" | "partial" | "failed" | "blocked";
}

export interface Finding {
  title: string;
  description: string;
  evidence: string[];
}

export interface Recommendation {
  action: string;
  reason: string;
  priority: "low" | "medium" | "high";
}

export interface DepartmentSummary {
  agent_name: string;
  task_id?: string | null;
  status: "completed" | "partial" | "failed";
  summary: string;
  findings: Finding[];
  metrics: Record<string, any>;
  recommendations: Recommendation[];
  assumptions: string[];
  risks: string[];
  errors: string[];
}

export interface Scenario {
  scenario_id: string;
  name: string;
  description: string;
  decisions: Record<string, any>;
  objective_value: number | null;
  metrics: Record<string, any>;
  feasible: boolean;
  infeasibility_reasons: string[];
  constraint_results: Record<string, boolean>;
}

export interface OptimizationOutput {
  request_id: string;
  status: "completed" | "partial" | "failed";
  scenarios: Scenario[];
  recommended_scenario_id: string | null;
  evaluation: Record<string, any>;
  assumptions: string[];
  errors: Array<{ code: string; message: string }>;
}

export interface FinalResponseData {
  request_id: string;
  workflow_status:
    | "completed"
    | "partial"
    | "failed"
    | "out_of_scope"
    | "needs_clarification"
    | "security_blocked"
    | "unsupported_action";
  overview: string;
  executive_summary: string;
  department_summaries: DepartmentSummary[];
  prediction: Record<string, any> | null;
  optimization: OptimizationOutput | null;
  pending_components: string[];
  assumptions: string[];
  risks: string[];
  errors: string[];
  escalation_required?: boolean;
  escalation_level?: "none" | "advisory" | "required";
  escalation_reasons?: string[];
  complexity_level?: "low" | "medium" | "high" | null;
}

export interface MemoryContextData {
  reference_detected?: boolean;
  resolution_status?: "not_needed" | "resolved" | "ambiguous" | "not_found";
  selected_request_id?: string | null;
  resolution_reason?: string;
  total_memories?: number;
  saved_memory_ids?: string[];
}

export interface BusinessRequestData {
  user_query: string;
  objective: string;
  constraints: Record<string, any>;
  time_period: string | null;
  departments: string[];
  requires_prediction: boolean;
  requires_optimization: boolean;
  forecast_targets?: string[];
  forecast_frequency?: string | null;
  decision_variables?: string[];
  intent_type?:
    | "business_analysis"
    | "greeting_or_help"
    | "needs_clarification"
    | "out_of_scope"
    | "security_blocked"
    | "unsupported_action";
  direct_response?: string | null;
  complexity_level?: "low" | "medium" | "high";
  complexity_score?: number;
  complexity_reasons?: string[];
  escalation_required?: boolean;
  escalation_level?: "none" | "advisory" | "required";
  escalation_reasons?: string[];
}

export interface WorkflowStateData {
  request_id?: string;
  user_query?: string;
  request?: BusinessRequestData | null;
  execution_plan?: TaskItem[];
  selected_agents?: string[];
  agent_results?: Record<string, any>;
  memory_context?: MemoryContextData;
  prediction_results?: Record<string, any>;
  optimization_results?: OptimizationOutput | Record<string, any>;
  scenarios?: Scenario[];
  pending_components?: string[];
  errors?: string[];
  final_response_data?: FinalResponseData | null;
  final_response?: string;
}

export interface WorkflowHistoryItem {
  request_id: string;
  user_query: string;
  objective: string;
  created_at: string;
  departments: string[];
  workflow_status: string;
  decision_status: "approved" | "rejected" | "revision_requested" | null;
  overview: string;
  records_count: number;
  memory_types: string[];
}

export interface WorkflowDetail {
  request_id: string;
  user_query: string;
  objective: string;
  created_at: string;
  request: BusinessRequestData | null;
  department_results: Record<string, any>;
  prediction: Record<string, any> | null;
  optimization: OptimizationOutput | null;
  final_response_data: FinalResponseData | null;
  final_response: string;
  decisions: Array<{
    request_id: string;
    scenario_id: string;
    decision: "approved" | "rejected" | "revision_requested";
    notes: string;
    decided_at: string;
    memory_id: string;
  }>;
}

export interface TaskLiveEvent {
  event: "task_started" | "task_completed" | "task_failed" | "task_blocked";
  task_id: string;
  agent_name: string | null;
  capability?: string;
  status?: string;
  summary?: string;
  error?: string;
  dependencies?: string[];
}

export const LANGGRAPH_NODES = [
  { id: "resolve_memory", label: "Memory" },
  { id: "understand_request", label: "Understand" },
  { id: "plan_tasks", label: "Plan DAG" },
  { id: "route_tasks", label: "Route" },
  { id: "execute_agents", label: "Execute" },
  { id: "post_execution", label: "Post-Exec" },
  { id: "aggregate_response", label: "Aggregate" },
  { id: "save_memory", label: "Save" },
] as const;
