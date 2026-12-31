from typing import Any

from app.contracts.response_contracts import (
    DepartmentSummary,
    FinalResponse,
)
from app.contracts.prediction_contracts import PredictionOutput
from app.contracts.optimization_contracts import OptimizationOutput
from app.orchestration.query_guardrails import evaluate_post_execution_escalation


def _to_dict(value: Any) -> dict:
    """Convert a Pydantic model or dictionary into a dictionary."""

    if isinstance(value, dict):
        return value

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="python")

    return {}


def _extract_component_errors(errors: list) -> list[str]:
    """Convert structured component errors into readable strings."""

    extracted = []

    for error in errors:
        if isinstance(error, dict):
            code = error.get("code", "unknown")
            message = error.get("message", str(error))
            extracted.append(f"{code}: {message}")

        elif hasattr(error, "model_dump"):
            error_data = error.model_dump()
            code = error_data.get("code", "unknown")
            message = error_data.get("message", str(error))
            extracted.append(f"{code}: {message}")

        else:
            extracted.append(str(error))

    return extracted


def _build_department_summaries(
    agent_results: dict[str, Any],
    execution_plan: list[dict[str, Any]] | None = None,
) -> list[DepartmentSummary]:

    summaries = []
    seen_task_ids = set()

    for task_id, result in agent_results.items():

        data = _to_dict(result)

        if not data:
            continue

        resolved_task_id = data.get("task_id") or task_id
        seen_task_ids.add(resolved_task_id)

        summary = DepartmentSummary(
            agent_name=data.get("agent_name", "UnknownAgent"),
            task_id=resolved_task_id,
            status=data.get("status", "failed"),
            summary=data.get("summary", ""),
            findings=data.get("findings", []),
            metrics=data.get("metrics", {}),
            recommendations=data.get("recommendations", []),
            assumptions=data.get("assumptions", []),
            risks=data.get("risks", []),
            errors=_extract_component_errors(
                data.get("errors", [])
            ),
        )

        summaries.append(summary)

    # Reflect failed or blocked tasks from execution_plan that produced no agent_results entry
    for task in execution_plan or []:
        task_data = _to_dict(task)
        task_id = task_data.get("task_id")
        task_status = task_data.get("status")

        if (
            not task_id
            or task_id in seen_task_ids
            or task_status not in ("failed", "blocked")
        ):
            continue

        summaries.append(
            DepartmentSummary(
                agent_name=task_data.get("assigned_agent") or "UnknownAgent",
                task_id=task_id,
                status="failed",
                summary=f"Task {task_id} {task_status}.",
            )
        )

    return summaries


def _build_overview(
    department_summaries: list[DepartmentSummary],
    prediction: PredictionOutput | None,
    optimization: OptimizationOutput | None,
) -> str:

    completed_agents = sum(
        1
        for item in department_summaries
        if item.status == "completed"
    )

    partial_agents = sum(
        1
        for item in department_summaries
        if item.status == "partial"
    )

    failed_agents = sum(
        1
        for item in department_summaries
        if item.status == "failed"
    )

    parts = [
        f"Department results: {len(department_summaries)}",
        f"Completed: {completed_agents}",
        f"Partial: {partial_agents}",
        f"Failed: {failed_agents}",
    ]

    if prediction is not None:
        parts.append(
            f"Prediction status: {prediction.status}"
        )

    if optimization is not None:
        parts.append(
            f"Optimization status: {optimization.status}"
        )

    return " | ".join(parts)


def _build_executive_summary(
    workflow_status: str,
    overview: str,
    department_summaries: list[DepartmentSummary],
    prediction: PredictionOutput | None,
    optimization: OptimizationOutput | None,
    pending_components: list[str],
    risks: list[str],
    errors: list[str],
    escalation_level: str = "none",
    escalation_reasons: list[str] | None = None,
) -> str:
    """Build a structured, human-readable decision summary."""

    lines = [
        f"Workflow Status: {workflow_status.upper()}",
        overview,
    ]

    if department_summaries:
        lines.append("")
        lines.append("Department Insights:")
        for dept in department_summaries:
            label = (
                f"{dept.agent_name} ({dept.task_id})"
                if dept.task_id
                else dept.agent_name
            )
            detail = dept.summary or f"Status: {dept.status}"
            lines.append(f"- {label} [{dept.status}]: {detail}")
            for rec in dept.recommendations[:2]:
                lines.append(
                    f"  * Recommendation ({rec.priority}): {rec.action}"
                )

    if prediction is not None:
        lines.append("")
        lines.append(
            f"Prediction [{prediction.status}]: "
            f"{len(prediction.forecasts)} forecast target(s)."
        )

    if optimization is not None:
        lines.append("")
        rec_info = (
            f" Recommended scenario: {optimization.recommended_scenario_id}."
            if optimization.recommended_scenario_id
            else ""
        )
        lines.append(
            f"Optimization [{optimization.status}]: "
            f"{len(optimization.scenarios)} scenario(s).{rec_info}"
        )

    if pending_components:
        lines.append("")
        lines.append(
            f"Pending Components: {', '.join(pending_components)}"
        )

    if risks:
        lines.append("")
        lines.append("Key Risks:")
        for risk in risks:
            lines.append(f"- {risk}")

    if errors:
        lines.append("")
        lines.append("Errors:")
        for error in errors:
            lines.append(f"- {error}")

    if escalation_level != "none" and escalation_reasons:
        lines.append("")
        lines.append(f"Escalation ({escalation_level.upper()}):")
        for reason in escalation_reasons:
            lines.append(f"- {reason}")

    return "\n".join(lines)


def aggregate_final_response(
    state: dict[str, Any],
) -> FinalResponse:
    """
    Aggregate department, prediction, and optimization results
    into one validated FinalResponse.
    """

    department_summaries = _build_department_summaries(
        state.get("agent_results", {}),
        execution_plan=state.get("execution_plan"),
    )

    prediction_data = state.get("prediction_results")

    prediction = None

    if prediction_data:
        prediction = PredictionOutput.model_validate(
            prediction_data
        )

    optimization_data = state.get("optimization_results")

    optimization = None

    if optimization_data:
        optimization = OptimizationOutput.model_validate(
            optimization_data
        )

    pending_components = list(
        state.get("pending_components", [])
    )

    errors = _extract_component_errors(
        state.get("errors", [])
    )

    req_data = _to_dict(state.get("request"))
    intent_type = req_data.get("intent_type", "business_analysis")
    direct_response = str(req_data.get("direct_response") or "").strip()
    user_query = str(req_data.get("user_query") or state.get("user_query") or "")
    is_arabic = any("\u0600" <= ch <= "\u06FF" for ch in user_query)

    non_analysis_intents = {
        "greeting_or_help",
        "needs_clarification",
        "out_of_scope",
        "security_blocked",
        "unsupported_action",
    }

    if (
        intent_type in non_analysis_intents
        and not department_summaries
        and not errors
    ):
        if intent_type == "greeting_or_help":
            workflow_status = "completed"
            overview = "BASEER Assistant — Overview & Capabilities"
            fallback = (
                "أهلاً! أنا بصير (BASEER)، نظام تحليل ودعم قرارات الأعمال. "
                "يعمل بصير عبر منسق (LangGraph Supervisor) يوزّع سؤالك على 4 أقسام متخصصة: "
                "المالية (Finance)، التسويق (Marketing)، المبيعات (Sales)، والمخزون (Inventory)، "
                "مع ذاكرة للقرارات السابقة ومقارنة سيناريوهات التحسين."
                if is_arabic
                else "Hello! I am BASEER, an AI Business Decision System. "
                "Under the hood, a LangGraph Supervisor breaks down your question and coordinates "
                "4 specialized agents—Finance, Marketing, Sales, and Inventory—along with Business Memory "
                "for past decisions and optimization scenario comparison. Try asking about Q4 profit margins "
                "or warehouse stockout risks."
            )
        elif intent_type == "needs_clarification":
            workflow_status = "needs_clarification"
            overview = "Clarification Needed — Please specify department, metric, or period."
            fallback = (
                "بالتأكيد! أي قسم تحب نبدأ بتحليله (المالية، التسويق، المبيعات، أو المخزون) ولأي فترة زمنية؟"
                if is_arabic
                else "I would be glad to help! Which department would you like to analyze "
                "(Finance, Marketing, Sales, or Inventory), and for which time period?"
            )
        elif intent_type == "security_blocked":
            workflow_status = "security_blocked"
            overview = "Security Policy — Request blocked by BASEER safety guardrails."
            fallback = (
                "تم حظر الطلب بواسطة سياسة الأمان في بصير: لا يمكن عرض التعليمات الداخلية "
                "أو كلمات المرور أو مفاتيح الـ API أو تصدير البيانات الخام أو الشخصية."
                if is_arabic
                else "Request blocked by BASEER's security policy: internal prompts, credentials, "
                "API keys, raw database dumps, and personal customer data cannot be disclosed."
            )
        elif intent_type == "unsupported_action":
            workflow_status = "unsupported_action"
            overview = "Read-Only System — BASEER cannot modify or delete database records."
            fallback = (
                "عذراً، بصير يعمل في وضع القراءة والتحليل فقط (Read-Only) ولا يمكنه تعديل أو حذف بيانات قاعدة البيانات."
                if is_arabic
                else "BASEER operates in read-only analysis mode and cannot modify, insert, or delete database records."
            )
        else:
            workflow_status = "out_of_scope"
            overview = "Out of Scope — Outside BASEER's business decision domain."
            fallback = (
                "هذا الطلب خارج نطاق بصير. أنا متخصص في تحليل قرارات الأعمال في أقسام المالية والتسويق والمبيعات والمخزون."
                if is_arabic
                else "This request is outside BASEER's business decision domain. "
                "I specialize in company analytics and decision support across Finance, "
                "Marketing, Sales, and Inventory. Try asking about profit margins, "
                "marketing ROI, sales performance, or warehouse stockouts."
            )

        return FinalResponse(
            request_id=state.get("request_id", ""),
            workflow_status=workflow_status,
            overview=overview,
            executive_summary=direct_response or fallback,
        )

    assumptions = []
    risks = []

    for department in department_summaries:
        assumptions.extend(department.assumptions)
        risks.extend(department.risks)

        errors.extend(department.errors)

    if prediction is not None:
        assumptions.extend(prediction.assumptions)
        risks.extend(prediction.risks)

        errors.extend(
            _extract_component_errors(prediction.errors)
        )

    if optimization is not None:
        assumptions.extend(optimization.assumptions)

        errors.extend(
            _extract_component_errors(optimization.errors)
        )

    component_statuses = [
        item.status
        for item in department_summaries
    ]

    if prediction is not None:
        component_statuses.append(prediction.status)

    if optimization is not None:
        component_statuses.append(optimization.status)

    has_successful_result = any(
        status in ("completed", "partial")
        for status in component_statuses
    )

    has_failure = any(
        status == "failed"
        for status in component_statuses
    )

    if (
        not has_successful_result
        and (has_failure or errors)
    ):
        workflow_status = "failed"

    elif (
        pending_components
        or errors
        or has_failure
        or "partial" in component_statuses
        or not component_statuses
    ):
        workflow_status = "partial"

    else:
        workflow_status = "completed"

    overview = _build_overview(
        department_summaries,
        prediction,
        optimization,
    )

    deduped_assumptions = list(dict.fromkeys(assumptions))
    deduped_risks = list(dict.fromkeys(risks))
    deduped_errors = list(dict.fromkeys(errors))

    req_dict = state.get("request") if isinstance(state.get("request"), dict) else {}
    complexity_level = req_dict.get("complexity_level")
    if complexity_level not in ("low", "medium", "high"):
        complexity_level = None

    escalation = evaluate_post_execution_escalation(
        state=state,
        department_summaries=department_summaries,
        prediction=prediction,
        optimization=optimization,
        workflow_status=workflow_status,
    )

    executive_summary = _build_executive_summary(
        workflow_status=workflow_status,
        overview=overview,
        department_summaries=department_summaries,
        prediction=prediction,
        optimization=optimization,
        pending_components=pending_components,
        risks=deduped_risks,
        errors=deduped_errors,
        escalation_level=escalation["escalation_level"],
        escalation_reasons=escalation["escalation_reasons"],
    )

    return FinalResponse(
        request_id=state.get("request_id", ""),
        workflow_status=workflow_status,
        overview=overview,
        executive_summary=executive_summary,
        department_summaries=department_summaries,
        prediction=prediction,
        optimization=optimization,
        pending_components=pending_components,
        assumptions=deduped_assumptions,
        risks=deduped_risks,
        errors=deduped_errors,
        complexity_level=complexity_level,
        escalation_required=escalation["escalation_required"],
        escalation_level=escalation["escalation_level"],
        escalation_reasons=escalation["escalation_reasons"],
    )
