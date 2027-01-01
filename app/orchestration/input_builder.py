import calendar
import re
from typing import Optional, Any

from app.contracts.agent_input import AgentInput
from app.contracts.supervisor_schemas import BusinessRequest, Task
from app.contracts.optimization_contracts import OptimizationInput

_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_QUARTER_RE = re.compile(
    r"\b(?:Q([1-4])\s*[-/]?\s*(20\d{2})|(20\d{2})\s*[-/]?\s*Q([1-4]))\b",
    re.IGNORECASE,
)
_YEAR_MONTH_RE = re.compile(r"\b(20\d{2})-(0[1-9]|1[0-2])\b")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")

_QUARTER_BOUNDS = {
    1: ("01-01", "03-31"),
    2: ("04-01", "06-30"),
    3: ("07-01", "09-30"),
    4: ("10-01", "12-31"),
}


def extract_date_bounds(
    time_period: Optional[str],
    fallback_text: str = "",
) -> tuple[Optional[str], Optional[str]]:
    """Parse common period strings (ISO range, quarter, YYYY-MM, year) into ISO dates."""
    candidates = [time_period or "", fallback_text or ""]

    for text in candidates:
        if not text:
            continue

        iso_dates = _ISO_DATE_RE.findall(text)
        if len(iso_dates) >= 2:
            return iso_dates[0], iso_dates[1]

        quarter_match = _QUARTER_RE.search(text)
        if quarter_match:
            q_num = int(quarter_match.group(1) or quarter_match.group(4))
            year = quarter_match.group(2) or quarter_match.group(3)
            start_md, end_md = _QUARTER_BOUNDS[q_num]
            return f"{year}-{start_md}", f"{year}-{end_md}"

        ym_match = _YEAR_MONTH_RE.search(text)
        if ym_match:
            year = int(ym_match.group(1))
            month = int(ym_match.group(2))
            last_day = calendar.monthrange(year, month)[1]
            return f"{year:04d}-{month:02d}-01", f"{year:04d}-{month:02d}-{last_day:02d}"

        year_match = _YEAR_RE.search(text)
        if year_match:
            year = year_match.group(1)
            return f"{year}-01-01", f"{year}-12-31"

    return None, None


def _dump_items(items: Any) -> list[Any]:
    if not isinstance(items, list):
        return []
    return [
        item.model_dump(mode="json") if hasattr(item, "model_dump") else item
        for item in items
    ]


def build_agent_input(
    task: Task,
    request: BusinessRequest,
    request_id: str,
    context: Optional[dict[str, Any]] = None,
    data_references: Optional[list[str]] = None,
) -> AgentInput:

    built_context = dict(context) if context else {}
    if request.time_period and "time_period" not in built_context:
        built_context["time_period"] = request.time_period

    if not (built_context.get("start_date") and built_context.get("end_date")):
        fallback_text = " ".join(
            part for part in (task.description or "", request.user_query or "") if part
        )
        start_date, end_date = extract_date_bounds(
            request.time_period, fallback_text
        )
        if start_date and end_date:
            built_context.setdefault("start_date", start_date)
            built_context.setdefault("end_date", end_date)

    return AgentInput(
        request_id=request_id,
        task_id=task.task_id,
        task_type=task.required_capability,
        task_description=task.description,
        user_request=request.user_query,
        objective=request.objective,
        time_period=request.time_period,
        context=built_context,
        data_references=data_references or [],
        constraints=request.constraints,
        agent_name=task.assigned_agent
    )


def extract_agent_data(
    agent_results: dict[str, Any]
) -> dict[str, Any]:

    extracted_data = {}

    for task_id, result in agent_results.items():
        if isinstance(result, dict):
            agent_name = result.get("agent_name", "UnknownAgent")
            status = result.get("status", "failed")
            data = result.get("data", {})
            summary = result.get("summary", "")
            metrics = result.get("metrics", {})
            findings = _dump_items(result.get("findings", []))
            recommendations = _dump_items(result.get("recommendations", []))
        else:
            agent_name = result.agent_name
            status = result.status
            data = result.data
            summary = getattr(result, "summary", "")
            metrics = getattr(result, "metrics", {})
            findings = _dump_items(getattr(result, "findings", []))
            recommendations = _dump_items(getattr(result, "recommendations", []))

        extracted_data.setdefault(agent_name, []).append({
            "task_id": task_id,
            "status": status,
            "data": data,
            "summary": summary,
            "metrics": metrics,
            "findings": findings,
            "recommendations": recommendations,
        })

    return extracted_data


def build_optimization_input(
    request: BusinessRequest,
    request_id: str,
    agent_results: dict[str, Any],
) -> OptimizationInput:

    extracted_data = extract_agent_data(agent_results)

    return OptimizationInput(
        request_id=request_id,
        objective=request.objective,
        constraints=request.constraints,
        decision_variables=request.decision_variables,
        agent_results=extracted_data,
    )
