import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


DEFAULT_LOG_FILE = (
    Path(__file__).resolve().parent.parent / "logs" / "inventory_agent.jsonl"
)

_SENSITIVE_KEY_TOKENS = (
    "api_key",
    "apikey",
    "password",
    "passwd",
    "secret",
    "token",
    "authorization",
    "dsn",
    "connection_string",
    "credential",
    "private_key",
)

_MAX_STRING_LENGTH = 300
_MAX_COLLECTION_ITEMS = 20
_MAX_NESTING_DEPTH = 4


def sanitize_log_text(
    raw_text: Any,
    *,
    max_length: int = _MAX_STRING_LENGTH,
) -> str:
    """Redact credentials, API keys, URLs/DSNs, and SQL dumps from text."""
    text = str(raw_text or "").strip()
    if not text:
        return ""

    text = re.sub(
        r"\[SQL:.*?\]",
        "[REDACTED_SQL]",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"\(Background on this error at:.*?\)",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"(?:postgres(?:ql)?(?:\+\w+)?|https?)://\S+",
        "[REDACTED_URL]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bBearer\s+\S+",
        "Bearer [REDACTED]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:gsk|sk)-[A-Za-z0-9_\-]+\b",
        "[REDACTED_KEY]",
        text,
    )
    text = re.sub(
        r"\b(api[_-]?key|password|passwd|secret|token|authorization)"
        r"\s*[:=]\s*['\"]?[^\s,'\";}\]]+['\"]?",
        r"\1=[REDACTED]",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_length:
        return text[: max_length - 3].rstrip() + "..."
    return text


def _is_sensitive_key(key: str) -> bool:
    lowered = str(key).lower().replace("-", "_")
    return any(token in lowered for token in _SENSITIVE_KEY_TOKENS)


def sanitize_log_value(
    value: Any,
    *,
    depth: int = 0,
) -> Any:
    """Recursively sanitize and bound values (such as tool arguments) for logging."""
    if value is None or isinstance(value, (bool, int, float)):
        return value

    if isinstance(value, str):
        return sanitize_log_text(value)

    if depth >= _MAX_NESTING_DEPTH:
        return "[TRUNCATED]"

    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        items = list(value.items())
        for key, item_val in items[:_MAX_COLLECTION_ITEMS]:
            key_str = str(key)
            if _is_sensitive_key(key_str):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = sanitize_log_value(
                    item_val,
                    depth=depth + 1,
                )
        if len(items) > _MAX_COLLECTION_ITEMS:
            sanitized["_truncated_keys"] = len(items) - _MAX_COLLECTION_ITEMS
        return sanitized

    if isinstance(value, (list, tuple, set)):
        seq = list(value)
        sanitized_list = [
            sanitize_log_value(item, depth=depth + 1)
            for item in seq[:_MAX_COLLECTION_ITEMS]
        ]
        if len(seq) > _MAX_COLLECTION_ITEMS:
            sanitized_list.append(
                f"...({len(seq) - _MAX_COLLECTION_ITEMS} more items)"
            )
        return sanitized_list

    return sanitize_log_text(value)


def is_logging_enabled() -> bool:
    """
    Determine whether JSONL file logging is enabled.

    Automatically disables logging during unit tests (unittest / pytest)
    unless explicitly enabled via INVENTORY_LOGGING_ENABLED=1/true.
    """
    explicit = os.getenv("INVENTORY_LOGGING_ENABLED")
    if explicit is not None and explicit.strip():
        lowered = explicit.strip().lower()
        if lowered in ("0", "false", "no", "off"):
            return False
        if lowered in ("1", "true", "yes", "on"):
            return True

    if os.getenv("PYTEST_CURRENT_TEST"):
        return False

    if "unittest" in sys.modules:
        return False

    return True


def resolve_log_file_path(
    log_file: Optional[str | Path] = None,
) -> Path:
    """Resolve JSONL log path from explicit override, INVENTORY_LOG_FILE, or default."""
    if log_file is not None:
        return Path(log_file)

    env_path = os.getenv("INVENTORY_LOG_FILE")
    if env_path is not None and env_path.strip():
        return Path(env_path.strip())

    return DEFAULT_LOG_FILE


def extract_token_usage(messages: list[Any]) -> Optional[dict[str, int]]:
    """Extract LLM token usage counts from LangChain AIMessage metadata when present."""
    for message in reversed(messages or []):
        usage = getattr(message, "usage_metadata", None)
        if isinstance(usage, dict):
            extracted = _normalize_token_usage(usage)
            if extracted is not None:
                return extracted

        response_meta = getattr(message, "response_metadata", None)
        if isinstance(response_meta, dict):
            token_usage = response_meta.get("token_usage")
            if isinstance(token_usage, dict):
                extracted = _normalize_token_usage(token_usage)
                if extracted is not None:
                    return extracted

    return None


def _normalize_token_usage(raw_usage: dict[str, Any]) -> Optional[dict[str, int]]:
    input_tokens = raw_usage.get("input_tokens")
    if input_tokens is None:
        input_tokens = raw_usage.get("prompt_tokens")

    output_tokens = raw_usage.get("output_tokens")
    if output_tokens is None:
        output_tokens = raw_usage.get("completion_tokens")

    total_tokens = raw_usage.get("total_tokens")

    result: dict[str, int] = {}
    if isinstance(input_tokens, int) and not isinstance(input_tokens, bool):
        result["input_tokens"] = input_tokens
    if isinstance(output_tokens, int) and not isinstance(output_tokens, bool):
        result["output_tokens"] = output_tokens
    if isinstance(total_tokens, int) and not isinstance(total_tokens, bool):
        result["total_tokens"] = total_tokens

    return result if result else None


def extract_tool_call_details(
    messages: list[Any],
) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """Extract selected tool name and raw args from graph messages when present."""
    selected_tool: Optional[str] = None
    tool_args: Optional[dict[str, Any]] = None

    for message in reversed(messages or []):
        if getattr(message, "type", None) == "tool":
            name = getattr(message, "name", None)
            if name:
                selected_tool = str(name)
                break

    for message in reversed(messages or []):
        tool_calls = getattr(message, "tool_calls", None)
        if isinstance(tool_calls, list) and tool_calls:
            last_call = tool_calls[-1]
            if isinstance(last_call, dict):
                if selected_tool is None and last_call.get("name"):
                    selected_tool = str(last_call["name"])
                args = last_call.get("args")
                if isinstance(args, dict):
                    tool_args = args
            break

    return selected_tool, tool_args


def build_execution_log_record(
    *,
    request_id: str,
    task_id: str,
    agent_name: str,
    task_type: str,
    expected_tool: Optional[str],
    selected_tool: Optional[str],
    tool_args: Optional[dict[str, Any]],
    status: str,
    record_count: Optional[int],
    duration_ms: float,
    token_usage: Optional[dict[str, int]] = None,
    error_code: Optional[str] = None,
    error_message: Optional[str] = None,
) -> dict[str, Any]:
    """Build a sanitized, structured JSONL log event for one InventoryAgent run."""
    sanitized_args = (
        sanitize_log_value(tool_args)
        if tool_args is not None
        else None
    )
    sanitized_error_msg = (
        sanitize_log_text(error_message)
        if error_message is not None
        else None
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "agent_name": agent_name,
        "request_id": request_id,
        "task_id": task_id,
        "task_type": task_type,
        "expected_tool": expected_tool,
        "selected_tool": selected_tool,
        "tool_args": sanitized_args,
        "status": status,
        "record_count": record_count,
        "duration_ms": round(max(float(duration_ms), 0.0), 2),
        "token_usage": token_usage,
        "error_code": error_code,
        "error_message": sanitized_error_msg,
    }


def log_inventory_execution(
    *,
    request_id: str,
    task_id: str,
    agent_name: str,
    task_type: str,
    expected_tool: Optional[str],
    selected_tool: Optional[str],
    tool_args: Optional[dict[str, Any]],
    status: str,
    record_count: Optional[int],
    duration_ms: float,
    token_usage: Optional[dict[str, int]] = None,
    error_code: Optional[str] = None,
    error_message: Optional[str] = None,
    log_file: Optional[str | Path] = None,
) -> bool:
    """
    Append one JSONL execution record to the configured log file.

    Returns True when a record was written, False when disabled or if an I/O
    error occurred. Never raises exceptions to callers.
    """
    try:
        if not is_logging_enabled():
            return False

        record = build_execution_log_record(
            request_id=request_id,
            task_id=task_id,
            agent_name=agent_name,
            task_type=task_type,
            expected_tool=expected_tool,
            selected_tool=selected_tool,
            tool_args=tool_args,
            status=status,
            record_count=record_count,
            duration_ms=duration_ms,
            token_usage=token_usage,
            error_code=error_code,
            error_message=error_message,
        )

        target_path = resolve_log_file_path(log_file=log_file)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False)

        with target_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

        return True
    except Exception:
        return False
