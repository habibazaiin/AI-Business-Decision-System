import json
import logging
import os
import re
import time
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Iterator

DEFAULT_LOG_DIR = "logs"
DEFAULT_LOG_FILENAME = "baseer_execution.log"
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
MAX_BYTES = 5_000_000
BACKUP_COUNT = 3
_FIELD_VALUE_LIMIT = 300


def resolve_log_dir(log_dir: str | Path | None = None) -> Path:
    """Resolve the active BASEER log directory and ensure subfolders exist."""
    raw = log_dir if log_dir is not None else os.getenv("BASEER_LOG_DIR", DEFAULT_LOG_DIR)
    base_dir = Path(raw)
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "runs").mkdir(parents=True, exist_ok=True)
    return base_dir


def resolve_runs_dir(log_dir: str | Path | None = None) -> Path:
    """Return the directory where per-request workflow trace logs are saved."""
    return resolve_log_dir(log_dir) / "runs"


def configure_logging(
    log_dir: str | Path | None = None,
    level: int = logging.INFO,
) -> Path:
    """
    Configure idempotent UTF-8 rotating file logging on the ``app`` logger.

    Creates ``<log_dir>/`` and ``<log_dir>/runs/`` and attaches a single
    ``RotatingFileHandler`` pointing to ``<log_dir>/baseer_execution.log``.
    Safe to call multiple times without duplicating handlers.
    """
    base_dir = resolve_log_dir(log_dir)
    log_file = (base_dir / DEFAULT_LOG_FILENAME).resolve()

    app_logger = logging.getLogger("app")
    if app_logger.level == logging.NOTSET or app_logger.level > level:
        app_logger.setLevel(level)

    # Check whether a handler for this exact resolved file is already attached
    existing_baseer_handlers = [
        h for h in app_logger.handlers if getattr(h, "_baseer_handler", False)
    ]
    for handler in existing_baseer_handlers:
        if getattr(handler, "_baseer_log_path", None) == str(log_file):
            handler.setLevel(level)
            return log_file

    # Replace stale _baseer_handler instances pointing at a different directory
    for handler in existing_baseer_handlers:
        app_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    file_handler = RotatingFileHandler(
        filename=str(log_file),
        maxBytes=MAX_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    file_handler._baseer_handler = True  # type: ignore[attr-defined]
    file_handler._baseer_log_path = str(log_file)  # type: ignore[attr-defined]

    app_logger.addHandler(file_handler)
    return log_file


def _slugify_agent_name(agent_name: str) -> str:
    """Normalize agent names like 'FinanceAgent' or 'Sales Agent' to snake_case."""
    raw = (agent_name or "").strip()
    if not raw:
        return "agent"
    # Insert underscore between lower/digit and upper (e.g. FinanceAgent -> Finance_Agent)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", raw)
    # Handle acronym followed by capitalized word (e.g. ROIAgent -> ROI_Agent)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", spaced)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", spaced).strip("_").lower()
    return slug or "agent"


def _format_field_value(value: Any, limit: int = _FIELD_VALUE_LIMIT) -> str:
    if isinstance(value, (dict, list, tuple)):
        text = json.dumps(value, ensure_ascii=False, default=str)
    else:
        text = str(value).replace("\r", " ").replace("\n", " ").strip()
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def _format_fields(*, _limit: int = _FIELD_VALUE_LIMIT, **fields: Any) -> str:
    """Format non-empty key/value pairs joined by ' | '. Never raises."""
    parts: list[str] = []
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        try:
            parts.append(f"{key}={_format_field_value(value, limit=_limit)}")
        except Exception:
            continue
    return " | ".join(parts)


def _format_duration(duration_s: float | None) -> str | None:
    if duration_s is None:
        return None
    try:
        return f"{float(duration_s):.2f}s"
    except Exception:
        return None


class AgentLogger:
    """
    Standardized per-stage logger for any BASEER agent.

    Uses ``<logger_namespace>.<slug>`` (default ``app.agents.<slug>``) so messages
    automatically flow into both ``logs/baseer_execution.log`` and the active
    per-run trace file under ``logs/runs/``.
    """

    def __init__(
        self,
        agent_name: str,
        logger_namespace: str = "app.agents",
    ) -> None:
        self.agent_name = (agent_name or "Agent").strip() or "Agent"
        slug = _slugify_agent_name(self.agent_name)
        namespace = (logger_namespace or "app.agents").strip(".")
        self.logger_name = f"{namespace}.{slug}"
        self._logger = logging.getLogger(self.logger_name)

    def _emit(
        self,
        level: int,
        headline: str,
        *,
        _limit: int = _FIELD_VALUE_LIMIT,
        **fields: Any,
    ) -> None:
        try:
            formatted = _format_fields(_limit=_limit, **fields)
            text = f"{headline} | {formatted}" if formatted else headline
            self._logger.log(level, text)
        except Exception:
            pass

    def input_params(
        self,
        params: dict[str, Any],
        *,
        request_id: str = "",
        task_id: str = "",
        **extra: Any,
    ) -> None:
        """Log the normalized input parameters received by the agent."""
        self._emit(
            logging.INFO,
            f"{self.agent_name} [input_params] received parameters",
            _limit=800,
            request_id=request_id,
            task_id=task_id,
            params=params,
            **extra,
        )

    def reasoning(
        self,
        thought: str,
        *,
        step: int | None = None,
        request_id: str = "",
        task_id: str = "",
        **extra: Any,
    ) -> None:
        """Log LLM thinking, reasoning, or pre-tool rationale."""
        clean = str(thought or "").replace("\r", " ").replace("\n", " ").strip()
        clean = re.sub(r"\s+", " ", clean)
        if not clean:
            return
        if len(clean) > 1200:
            clean = clean[:1197] + "..."
        headline = (
            f"{self.agent_name} [reasoning] (step {step}) {clean}"
            if step is not None
            else f"{self.agent_name} [reasoning] {clean}"
        )
        self._emit(
            logging.INFO,
            headline,
            request_id=request_id,
            task_id=task_id,
            **extra,
        )

    def start(
        self,
        *,
        request_id: str = "",
        task_id: str = "",
        task_type: str = "",
        message: str = "",
        **extra: Any,
    ) -> None:
        self._emit(
            logging.INFO,
            f"{self.agent_name} started",
            request_id=request_id,
            task_id=task_id,
            task_type=task_type,
            message=message,
            **extra,
        )

    def stage(
        self,
        stage: str,
        message: str = "",
        *,
        request_id: str = "",
        task_id: str = "",
        level: int = logging.INFO,
        **extra: Any,
    ) -> None:
        headline = (
            f"{self.agent_name} [{stage}] {message}"
            if message
            else f"{self.agent_name} [{stage}]"
        )
        self._emit(
            level,
            headline,
            request_id=request_id,
            task_id=task_id,
            **extra,
        )

    def calling_tool(
        self,
        tool_name: str,
        *,
        args: dict[str, Any] | None = None,
        request_id: str = "",
        task_id: str = "",
        **extra: Any,
    ) -> None:
        self._emit(
            logging.INFO,
            f"{self.agent_name} calling tool '{tool_name}'",
            request_id=request_id,
            task_id=task_id,
            args=args,
            **extra,
        )

    def tool_completed(
        self,
        tool_name: str,
        *,
        duration_s: float | None = None,
        status: str = "ok",
        result_summary: Any = None,
        request_id: str = "",
        task_id: str = "",
        **extra: Any,
    ) -> None:
        self._emit(
            logging.INFO,
            f"{self.agent_name} tool '{tool_name}' completed",
            _limit=600 if result_summary is not None else _FIELD_VALUE_LIMIT,
            request_id=request_id,
            task_id=task_id,
            status=status,
            duration=_format_duration(duration_s),
            result=result_summary,
            **extra,
        )

    def tool_failed(
        self,
        tool_name: str,
        error: Any,
        *,
        duration_s: float | None = None,
        request_id: str = "",
        task_id: str = "",
        **extra: Any,
    ) -> None:
        self._emit(
            logging.ERROR,
            f"{self.agent_name} tool '{tool_name}' failed",
            request_id=request_id,
            task_id=task_id,
            error=error,
            duration=_format_duration(duration_s),
            **extra,
        )

    def completed(
        self,
        *,
        status: str = "completed",
        duration_s: float | None = None,
        tools_used: list[str] | None = None,
        request_id: str = "",
        task_id: str = "",
        message: str = "",
        **extra: Any,
    ) -> None:
        self._emit(
            logging.INFO,
            f"{self.agent_name} completed",
            request_id=request_id,
            task_id=task_id,
            status=status,
            duration=_format_duration(duration_s),
            tools_used=tools_used if tools_used else None,
            message=message,
            **extra,
        )

    def failed(
        self,
        error: Any,
        *,
        duration_s: float | None = None,
        request_id: str = "",
        task_id: str = "",
        **extra: Any,
    ) -> None:
        self._emit(
            logging.ERROR,
            f"{self.agent_name} failed",
            request_id=request_id,
            task_id=task_id,
            error=error,
            duration=_format_duration(duration_s),
            **extra,
        )

    def blocked(
        self,
        dependencies: list[str],
        *,
        request_id: str = "",
        task_id: str = "",
        **extra: Any,
    ) -> None:
        self._emit(
            logging.WARNING,
            f"{self.agent_name} blocked",
            request_id=request_id,
            task_id=task_id,
            dependencies=dependencies,
            **extra,
        )

    def message(
        self,
        text: str,
        *,
        stage: str | None = None,
        level: int = logging.INFO,
        **extra: Any,
    ) -> None:
        headline = (
            f"{self.agent_name} [{stage}] {text}"
            if stage
            else f"{self.agent_name} | {text}"
        )
        self._emit(level, headline, **extra)

    @contextmanager
    def track_tool(
        self,
        tool_name: str,
        *,
        args: dict[str, Any] | None = None,
        request_id: str = "",
        task_id: str = "",
        **extra: Any,
    ) -> Iterator[None]:
        """Context manager that logs tool start, duration, and completion/failure."""
        self.calling_tool(
            tool_name,
            args=args,
            request_id=request_id,
            task_id=task_id,
            **extra,
        )
        started = time.perf_counter()
        try:
            yield
        except Exception as exc:
            self.tool_failed(
                tool_name,
                exc,
                duration_s=time.perf_counter() - started,
                request_id=request_id,
                task_id=task_id,
                **extra,
            )
            raise
        else:
            self.tool_completed(
                tool_name,
                duration_s=time.perf_counter() - started,
                request_id=request_id,
                task_id=task_id,
                **extra,
            )


def get_agent_logger(
    agent_name: str,
    *,
    logger_namespace: str = "app.agents",
) -> AgentLogger:
    """Return a standardized ``AgentLogger`` for the given agent name."""
    return AgentLogger(agent_name, logger_namespace=logger_namespace)


def log_agent_message(
    agent_name: str,
    message: str,
    *,
    stage: str | None = None,
    level: int = logging.INFO,
    **extra: Any,
) -> None:
    """One-line helper for any agent to record a stage message in BASEER logs."""
    get_agent_logger(agent_name).message(
        message,
        stage=stage,
        level=level,
        **extra,
    )
