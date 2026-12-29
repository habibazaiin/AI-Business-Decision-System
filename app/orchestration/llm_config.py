import json
import logging
import os
import re
from typing import Any, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_MAX_CONTEXT_TOKENS = 6000
DEFAULT_MAX_QUERY_CHARS = 2000

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*([\s\S]*?)\s*```$", re.IGNORECASE)


def _positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return value if value > 0 else default


def get_context_window_config() -> dict[str, int]:
    """Return active effective context-window limits (tuned for Groq 8K TPM)."""
    max_context_tokens = _positive_int_env(
        "BASEER_MAX_CONTEXT_TOKENS", DEFAULT_MAX_CONTEXT_TOKENS
    )
    max_query_chars = _positive_int_env(
        "BASEER_MAX_QUERY_CHARS", DEFAULT_MAX_QUERY_CHARS
    )
    return {
        "max_context_tokens": max_context_tokens,
        "max_query_chars": max_query_chars,
        "max_prompt_chars": max_context_tokens * 4,
    }


def estimate_tokens(text: str) -> int:
    """Fast character-based token estimate (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def validate_user_query_length(user_query: str) -> None:
    """Reject overly long user queries before hitting LLM context/TPM limits."""
    max_chars = get_context_window_config()["max_query_chars"]
    length = len((user_query or "").strip())
    if length > max_chars:
        raise ValueError(
            f"Query is too long ({length} chars). Maximum allowed length is "
            f"{max_chars} chars (~{estimate_tokens('a' * max_chars)} tokens) "
            "to stay within BASEER's context window."
        )


def enforce_context_window(
    prompt: str,
    max_tokens: int | None = None,
) -> str:
    """Truncate oversized prompts safely while keeping head instructions and tail query."""
    limit = (
        max_tokens
        if max_tokens is not None and max_tokens > 0
        else get_context_window_config()["max_context_tokens"]
    )
    if estimate_tokens(prompt) <= limit:
        return prompt

    max_chars = limit * 4
    marker = "\n...[truncated to fit context window]...\n"
    if max_chars <= len(marker) + 20:
        return prompt[:max_chars]

    remaining = max_chars - len(marker)
    tail_chars = remaining // 2
    head_chars = remaining - tail_chars
    logger.warning(
        "Prompt exceeded context window (~%d > %d tokens); truncating to %d chars.",
        estimate_tokens(prompt),
        limit,
        max_chars,
    )
    return f"{prompt[:head_chars]}{marker}{prompt[-tail_chars:]}"


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")

    if provider == "gemini" or (not groq_key and gemini_key):
        if not gemini_key:
            raise ValueError("GEMINI_API_KEY is missing.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            temperature=0,
            google_api_key=gemini_key,
        )

    if not groq_key:
        raise ValueError("GROQ_API_KEY or GEMINI_API_KEY is missing.")

    from langchain_groq import ChatGroq

    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    return ChatGroq(
        model=model_name,
        temperature=0,
        api_key=groq_key,
        timeout=60,
        max_retries=2,
    )


def _extract_failed_generation(exc: Exception) -> str | None:
    """Extract Groq's failed_generation text from an exception body if present."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err_block = body.get("error")
        if isinstance(err_block, dict) and isinstance(err_block.get("failed_generation"), str):
            return err_block["failed_generation"]
        if isinstance(body.get("failed_generation"), str):
            return body["failed_generation"]
    return None


def _is_tool_use_failure(exc: Exception) -> bool:
    """Return True when an LLM error represents a structured tool-calling mismatch."""
    if _extract_failed_generation(exc) is not None:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "tool_use_failed",
            "did not call a tool",
            "failed_generation",
        )
    )


def _parse_failed_generation(raw: str | None, schema: type[T]) -> T | None:
    """Attempt to validate a raw JSON generation (or tool-call wrapper) into schema."""
    if not raw or not isinstance(raw, str):
        return None

    cleaned = raw.strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        sliced = cleaned[start : end + 1]
        if sliced != cleaned:
            candidates.append(sliced)

    for candidate in candidates:
        try:
            return schema.model_validate_json(candidate)
        except Exception:
            pass

        try:
            parsed: Any = json.loads(candidate)
        except Exception:
            continue

        if isinstance(parsed, dict):
            for wrapper_key in ("arguments", "parameters"):
                nested = parsed.get(wrapper_key)
                if isinstance(nested, str):
                    try:
                        return schema.model_validate_json(nested)
                    except Exception:
                        pass
                elif isinstance(nested, dict):
                    try:
                        return schema.model_validate(nested)
                    except Exception:
                        pass

    return None


def invoke_structured_llm(llm: Any, schema: type[T], prompt: str) -> T:
    """
    Invoke an LLM with structured output and recover gracefully from Groq
    `400 tool_use_failed` errors by validating `failed_generation` or falling
    back to `json_mode`.
    """
    prompt = enforce_context_window(prompt)
    structured_llm = llm.with_structured_output(schema)
    try:
        return structured_llm.invoke(prompt)
    except Exception as exc:
        if not _is_tool_use_failure(exc):
            raise

        recovered = _parse_failed_generation(
            _extract_failed_generation(exc),
            schema,
        )
        if recovered is not None:
            logger.warning(
                "Recovered %s from tool_use_failed failed_generation payload.",
                schema.__name__,
            )
            return recovered

        logger.warning(
            "Falling back to json_mode for %s after tool_use_failed error.",
            schema.__name__,
        )
        try:
            json_mode_llm = llm.with_structured_output(schema, method="json_mode")
        except TypeError:
            raise exc

        return json_mode_llm.invoke(
            f"{prompt}\n\nReturn ONLY a valid JSON object matching the schema."
        )
