
import math
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq


env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

DEFAULT_GROQ_MAX_RETRIES = 2
DEFAULT_GROQ_TIMEOUT_SECONDS = 30.0


def _parse_max_retries() -> int:
    raw_value = os.getenv("GROQ_MAX_RETRIES")
    if raw_value is None or not raw_value.strip():
        return DEFAULT_GROQ_MAX_RETRIES

    try:
        max_retries = int(raw_value.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid GROQ_MAX_RETRIES value {raw_value!r}: "
            f"must be a non-negative integer."
        ) from exc

    if max_retries < 0:
        raise ValueError(
            f"Invalid GROQ_MAX_RETRIES value {raw_value!r}: "
            f"must be a non-negative integer (>= 0)."
        )

    return max_retries


def _parse_timeout_seconds() -> float:
    raw_value = os.getenv("GROQ_TIMEOUT_SECONDS")
    if raw_value is None or not raw_value.strip():
        return DEFAULT_GROQ_TIMEOUT_SECONDS

    try:
        timeout_seconds = float(raw_value.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid GROQ_TIMEOUT_SECONDS value {raw_value!r}: "
            f"must be a positive number."
        ) from exc

    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError(
            f"Invalid GROQ_TIMEOUT_SECONDS value {raw_value!r}: "
            f"must be a finite positive number (> 0)."
        )

    return timeout_seconds


def get_llm() -> ChatGroq:

    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing.")

    if not model_name:
        raise ValueError("GROQ_MODEL is missing.")

    max_retries = _parse_max_retries()
    timeout_seconds = _parse_timeout_seconds()

    return ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=0,
        max_tokens=None,
        reasoning_effort="low",
        model_kwargs={
            "max_completion_tokens": 256,
            "include_reasoning": False
        },
        timeout=timeout_seconds,
        max_retries=max_retries,
    )
