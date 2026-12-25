import re
import unittest
from typing import Optional

from app.contracts.agent_output import (
    AgentError,
    AgentOutput,
    Finding,
    Recommendation,
)

VALID_AGENT_STATUSES = {"completed", "partial", "failed"}

_SENSITIVE_ERROR_PATTERNS = (
    re.compile(r"\b(?:gsk|sk)-[A-Za-z0-9_\-]+\b"),
    re.compile(r"\bBearer\s+(?!\[REDACTED\])\S+", re.IGNORECASE),
    re.compile(r"postgres(?:ql)?(?:\+\w+)?://\S+", re.IGNORECASE),
    re.compile(r"\[SQL:.*?\]", re.IGNORECASE | re.DOTALL),
    re.compile(
        r"\b(?:api[_-]?key|password|passwd|secret|token)\s*[:=]\s*"
        r"(?!\[REDACTED\])['\"]?[^\s,'\";}\]]+",
        re.IGNORECASE,
    ),
)


def assert_no_sensitive_error_leakage(
    test_case: unittest.TestCase,
    result: AgentOutput,
) -> None:
    """Assert summary and error messages do not expose secrets, DSNs, or raw SQL."""
    texts = [result.summary] + [err.message for err in result.errors]
    for text in texts:
        for pattern in _SENSITIVE_ERROR_PATTERNS:
            test_case.assertIsNone(
                pattern.search(text),
                f"Sensitive pattern {pattern.pattern!r} leaked in: {text!r}",
            )


def assert_valid_agent_output(
    test_case: unittest.TestCase,
    result: AgentOutput,
    *,
    expected_request_id: str,
    expected_task_id: str,
    expected_status: str,
    expected_agent_name: str = "inventory_agent",
    expected_error_code: Optional[str] = None,
    check_sensitive_leakage: bool = False,
) -> AgentOutput:
    """
    Validate that an InventoryAgent return value strictly conforms to
    app/contracts/agent_output.py.
    """
    test_case.assertIsInstance(result, AgentOutput)
    validated = AgentOutput.model_validate(result.model_dump())

    test_case.assertIn(result.status, VALID_AGENT_STATUSES)
    test_case.assertEqual(result.status, expected_status)
    test_case.assertEqual(result.request_id, expected_request_id)
    test_case.assertEqual(result.task_id, expected_task_id)
    test_case.assertEqual(result.agent_name, expected_agent_name)

    test_case.assertIsInstance(result.summary, str)
    test_case.assertTrue(result.summary.strip())
    test_case.assertIsInstance(result.data, dict)
    test_case.assertIsInstance(result.metrics, dict)

    test_case.assertIsInstance(result.findings, list)
    for finding in result.findings:
        test_case.assertIsInstance(finding, Finding)

    test_case.assertIsInstance(result.assumptions, list)
    for assumption in result.assumptions:
        test_case.assertIsInstance(assumption, str)

    test_case.assertIsInstance(result.risks, list)
    for risk in result.risks:
        test_case.assertIsInstance(risk, str)

    test_case.assertIsInstance(result.recommendations, list)
    for recommendation in result.recommendations:
        test_case.assertIsInstance(recommendation, Recommendation)

    test_case.assertIsInstance(result.errors, list)
    for error in result.errors:
        test_case.assertIsInstance(error, AgentError)
        test_case.assertIsInstance(error.code, str)
        test_case.assertTrue(error.code.strip())
        test_case.assertIsInstance(error.message, str)
        test_case.assertTrue(error.message.strip())

    if expected_status == "completed":
        test_case.assertEqual(result.errors, [])
    elif expected_status == "failed":
        test_case.assertGreater(len(result.errors), 0)

    if expected_error_code is not None:
        test_case.assertGreater(len(result.errors), 0)
        test_case.assertIn(
            expected_error_code,
            [error.code for error in result.errors],
        )

    if check_sensitive_leakage:
        assert_no_sensitive_error_leakage(test_case, result)

    return validated
