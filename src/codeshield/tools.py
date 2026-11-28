# ruff: noqa: UP045
"""Universal agent tool wrapper for CodeShield.

The function returned by ``create_code_execution_tool`` can be registered as a
tool in any agent framework (LangChain, CrewAI, Google Gen AI, etc.). It runs
the provided Python source inside a self-healing sandbox and returns either the
stdout or a structured error report.

Annotations in this module are intentionally *not* postponed: agent SDKs such as
``google-genai`` introspect ``execute_python_code.__annotations__`` at runtime to
build the function-calling schema, and string annotations break that conversion.
"""

import logging
import tempfile
from collections.abc import Callable
from typing import Optional

from codeshield.environment import SandboxError
from codeshield.loop import SelfHealingEngine, SelfHealingError
from codeshield.runner import SubprocessRunnerError
from codeshield.schemas import ErrorDiagnosis

logger = logging.getLogger(__name__)


def _sanitize_error_message(message: str, workspace: str | None = None) -> str:
    """Redact host workspace and temp directory prefixes before surfacing errors."""
    if workspace:
        message = message.replace(workspace, "<sandbox>")
    temp_root = tempfile.gettempdir()
    if temp_root:
        message = message.replace(temp_root, "<sandbox_tmp>")
    return message


def create_code_execution_tool(
    engine: Optional[SelfHealingEngine] = None,
    patch_generator: Optional[Callable[[str, ErrorDiagnosis], Optional[str]]] = None,
) -> Callable[[str], str]:
    """Return a drop-in ``execute_python_code(code: str) -> str`` tool.

    Args:
        engine: Optional ``SelfHealingEngine`` instance. When ``None``, a fresh
            engine is created for each tool call.
        patch_generator: Optional custom patcher ``(code, diagnosis) -> patched``
            forwarded to ``SelfHealingEngine`` when ``engine`` is not provided.

    Returns:
        A callable ready to be registered as an agent tool.
    """

    def execute_python_code(code: str) -> str:
        """Execute Python code in an isolated, self-healing sandbox.

        Use this tool to run numerical, statistical or data-processing
        computations that cannot be done directly in the conversation.

        Args:
            code: A valid Python script as a string.

        Returns:
            The stdout of the script if execution succeeds, or a structured
            error report if it fails after all self-healing attempts.
        """
        _engine = engine or SelfHealingEngine(patch_generator=patch_generator)
        workspace_str = str(_engine._sandbox.workspace)
        try:
            with _engine:
                result, diagnosis = _engine.run(code)
        except (SelfHealingError, SandboxError, SubprocessRunnerError, ValueError) as exc:
            logger.warning("Code execution tool failed: %s", exc)
            safe_msg = _sanitize_error_message(str(exc), workspace_str)
            return f"error_type: {type(exc).__name__}\nmessage: {safe_msg}"

        if (
            result.exit_code == 0
            and not result.silent_failure_detected
            and not result.timed_out
        ):
            return result.stdout.strip()

        report: list[str] = ["The Python script did not execute successfully."]
        if diagnosis is not None:
            report.append(f"error_type: {diagnosis.error_type}")
            if diagnosis.root_cause_line is not None:
                report.append(f"root_cause_line: {diagnosis.root_cause_line}")
            if diagnosis.message:
                safe_diag = _sanitize_error_message(diagnosis.message, workspace_str)
                report.append(f"message: {safe_diag}")
        if result.stderr.strip():
            safe_stderr = _sanitize_error_message(result.stderr.strip(), workspace_str)
            report.append(f"stderr: {safe_stderr}")
        if result.timed_out:
            report.append("timed_out: true")
        if result.silent_failure_detected:
            report.append("silent_failure_detected: true")
        if result.output_truncated:
            report.append("output_truncated: true")

        return "\n".join(report)

    return execute_python_code
