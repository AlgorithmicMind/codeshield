"""Security and stability regression tests for CodeShield."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from codeshield import (
    DEFAULT_GEMINI_MODEL,
    ASTSecurityError,
    CodeExecutionRequest,
    ErrorDiagnosis,
    GeminiPatchGenerator,
    SandboxError,
    SandboxManager,
    SelfHealingEngine,
    SubprocessRunner,
    SubprocessRunnerError,
    TracebackClassifier,
    create_code_execution_tool,
    validate_syntax_and_safety,
)
from codeshield.cli import main as cli_main


@pytest.fixture(scope="module")
def shared_sandbox() -> SandboxManager:
    """Provide a module-scoped sandbox so subprocess security tests run fast."""
    sandbox = SandboxManager()
    sandbox.create()
    try:
        yield sandbox
    finally:
        sandbox.cleanup()


def test_default_gemini_model_is_centralized() -> None:
    """The package root exports the current default Gemini model constant."""
    assert DEFAULT_GEMINI_MODEL == "gemini-4-hydrogen"


def test_runner_does_not_leak_host_secrets_to_subprocess(
    shared_sandbox: SandboxManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host secrets in os.environ must never leak into the sandboxed process."""
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-gemini-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "super-secret-aws-key")
    monkeypatch.setenv("ALLOWED_CUSTOM_VAR", "visible-value")

    runner = SubprocessRunner(shared_sandbox, env_allowlist=["ALLOWED_CUSTOM_VAR"])
    code = (
        "import os\n"
        "print('GEMINI=' + str(os.environ.get('GEMINI_API_KEY')))\n"
        "print('AWS=' + str(os.environ.get('AWS_SECRET_ACCESS_KEY')))\n"
        "print('ALLOWED=' + str(os.environ.get('ALLOWED_CUSTOM_VAR')))\n"
        "print('EXPLICIT=' + str(os.environ.get('EXPLICIT_OPT_IN')))\n"
    )
    request = CodeExecutionRequest(
        code=code,
        env={"EXPLICIT_OPT_IN": "passed-explicitly"},
    )
    result = runner.run(request)

    assert result.exit_code == 0
    assert "GEMINI=None" in result.stdout
    assert "AWS=None" in result.stdout
    assert "ALLOWED=visible-value" in result.stdout
    assert "EXPLICIT=passed-explicitly" in result.stdout


def test_runner_isolates_cwd_to_sandbox_workspace(shared_sandbox: SandboxManager) -> None:
    """Sandboxed code runs inside the ephemeral workspace, not the host repo root."""
    runner = SubprocessRunner(shared_sandbox)
    result = runner.run("import os\nprint(os.getcwd())")

    assert result.exit_code == 0
    assert Path(result.stdout.strip()).resolve() == shared_sandbox.workspace.resolve()


def test_runner_redacts_host_workspace_path_from_stderr(
    shared_sandbox: SandboxManager,
) -> None:
    """Tracebacks in stderr do not leak host temp directory or username paths."""
    runner = SubprocessRunner(shared_sandbox)
    result = runner.run("raise RuntimeError('boom')")

    assert result.exit_code != 0
    assert "<sandbox>" in result.stderr
    assert str(shared_sandbox.workspace) not in result.stderr


def test_runner_caps_output_bytes_to_prevent_memory_dos(
    shared_sandbox: SandboxManager,
) -> None:
    """Excessive stdout is truncated cleanly with output_truncated=True."""
    runner = SubprocessRunner(shared_sandbox, max_output_bytes=256)
    result = runner.run("print('A' * 50000)")

    assert result.exit_code == 0
    assert result.output_truncated is True
    assert "output truncated" in result.stdout
    assert len(result.stdout.encode("utf-8")) < 1024


def test_runner_rejects_invalid_max_output_bytes(shared_sandbox: SandboxManager) -> None:
    """max_output_bytes must be strictly positive."""
    with pytest.raises(SubprocessRunnerError):
        SubprocessRunner(shared_sandbox, max_output_bytes=0)


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "../escape.py",
        "..\\escape.py",
        "/etc/passwd",
        "sub/script.py",
        "C:\\evil.py",
        ".",
        "..",
        "script.py.",
        "CON.py",
        "nul",
        "bad\x00.py",
    ],
)
def test_request_rejects_path_traversal_file_names(bad_name: str) -> None:
    """CodeExecutionRequest rejects unsafe file names that could escape workspace."""
    with pytest.raises(ValidationError):
        CodeExecutionRequest(code="print(1)", file_name=bad_name)


@pytest.mark.parametrize(
    "bad_req",
    [
        "",
        "--index-url=https://evil.example/simple",
        "-e .",
        "-r /etc/passwd",
        "git+https://github.com/org/repo.git",
        "pkg @ file:///etc/passwd",
        "../local_package",
        "bad/pkg",
        "pkg\n--extra-index-url=https://evil.example",
    ],
)
def test_request_rejects_unsafe_requirements(bad_req: str) -> None:
    """CodeExecutionRequest rejects pip flags, VCS URLs, and local paths."""
    with pytest.raises(ValidationError):
        CodeExecutionRequest(code="print(1)", requirements=[bad_req])


def test_request_accepts_valid_requirements_and_rejects_restricted_env() -> None:
    """Valid PEP 508 specifiers pass while interpreter-hijacking env vars fail."""
    req = CodeExecutionRequest(
        code="print(1)",
        requirements=["tenacity", "pydantic>=2.0,<3.0", "requests[socks]==2.31.0"],
        env={"SAFE_VAR": "1"},
    )
    assert len(req.requirements) == 3

    for restricted in ("LD_PRELOAD", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV"):
        with pytest.raises(ValidationError):
            CodeExecutionRequest(code="print(1)", env={restricted: "/evil"})


def test_sandbox_manager_rejects_traversal_and_unsafe_requirements_file(
    tmp_path: Path,
) -> None:
    """SandboxManager blocks traversal in venv_name/file_name and malicious req files."""
    with pytest.raises(SandboxError):
        SandboxManager(workspace=tmp_path, venv_name="../escape")

    sandbox = SandboxManager(workspace=tmp_path)
    with pytest.raises(SandboxError):
        sandbox.write_requirements_file(["tenacity"], file_name="../evil.txt")

    malicious_req = tmp_path / "bad_req.txt"
    malicious_req.write_text(
        "--index-url https://evil.example/simple\ntenacity\n",
        encoding="utf-8",
    )
    with pytest.raises(SandboxError):
        sandbox.install_requirements(malicious_req)


@pytest.mark.parametrize(
    "unsafe_snippet",
    [
        "import subprocess\nsubprocess.check_output(['id'])",
        "import os as o\no.system('echo hi')",
        "from os import popen as p\np('echo hi')",
        "from os import *",
        "import os\ns = os.system\ns('id')",
        "f = eval\nf('1 + 1')",
        "import os\nprint(os.environ)",
        "import os\nprint(os.getenv('GEMINI_API_KEY'))",
        "import os\nos.remove('x')",
        "import ctypes",
        "import importlib\nimportlib.import_module('os')",
        "import pickle",
        "import socket",
        "import shutil",
        "import builtins",
        "import sys\nprint(sys.modules['os'])",
        "import sys\nsys._getframe()",
        "().__class__.__bases__[0].__subclasses__()",
        "__import__('os')",
        "try:\n    x = 1\nexcept (ValueError, Exception):\n    pass",
    ],
)
def test_ast_gate_blocks_bypass_techniques(unsafe_snippet: str) -> None:
    """The static AST gate catches aliased, reflected, and module-level bypasses."""
    report = validate_syntax_and_safety(unsafe_snippet)
    assert not report.is_valid
    assert report.violations


def test_ast_gate_allows_safe_analytical_python() -> None:
    """Legitimate standard-library computation clears the hardened AST gate."""
    safe_code = (
        "import json\n"
        "import math\n"
        "import statistics\n"
        "import sys\n"
        "vals = [math.sqrt(x) for x in [4, 9, 16]]\n"
        "sys.stderr.write('note\\n')\n"
        "print(json.dumps({'mean': statistics.mean(vals)}))\n"
    )
    report = validate_syntax_and_safety(safe_code)
    assert report.is_valid
    assert report.violations == []


def test_engine_fails_closed_on_ast_violation_without_calling_patcher() -> None:
    """Static safety violations raise ASTSecurityError immediately without calling LLMs."""
    patcher = MagicMock(return_value="print('patched')")
    engine = SelfHealingEngine(patch_generator=patcher, use_llm=False)

    with pytest.raises(ASTSecurityError):
        engine.run("import os\nos.system('echo pwned')")

    patcher.assert_not_called()


def test_tool_redacts_paths_and_handles_ast_block() -> None:
    """Agent tool returns sanitized structured errors when AST blocks unsafe code."""
    tool = create_code_execution_tool(SelfHealingEngine(use_llm=False))
    output = tool("import os\nos.system('echo pwned')")

    assert "error_type: ASTSecurityError" in output


def test_classifier_rejects_injected_identifiers() -> None:
    """Extracted NameError/ImportError tokens must be valid Python identifiers."""
    classifier = TracebackClassifier()

    bad_name = ErrorDiagnosis(
        error_type="NameError",
        message="name 'x = 1; import os' is not defined",
    )
    kw_name = ErrorDiagnosis(
        error_type="NameError",
        message="name 'import' is not defined",
    )
    bad_mod = ErrorDiagnosis(
        error_type="ModuleNotFoundError",
        message="No module named 'os; rm -rf /'",
    )

    assert classifier.extract_missing_name(bad_name) is None
    assert classifier.extract_missing_name(kw_name) is None
    assert classifier.extract_missing_module(bad_mod) is None


def test_gemini_prompt_uses_delimiters_and_bounds_length() -> None:
    """Gemini prompt wraps untrusted content in tags and truncates giant payloads."""
    diagnosis = ErrorDiagnosis(
        error_type="ValueError",
        root_cause_line=1,
        message="M" * 5000,
        context=["1: print(1)"],
    )
    prompt = GeminiPatchGenerator._build_prompt("x = 1\n" * 5000, diagnosis)

    assert "<error_diagnosis>" in prompt
    assert "</error_diagnosis>" in prompt
    assert "<failing_code>" in prompt
    assert "</failing_code>" in prompt
    assert len(prompt) < 20_000


def test_cli_handles_security_block_and_invalid_inputs_gracefully(tmp_path: Path) -> None:
    """CLI returns exit code 1 cleanly for directories, bad timeouts, and blocked scripts."""
    assert cli_main(["run", str(tmp_path)]) == 1

    unsafe_script = tmp_path / "unsafe.py"
    unsafe_script.write_text("import os\nos.system('echo hi')", encoding="utf-8")

    assert cli_main(["run", str(unsafe_script), "--timeout", "0"]) == 1
    assert cli_main(["run", str(unsafe_script), "--timeout", "9999"]) == 1
    assert cli_main(["run", str(unsafe_script), "--no-llm"]) == 1
