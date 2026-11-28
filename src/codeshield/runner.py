"""Subprocess runner that executes Python code inside a ``uv`` sandbox."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import IO, Any

from codeshield.environment import SandboxError, SandboxManager
from codeshield.schemas import CodeExecutionRequest, ExecutionResult, validate_safe_filename

logger = logging.getLogger(__name__)


DEFAULT_TIMEOUT_SECONDS: float = 60.0
DEFAULT_MAX_OUTPUT_BYTES: int = 1_048_576
_TRUNCATION_MARKER = "\n... [output truncated] ...\n"
_SAFE_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "TERM",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "OS",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
)
_BLOCKED_INHERITED_VARS: frozenset[str] = frozenset({
    "VIRTUAL_ENV",
    "PYTHONDEBUG",
    "PYTHONEXECUTABLE",
    "PYTHONHOME",
    "PYTHONINSPECT",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONUSERBASE",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
})
DEFAULT_SILENT_PATTERNS: tuple[str, ...] = (
    r"empty\s+[Dd]ata[Ff]rame",
    r"all\s+[Nn]a[Nn]",
    r"Traceback",
    r"Pipeline\s+failed",
    r"[Ff]atal\s+[Ee]rror",
)


class SubprocessRunnerError(RuntimeError):
    """Raised when the runner cannot prepare or launch a code execution."""


class SubprocessRunner:
    """Execute Python source code in an isolated subprocess with streaming I/O."""

    def __init__(
        self,
        sandbox: SandboxManager,
        default_timeout: float = DEFAULT_TIMEOUT_SECONDS,
        silent_failure_patterns: Iterable[str] | None = None,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        env_allowlist: Iterable[str] | None = None,
    ) -> None:
        """Initialize the runner.

        Args:
            sandbox: ``SandboxManager`` that provides the isolated interpreter.
            default_timeout: Default execution timeout in seconds.
            silent_failure_patterns: Optional regex patterns used to detect silent
                failures inside process output.
            max_output_bytes: Maximum bytes retained per stream (stdout/stderr).
            env_allowlist: Optional host environment variable names explicitly
                allowed into the sandboxed subprocess.
        """
        if default_timeout <= 0:
            raise SubprocessRunnerError("default_timeout must be greater than 0")
        if max_output_bytes <= 0:
            raise SubprocessRunnerError("max_output_bytes must be greater than 0")

        self._sandbox = sandbox
        self._default_timeout = default_timeout
        self._max_output_bytes = max_output_bytes
        self._env_allowlist = tuple(
            key
            for key in (env_allowlist or ())
            if key and key.upper() not in _BLOCKED_INHERITED_VARS
        )
        self._silent_patterns = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in (silent_failure_patterns or DEFAULT_SILENT_PATTERNS)
        ]

    def run(
        self,
        request: CodeExecutionRequest | str,
        timeout: float | None = None,
    ) -> ExecutionResult:
        """Run ``request.code`` inside the sandbox and return the result.

        Args:
            request: Either a ``CodeExecutionRequest`` or a raw source string.
            timeout: Optional override for the execution timeout. Defaults to
                ``default_timeout`` or ``request.timeout_seconds`` when a request
                object is supplied.

        Returns:
            An ``ExecutionResult`` with captured output, timing and flags.

        Raises:
            SubprocessRunnerError: when the sandbox interpreter is missing.
        """
        if isinstance(request, str):
            request = CodeExecutionRequest(code=request)

        effective_timeout = timeout if timeout is not None else request.timeout_seconds
        if effective_timeout <= 0:
            raise SubprocessRunnerError("timeout must be greater than 0")

        file_name = request.file_name or "script.py"
        script_path = self._resolve_script_path(file_name)

        try:
            script_path.write_text(request.code, encoding="utf-8")
        except OSError as exc:
            raise SubprocessRunnerError(f"Failed to write script to {script_path}: {exc}") from exc

        if not self._sandbox.python_executable.exists():
            raise SubprocessRunnerError(
                f"Sandbox interpreter not found at {self._sandbox.python_executable}"
            )

        self._install_requirements_if_needed(request.requirements)

        sandbox_tmp = self._sandbox.workspace / ".tmp"
        sandbox_tmp.mkdir(parents=True, exist_ok=True)

        cmd = [str(self._sandbox.python_executable), str(script_path)]
        env = self._build_environment(extra_env=request.env, temp_dir=sandbox_tmp)

        logger.info("Executing %s with timeout %.1fs", script_path.name, effective_timeout)
        return self._run_subprocess(cmd, env, effective_timeout)

    def _resolve_script_path(self, file_name: str) -> Path:
        """Validate ``file_name`` and ensure it resolves inside the sandbox workspace."""
        try:
            safe_name = validate_safe_filename(file_name, label="file_name")
        except ValueError as exc:
            raise SubprocessRunnerError(str(exc)) from exc

        workspace_root = self._sandbox.workspace.resolve()
        candidate = (self._sandbox.workspace / safe_name).resolve()
        if not candidate.is_relative_to(workspace_root):
            raise SubprocessRunnerError(f"Script path escapes sandbox workspace: {file_name!r}")
        return self._sandbox.workspace / safe_name

    def _install_requirements_if_needed(self, packages: list[str]) -> None:
        """Install requested packages in the sandbox before execution."""
        if not packages:
            return
        try:
            self._sandbox.install_requirements(packages)
        except SandboxError as exc:
            raise SubprocessRunnerError(f"Failed to install requirements: {exc}") from exc

    def _build_environment(
        self,
        extra_env: Mapping[str, str] | None = None,
        temp_dir: Path | None = None,
    ) -> dict[str, str]:
        """Build a minimal allowlisted environment for the sandboxed subprocess.

        Unlike copying ``os.environ``, this prevents host secrets (API keys,
        cloud credentials, database URLs) from leaking into executed code.
        """
        env: dict[str, str] = {}
        allowed_keys = (*_SAFE_ENV_ALLOWLIST, *self._env_allowlist)
        for key in allowed_keys:
            if key.upper() in _BLOCKED_INHERITED_VARS:
                continue
            value = os.environ.get(key)
            if value is not None:
                env[key] = value

        if temp_dir is not None:
            temp_str = str(temp_dir)
            env["TEMP"] = temp_str
            env["TMP"] = temp_str
            env["TMPDIR"] = temp_str

        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        if extra_env:
            for key, value in extra_env.items():
                if key.upper() in _BLOCKED_INHERITED_VARS:
                    raise SubprocessRunnerError(
                        f"Restricted environment variable is not allowed: {key!r}"
                    )
                env[key] = value

        return env

    def _run_subprocess(
        self,
        cmd: list[str],
        env: dict[str, str],
        timeout: float,
    ) -> ExecutionResult:
        """Launch the process, stream bounded I/O, enforce timeout and return result."""
        start = time.monotonic()
        popen_kwargs: dict[str, Any] = {
            "cwd": self._sandbox.workspace,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "env": env,
        }
        if sys.platform.startswith("win"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        try:
            process = subprocess.Popen(cmd, **popen_kwargs)
        except OSError as exc:
            raise SubprocessRunnerError(f"Failed to start subprocess: {exc}") from exc

        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []
        stdout_truncated = [False]
        stderr_truncated = [False]
        max_bytes = self._max_output_bytes

        def reader(pipe: IO[str], sink: list[str], truncated_flag: list[bool]) -> None:
            """Read bounded chunks from a pipe without exhausting host memory."""
            retained_bytes = 0
            try:
                while True:
                    chunk = pipe.read(4096)
                    if not chunk:
                        break
                    if truncated_flag[0]:
                        continue
                    encoded = chunk.encode("utf-8", errors="replace")
                    remaining = max_bytes - retained_bytes
                    if len(encoded) <= remaining:
                        sink.append(chunk)
                        retained_bytes += len(encoded)
                    else:
                        if remaining > 0:
                            sink.append(encoded[:remaining].decode("utf-8", errors="ignore"))
                        sink.append(_TRUNCATION_MARKER)
                        retained_bytes = max_bytes
                        truncated_flag[0] = True
            except Exception as exc:  # noqa: BLE001
                logger.debug("Stream reader terminated: %s", exc)
            finally:
                with contextlib.suppress(OSError):
                    pipe.close()

        stdout_thread = threading.Thread(
            target=reader,
            args=(process.stdout, stdout_chunks, stdout_truncated),
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=reader,
            args=(process.stderr, stderr_chunks, stderr_truncated),
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()

        timed_out = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            logger.warning("Process exceeded timeout %.1fs; terminating process tree", timeout)
            self._terminate_process(process)

        # Give the reader threads a short grace period to flush remaining bytes.
        stdout_thread.join(timeout=1.0)
        stderr_thread.join(timeout=1.0)

        duration = time.monotonic() - start
        stdout = "".join(stdout_chunks)
        stderr = self._redact_workspace_paths("".join(stderr_chunks))

        exit_code = process.returncode
        if exit_code is None:
            exit_code = -1

        silent_failure = self._detect_silent_failure(exit_code, stdout, stderr)
        output_truncated = stdout_truncated[0] or stderr_truncated[0]

        return ExecutionResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            duration_seconds=round(duration, 6),
            silent_failure_detected=silent_failure,
            timed_out=timed_out,
            output_truncated=output_truncated,
        )

    def _redact_workspace_paths(self, text: str) -> str:
        """Replace host workspace paths in stderr with a neutral placeholder."""
        if not text:
            return text
        for prefix in {str(self._sandbox.workspace), str(self._sandbox.workspace.resolve())}:
            if prefix:
                text = text.replace(prefix, "<sandbox>")
        return text

    def _terminate_process(self, process: subprocess.Popen[str]) -> None:
        """Terminate the entire process tree gracefully and kill if still alive."""
        if sys.platform.startswith("win"):
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                    capture_output=True,
                    check=False,
                    timeout=5.0,
                )
            with contextlib.suppress(OSError):
                process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=2.0)
            return

        try:
            os.killpg(process.pid, signal.SIGTERM)
        except OSError:
            with contextlib.suppress(OSError):
                process.terminate()

        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                with contextlib.suppress(OSError):
                    process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=2.0)

    def _detect_silent_failure(self, exit_code: int, stdout: str, stderr: str) -> bool:
        """Return ``True`` when a zero exit code hides suspicious output patterns."""
        if exit_code != 0:
            return False

        combined = f"{stdout}\n{stderr}"
        return any(pattern.search(combined) for pattern in self._silent_patterns)
