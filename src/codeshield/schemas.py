"""Pydantic models for the execution engine."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

_SAFE_PACKAGE_SPEC_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*"
    r"(?:\[[A-Za-z0-9._,-]+\])?"
    r"(?:\s*(?:===|==|~=|!=|<=|>=|<|>)\s*[A-Za-z0-9._*+!-]+"
    r"(?:\s*,\s*(?:===|==|~=|!=|<=|>=|<|>)\s*[A-Za-z0-9._*+!-]+)*)?$"
)
_BLOCKED_ENV_VARS: frozenset[str] = frozenset({
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "PYTHONDEBUG",
    "PYTHONEXECUTABLE",
    "PYTHONHOME",
    "PYTHONINSPECT",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONUSERBASE",
    "VIRTUAL_ENV",
})
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset({
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


def validate_safe_filename(value: str, *, label: str = "file_name") -> str:
    """Validate that ``value`` is a single relative file or directory name."""
    if not value or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must not be empty or have surrounding whitespace.")
    if "\x00" in value or "/" in value or "\\" in value or ":" in value:
        raise ValueError(f"{label} must be a plain relative name without path separators.")
    if value in {".", ".."} or value.endswith("."):
        raise ValueError(f"{label} must not be '.', '..' or end with a dot.")
    stem = value.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"{label} uses a reserved OS device name: {value!r}")
    candidate = Path(value)
    if candidate.is_absolute() or candidate.name != value:
        raise ValueError(f"{label} must not escape the sandbox workspace.")
    return value


def validate_package_specifier(spec: str) -> str:
    """Validate a PyPI package specifier to prevent CLI flag or path injection."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Package specifier must not be empty.")
    if cleaned.startswith("-"):
        raise ValueError(f"Package specifier must not start with '-': {cleaned!r}")
    if any(ch in cleaned for ch in ("\x00", "\n", "\r", "/", "\\", "@")) or "://" in cleaned:
        raise ValueError(f"Unsafe package specifier is not allowed: {cleaned!r}")
    if not _SAFE_PACKAGE_SPEC_RE.match(cleaned):
        raise ValueError(f"Invalid PyPI package specifier: {cleaned!r}")
    return cleaned


class CodeExecutionRequest(BaseModel):
    """Request to execute a piece of Python code safely."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str = Field(..., min_length=1, description="Python source code to execute.")
    timeout_seconds: float = Field(
        default=60.0,
        gt=0.0,
        le=3600.0,
        description="Maximum execution time in seconds.",
    )
    requirements: list[str] = Field(
        default_factory=list,
        description="Optional list of PyPI packages to install in the sandbox.",
    )
    file_name: str | None = Field(
        default=None,
        description="Optional file name used when persisting code in the sandbox.",
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        description="Optional explicit environment variables passed to the sandboxed script.",
    )

    @field_validator("code")
    @classmethod
    def _code_must_be_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Code must contain non-whitespace characters.")
        return value

    @field_validator("file_name")
    @classmethod
    def _validate_file_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_safe_filename(value, label="file_name")

    @field_validator("requirements")
    @classmethod
    def _validate_requirements(cls, values: list[str]) -> list[str]:
        return [validate_package_specifier(item) for item in values]

    @field_validator("env")
    @classmethod
    def _validate_env(cls, values: dict[str, str]) -> dict[str, str]:
        sanitized: dict[str, str] = {}
        for key, val in values.items():
            if not key or "=" in key or "\x00" in key:
                raise ValueError(f"Invalid environment variable name: {key!r}")
            if key.upper() in _BLOCKED_ENV_VARS:
                raise ValueError(f"Restricted environment variable is not allowed: {key!r}")
            if "\x00" in val:
                raise ValueError(f"Environment variable {key!r} contains NUL byte.")
            sanitized[key] = val
        return sanitized


class ExecutionResult(BaseModel):
    """Result of an isolated code execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stdout: str = Field(default="", description="Captured standard output.")
    stderr: str = Field(default="", description="Captured standard error.")
    exit_code: int | None = Field(
        default=None,
        description="Process exit code; None if the process did not terminate normally.",
    )
    duration_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="Total wall-clock execution time in seconds.",
    )
    silent_failure_detected: bool = Field(
        default=False,
        description="True when exit_code is 0 but suspicious patterns were detected in output.",
    )
    timed_out: bool = Field(
        default=False,
        description="True when the process was terminated due to timeout.",
    )
    output_truncated: bool = Field(
        default=False,
        description="True when stdout or stderr exceeded the configured byte limit.",
    )


class ErrorDiagnosis(BaseModel):
    """Structured diagnosis extracted from a runtime traceback."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    error_type: str = Field(..., description="Exception class name, e.g. NameError.")
    root_cause_line: int | None = Field(
        default=None,
        description="Line number in the original source where the failure originated.",
    )
    message: str = Field(default="", description="Exception message or human-readable summary.")
    context: list[str] = Field(
        default_factory=list,
        description="Surrounding source lines for the failing line, if available.",
    )


class PatchProposal(BaseModel):
    """A validated patch proposal ready to be applied to a source file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    file_path: Path = Field(..., description="Target source file in the sandbox.")
    patched_code: str = Field(..., description="Proposed replacement source code.")
    is_syntax_valid: bool = Field(
        default=False,
        description="True when the patched code passed AST validation.",
    )
    diagnosis: ErrorDiagnosis | None = Field(
        default=None,
        description="Diagnosis that motivated the patch.",
    )


class ValidationReport(BaseModel):
    """Report produced by static AST validation."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    is_valid: bool = Field(..., description="True when no syntax or safety violations were found.")
    violations: list[str] = Field(
        default_factory=list,
        description="Human-readable list of syntax and safety violations.",
    )
    exception: SyntaxError | None = Field(
        default=None,
        description="Original SyntaxError instance, if any.",
    )

    def model_post_init(self, __context: Any) -> None:  # noqa: N807
        """Ensure is_valid remains consistent with the violations list."""
        if self.is_valid and self.violations:
            object.__setattr__(self, "is_valid", False)
        elif not self.is_valid and not self.violations and self.exception is None:
            object.__setattr__(self, "is_valid", True)
