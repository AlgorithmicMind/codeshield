"""Static syntax and safety analysis using only the standard ``ast`` module."""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass, field

from codeshield.schemas import ValidationReport

logger = logging.getLogger(__name__)


# Parametrizable functions considered dangerous when invoked directly.
_DANGEROUS_NAMES: frozenset[str] = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "os.system",
    "subprocess.call",
    "subprocess.run",
    "subprocess.Popen",
})
_BLOCKED_MODULES: frozenset[str] = frozenset({
    "subprocess",
    "_posixsubprocess",
    "pty",
    "commands",
    "popen2",
    "posix",
    "nt",
    "_winapi",
    "ctypes",
    "_ctypes",
    "cffi",
    "builtins",
    "__builtin__",
    "importlib",
    "runpy",
    "code",
    "codeop",
    "marshal",
    "pickle",
    "_pickle",
    "shelve",
    "shutil",
    "signal",
    "socket",
    "multiprocessing",
    "webbrowser",
    "pdb",
    "bdb",
})
_BLOCKED_OS_ATTRS: frozenset[str] = frozenset({
    "system",
    "popen",
    "fork",
    "forkpty",
    "kill",
    "killpg",
    "execv",
    "execl",
    "execve",
    "execvp",
    "execvpe",
    "execlp",
    "execle",
    "execlpe",
    "spawnl",
    "spawnle",
    "spawnlp",
    "spawnlpe",
    "spawnv",
    "spawnve",
    "spawnvp",
    "spawnvpe",
    "posix_spawn",
    "posix_spawnp",
    "startfile",
    "remove",
    "unlink",
    "rmdir",
    "removedirs",
    "rename",
    "replace",
    "chmod",
    "chown",
    "symlink",
    "link",
    "putenv",
    "unsetenv",
    "getenv",
    "getenvb",
    "environ",
    "environb",
})
_BLOCKED_SYS_ATTRS: frozenset[str] = frozenset({
    "modules",
    "_getframe",
    "settrace",
    "setprofile",
    "addaudithook",
})
_BLOCKED_BUILTINS: frozenset[str] = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
})
_BLOCKED_DUNDER_ATTRS: frozenset[str] = frozenset({
    "__builtins__",
    "__import__",
    "__globals__",
    "__locals__",
    "__code__",
    "__closure__",
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__class__",
    "__dict__",
    "__getattribute__",
    "__reduce__",
    "__reduce_ex__",
})
_GENERIC_EXCEPTIONS: frozenset[str] = frozenset({"Exception", "BaseException"})


@dataclass
class _SafetyContext:
    """Mutable collector used by the AST visitor."""

    violations: list[str] = field(default_factory=list)
    line_numbers: dict[int, str] = field(default_factory=dict)

    def add_violation(self, message: str, *, line: int | None = None) -> None:
        """Append a unique violation with an optional source line hint."""
        if line is not None:
            message = f"Line {line}: {message}"
        if message not in self.violations:
            self.violations.append(message)


class _SafetyVisitor(ast.NodeVisitor):
    """AST visitor that flags generic exception handlers, unsafe imports and dangerous calls."""

    def __init__(self, context: _SafetyContext) -> None:
        self._context = context
        self._module_aliases: dict[str, str] = {}
        self._symbol_aliases: dict[str, str] = {}
        self._call_func_ids: set[int] = set()

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        """Detect imports of blocked modules and record aliases."""
        for alias in node.names:
            root_mod = alias.name.split(".")[0]
            if alias.name in _BLOCKED_MODULES or root_mod in _BLOCKED_MODULES:
                self._context.add_violation(
                    f"Importing blocked module ``{alias.name}`` is not allowed",
                    line=node.lineno,
                )
            local_name = alias.asname or root_mod
            mapped_target = alias.name if alias.asname else root_mod
            self._module_aliases[local_name] = mapped_target
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        """Detect unsafe ``from ... import ...`` statements and record aliases."""
        mod = node.module or ""
        root_mod = mod.split(".")[0]
        if mod in _BLOCKED_MODULES or root_mod in _BLOCKED_MODULES:
            self._context.add_violation(
                f"Importing from blocked module ``{mod}`` is not allowed",
                line=node.lineno,
            )

        for alias in node.names:
            if alias.name == "*":
                if root_mod in {"os", "sys", "builtins"} or root_mod in _BLOCKED_MODULES:
                    self._context.add_violation(
                        f"Wildcard import from ``{mod}`` is not allowed",
                        line=node.lineno,
                    )
                continue

            if root_mod == "os" and alias.name in _BLOCKED_OS_ATTRS:
                self._context.add_violation(
                    f"Importing dangerous ``os.{alias.name}`` is not allowed",
                    line=node.lineno,
                )
            elif root_mod == "sys" and alias.name in _BLOCKED_SYS_ATTRS:
                self._context.add_violation(
                    f"Importing restricted ``sys.{alias.name}`` is not allowed",
                    line=node.lineno,
                )
            elif mod in {"builtins", "__builtins__"} and alias.name in _BLOCKED_BUILTINS:
                self._context.add_violation(
                    f"Importing dangerous builtin ``{alias.name}`` is not allowed",
                    line=node.lineno,
                )

            local_name = alias.asname or alias.name
            self._symbol_aliases[local_name] = f"{mod}.{alias.name}" if mod else alias.name

        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802
        """Track simple variable aliasing of dangerous symbols or modules."""
        self._record_assignment_alias(node.targets, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:  # noqa: N802
        """Track annotated variable aliasing of dangerous symbols or modules."""
        if node.value is not None:
            self._record_assignment_alias([node.target], node.value)
        self.generic_visit(node)

    def _record_assignment_alias(self, targets: list[ast.expr], value: ast.expr) -> None:
        resolved = self._resolve_name(value)
        if not resolved:
            return
        if (
            self._is_dangerous_call_name(resolved)
            or self._is_restricted_reference(resolved)
            or resolved in {"os", "sys", "builtins"}
        ):
            for target in targets:
                if isinstance(target, ast.Name):
                    self._symbol_aliases[target.id] = resolved

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:  # noqa: N802
        """Detect overly broad exception handlers."""
        self._check_generic_except(node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        """Detect dangerous parametrizable or aliased function calls."""
        self._call_func_ids.add(id(node.func))
        self._check_dangerous_call(node)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:  # noqa: N802
        """Detect dangerous dunder reflection and restricted module attributes."""
        if node.attr in _BLOCKED_DUNDER_ATTRS:
            self._context.add_violation(
                f"Access to restricted attribute ``{node.attr}`` is not allowed",
                line=node.lineno,
            )

        if id(node) not in self._call_func_ids:
            resolved = self._resolve_name(node)
            if self._is_restricted_reference(resolved):
                self._context.add_violation(
                    f"Access to restricted attribute ``{resolved}`` is not allowed",
                    line=node.lineno,
                )

        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:  # noqa: N802
        """Detect direct references to blocked reflection dunders."""
        if node.id in _BLOCKED_DUNDER_ATTRS:
            self._context.add_violation(
                f"Access to restricted name ``{node.id}`` is not allowed",
                line=node.lineno,
            )
        self.generic_visit(node)

    def _check_generic_except(self, node: ast.ExceptHandler) -> None:
        """Flag ``except:``, ``except Exception:`` and ``except BaseException:``."""
        if node.type is None:
            self._context.add_violation(
                "Bare ``except:`` clause is not allowed because it catches all exceptions",
                line=node.lineno,
            )
            return

        candidates = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
        for candidate in candidates:
            name = self._resolve_name(candidate)
            if name in _GENERIC_EXCEPTIONS or name.removeprefix("builtins.") in _GENERIC_EXCEPTIONS:
                self._context.add_violation(
                    f"Overly generic exception handler ``except {name}:`` is not allowed",
                    line=node.lineno,
                )

    def _check_dangerous_call(self, node: ast.Call) -> None:
        """Flag direct or aliased calls to dangerous functions."""
        name = self._resolve_name(node.func)
        if self._is_dangerous_call_name(name):
            self._context.add_violation(
                f"Dangerous parametrizable function call ``{name}()`` is not allowed",
                line=node.lineno,
            )

    @staticmethod
    def _is_dangerous_call_name(name: str) -> bool:
        if not name:
            return False
        if name in _DANGEROUS_NAMES or name in _BLOCKED_BUILTINS:
            return True
        if name.startswith("builtins.") and name.removeprefix("builtins.") in _BLOCKED_BUILTINS:
            return True
        if name.startswith("os.") and name.split(".", 1)[1] in _BLOCKED_OS_ATTRS:
            return True
        if name.startswith("sys.") and name.split(".", 1)[1] in _BLOCKED_SYS_ATTRS:
            return True
        return name.split(".")[0] in _BLOCKED_MODULES

    @staticmethod
    def _is_restricted_reference(name: str) -> bool:
        if not name:
            return False
        if name.startswith("sys.") and name.split(".", 1)[1].split(".")[0] in _BLOCKED_SYS_ATTRS:
            return True
        if name.startswith("os.") and name.split(".", 1)[1] in _BLOCKED_OS_ATTRS:
            return True
        if name.startswith("builtins.") and name.removeprefix("builtins.") in _BLOCKED_BUILTINS:
            return True
        return name.split(".")[0] in _BLOCKED_MODULES

    def _resolve_name(self, node: ast.AST | None) -> str:
        """Resolve a dotted AST name while expanding module and symbol aliases."""
        raw = self._name_from_node(node)
        if not raw:
            return ""
        parts = raw.split(".")
        head = parts[0]
        if head in self._symbol_aliases:
            parts[0] = self._symbol_aliases[head]
        elif head in self._module_aliases:
            parts[0] = self._module_aliases[head]
        return ".".join(parts)

    @staticmethod
    def _name_from_node(node: ast.AST | None) -> str:
        """Return a best-effort dotted name for an AST node."""
        if node is None:
            return ""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = _SafetyVisitor._name_from_node(node.value)
            return f"{parent}.{node.attr}" if parent else node.attr
        if isinstance(node, ast.Subscript):
            return _SafetyVisitor._name_from_node(node.value)
        return ""


def _lines_from_source(code: str) -> dict[int, str]:
    """Map 1-indexed line numbers to stripped source lines."""
    return {idx + 1: line for idx, line in enumerate(code.splitlines())}


def validate_syntax_and_safety(code: str) -> ValidationReport:
    """Validate ``code`` using the standard ``ast`` module.

    The validation detects:
    - Syntax errors raised by ``ast.parse``.
    - Bare ``except:`` clauses and handlers using ``Exception``/``BaseException``.
    - Imports of blocked system/FFI/serialization/reflection modules.
    - Direct, aliased, or assigned calls to dangerous builtins and ``os``/``sys`` APIs.
    - Access to reflection dunder attributes (e.g. ``__builtins__``, ``__subclasses__``).

    Args:
        code: Python source code to validate.

    Returns:
        A ``ValidationReport`` containing the result and any violations.
    """
    lines = _lines_from_source(code)
    try:
        tree = ast.parse(code, filename="<dynamic>", mode="exec")
    except SyntaxError as exc:
        location = f"line {exc.lineno}" if exc.lineno else "unknown location"
        text = lines.get(exc.lineno, "") if exc.lineno else ""
        pointer = f"\n{text}\n{' ' * ((exc.offset or 1) - 1)}^" if exc.offset and text else ""
        message = f"SyntaxError at {location}: {exc.msg}{pointer}"
        logger.debug("Syntax validation failed: %s", message)
        return ValidationReport(
            is_valid=False,
            violations=[message],
            exception=exc,
        )

    context = _SafetyContext(line_numbers=lines)
    visitor = _SafetyVisitor(context)
    visitor.visit(tree)

    is_valid = not context.violations
    logger.debug(
        "Safety validation completed: %d violation(s) found.",
        len(context.violations),
    )
    return ValidationReport(
        is_valid=is_valid,
        violations=context.violations,
        exception=None,
    )


__all__: list[str] = ["validate_syntax_and_safety"]
