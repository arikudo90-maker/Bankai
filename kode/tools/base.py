"""Tool primitives: results, execution context, path guards."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ToolError(Exception):
    pass


@dataclass
class ToolResult:
    ok: bool
    content: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecContext:
    root: Path
    allow_outside: bool = False
    shell_timeout: int = 120
    max_tool_output: int = 60_000
    state: dict[str, Any] = field(default_factory=dict)


class Tool:
    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {"type": "object", "properties": {}}
    read_only: bool = False

    def run(self, args: dict[str, Any], ctx: ExecContext) -> ToolResult:
        raise NotImplementedError

    def is_dangerous(self, args: dict[str, Any]) -> bool:
        return False

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def require(args: dict, key: str, kind: type = str):
    value = args.get(key)
    if value is None or (kind is str and not str(value).strip()):
        raise ToolError(f"Argumen '{key}' wajib diisi.")
    if kind is not str:
        try:
            return kind(value)
        except (TypeError, ValueError) as exc:
            raise ToolError(f"Argumen '{key}' harus {kind.__name__}.") from exc
    return str(value)


def optional_int(args: dict, key: str, default: int) -> int:
    value = args.get(key)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def optional_bool(args: dict, key: str, default: bool = False) -> bool:
    value = args.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def resolve_path(ctx: ExecContext, raw: str) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(raw)))
    candidate = path if path.is_absolute() else ctx.root / path
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise ToolError(f"Path tidak valid: {raw} ({exc})") from exc

    if ctx.allow_outside:
        return resolved

    root_norm = os.path.normcase(str(ctx.root))
    cand_norm = os.path.normcase(str(resolved))
    if cand_norm != root_norm and not cand_norm.startswith(root_norm + os.sep):
        raise ToolError(
            f"Path '{raw}' berada di luar workspace ({ctx.root}). "
            "Akses ditolak; gunakan path relatif di dalam workspace."
        )
    return resolved


def relative(ctx: ExecContext, path: Path) -> str:
    try:
        return str(path.relative_to(ctx.root)).replace("\\", "/")
    except ValueError:
        return str(path)


def truncate(text: str, limit: int, note: str = "…[dipotong]") -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n{note} ({len(text) - limit} karakter tersisa)"
