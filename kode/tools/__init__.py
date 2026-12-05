"""Tool registry."""

from __future__ import annotations

from .base import ExecContext, Tool, ToolError, ToolResult
from .fs import EditFileTool, GlobTool, GrepTool, ListDirTool, ReadFileTool, WriteFileTool
from .misc import FinishTool, TodoWriteTool
from .shell import RunCommandTool

__all__ = [
    "ExecContext",
    "Tool",
    "ToolError",
    "ToolResult",
    "build_registry",
    "tool_schemas",
]


def build_registry() -> dict[str, Tool]:
    tools: list[Tool] = [
        ReadFileTool(),
        WriteFileTool(),
        EditFileTool(),
        ListDirTool(),
        GlobTool(),
        GrepTool(),
        RunCommandTool(),
        TodoWriteTool(),
        FinishTool(),
    ]
    return {tool.name: tool for tool in tools}


def tool_schemas(registry: dict[str, Tool]) -> list[dict]:
    return [tool.schema() for tool in registry.values()]
