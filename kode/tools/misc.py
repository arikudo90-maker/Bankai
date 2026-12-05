"""Planning and completion tools."""

from __future__ import annotations

from .base import ExecContext, Tool, ToolError, ToolResult

_MARKS = {"completed": "[x]", "in_progress": "[~]", "pending": "[ ]"}


class TodoWriteTool(Tool):
    name = "todo_write"
    read_only = True  # in-memory plan; no approval needed
    description = (
        "Create or replace the task plan. Use it for any task with 3+ steps. "
        "Each item needs content and status (pending | in_progress | completed). "
        "Keep exactly one item in_progress while working; mark items completed immediately. "
        "The plan is echoed back so you can track progress."
    )
    parameters = {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": "Full replacement list of tasks.",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                    },
                    "required": ["content", "status"],
                },
            }
        },
        "required": ["todos"],
    }

    def run(self, args, ctx) -> ToolResult:
        todos = args.get("todos")
        if not isinstance(todos, list) or not todos:
            raise ToolError("'todos' harus berupa list tidak kosong.")
        clean = []
        for item in todos:
            if not isinstance(item, dict):
                raise ToolError("Setiap todo harus object {content, status}.")
            content = str(item.get("content") or "").strip()
            status = str(item.get("status") or "pending").strip().lower()
            if not content:
                raise ToolError("Todo tanpa 'content'.")
            if status not in _MARKS:
                status = "pending"
            clean.append({"content": content, "status": status})
        ctx.state["todos"] = clean
        lines = [f"{_MARKS[t['status']]} {i + 1}. {t['content']}" for i, t in enumerate(clean)]
        done = sum(1 for t in clean if t["status"] == "completed")
        return ToolResult(
            True,
            "Rencana diperbarui:\n" + "\n".join(lines),
            {"summary": f"todo {done}/{len(clean)} selesai", "todos": clean},
        )


class FinishTool(Tool):
    name = "finish"
    read_only = True  # signals completion; no approval needed
    description = (
        "Call this only when the user's task is fully done and verified. "
        "Provide a concise summary of what changed and how it was verified. "
        "After this call the run ends, so include anything the user still needs to know."
    )
    parameters = {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "What was done and how it was verified."},
        },
        "required": ["summary"],
    }

    def run(self, args, ctx) -> ToolResult:
        summary = str(args.get("summary") or "").strip()
        if not summary:
            raise ToolError("'summary' wajib diisi.")
        return ToolResult(
            True,
            f"TASK COMPLETE: {summary}",
            {"summary": "task complete", "finish": True, "final_summary": summary},
        )
