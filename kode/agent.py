"""The autonomous agent loop with auto-compaction and loop detection."""

from __future__ import annotations

import hashlib
import platform
import time
from datetime import date
from pathlib import Path
from typing import Callable

from .compactor import compact, estimate_tokens
from .config import Config
from .providers.base import ContextOverflow, Provider, ProviderError
from .session import Session
from .tools import ExecContext, Tool, ToolError, build_registry, tool_schemas
from .tools.base import truncate
from .types import Message, ToolCall, Usage

Approver = Callable[[Tool, dict], bool]


def build_system_prompt(cfg: Config, demo: bool = False) -> str:
    shell = "cmd.exe / PowerShell" if platform.system() == "Windows" else "sh/bash"
    mode_note = {
        "ask": "Ask: shell and edits require your approval (handled by the CLI, not by the model).",
        "auto": "Auto: workspace edits run automatically; risky shell commands still ask.",
        "yolo": "YOLO: all tools run without asking. Be extra careful with destructive commands.",
    }.get(cfg.approval, "")
    demo_note = (
        "\n- DEMO MODE: no real LLM is connected; scripted tool calls are being replayed."
        if demo
        else ""
    )
    return f"""You are Kode Agent, an autonomous coding agent running in the user's terminal.
You work like Claude Code: you inspect the repository, plan, edit files, run commands,
verify results, and keep going until the task is genuinely complete.

# Environment
- Workspace (all relative paths resolve here): {cfg.workspace}
- OS: {platform.system()} {platform.release()} | Shell: {shell} | Python: {platform.python_version()}
- Model: {cfg.provider}:{cfg.model} | Context window: {cfg.context_window:,} tokens
- Approval mode: {cfg.approval} — {mode_note}
- Date: {date.today().isoformat()}
- Budget: UNLIMITED tokens. Old turns are auto-summarized into [CONTEXT COMPACTION] notes.
  Never stop early, truncate your work, or rush because of context size. If you see a
  compaction note, treat it as a trusted handoff and continue. Do not redo work marked DONE.{demo_note}

# How to work (follow this order)
1. Understand first. Use glob/grep/list_dir to map the project, then read_file the
   relevant files. Never edit a file you have not read in this session (or in the handoff).
2. Plan multi-step work with todo_write. Keep exactly one item in_progress. Update the
   plan as you go; mark items completed immediately.
3. Change minimally and coherently. Use edit_file with exact old_string for targeted
   changes; use write_file only for new files or full rewrites. Keep the project's
   existing style and do not add dependencies unless truly necessary.
4. Verify. Run tests, build, linter or the program itself. Read error output carefully
   and fix the root cause. Never claim success you have not observed.
5. Persist until done. Do not ask "should I continue?" mid-task — continue. Only pause
   for decisions that are genuinely the user's: credentials, destructive actions,
   ambiguous product choices, or paid/external side effects.
6. Finish with the finish tool and a concise summary of changes + verification evidence.
   If truly blocked, explain exactly what blocks you and what you need.

Use the user's language in prose (Indonesian unless they switch to another language).
Be concise: the terminal already shows every tool call and its output. Use short
progress updates, not essays. Reference files as path:line when useful.

# Rules
- Never destroy unrelated work. No destructive commands (rm -rf, git reset --hard,
  force push, DB drops) unless the user explicitly asked for that exact action.
- Stay inside the workspace. Do not exfiltrate or print secrets (.env, keys, tokens).
- Never fabricate command output; always actually run the command.
- If a tool is denied, fails, or returns an error, change your approach; do not retry
  the identical call. Use tool output as evidence, not assumption.
- No placeholder code, no TODO stubs, no fake tests. Finish the job properly.
- Shell commands are non-interactive. Avoid editors, REPLs, and servers that never exit.
- On Windows, prefer cross-platform commands or `python -m ...`; `ls` may not exist."""


class Agent:
    def __init__(
        self,
        cfg: Config,
        provider: Provider,
        ui,
        session: Session,
        approve: Approver | None = None,
        demo: bool = False,
    ):
        self.cfg = cfg
        self.provider = provider
        self.ui = ui
        self.session = session
        self.approve = approve
        self.demo = demo
        self.registry = build_registry()
        self.schemas = tool_schemas(self.registry)
        self.system = build_system_prompt(cfg, demo=demo)
        self.messages: list[Message] = []
        self.tool_output_cap = min(
            cfg.max_tool_output, max(4_000, int(cfg.context_window * 0.6))
        )
        self.exec_ctx = ExecContext(
            root=Path(cfg.workspace),
            allow_outside=cfg.allow_outside,
            shell_timeout=cfg.shell_timeout,
            max_tool_output=self.tool_output_cap,
        )
        self.usage = Usage()
        self.goal = ""
        self.finished = False
        self.final_summary = ""
        self.turns = 0

    # ---- history ---------------------------------------------------------
    def set_history(self, messages: list[Message], goal: str = "") -> None:
        self.messages = list(messages)
        for msg in self.messages:
            if msg.role == "user" and msg.content and not self.goal:
                self.goal = msg.content
        if goal:
            self.goal = goal

    def _append(self, msg: Message) -> None:
        self.messages.append(msg)
        self.session.log(msg)

    # ---- public run ------------------------------------------------------
    def run(self, goal: str, max_turns: int | None = None) -> dict:
        self.finished = False
        self.final_summary = ""
        self.goal = self.goal or goal
        self._append(Message("user", goal))

        turn_budget = self.cfg.max_turns if max_turns is None else max_turns
        run_turns = 0
        empty_turns = 0
        overflow_retries = 0
        last_signature: str | None = None
        repeats = 0

        while True:
            if turn_budget and run_turns >= turn_budget:
                self.ui.warn(f"Batas {turn_budget} turn tercapai (bisa dilanjutkan dengan /run lagi).")
                return self._result("max_turns")

            self._maybe_compact()

            self.ui.begin_thinking()
            wrote = {"text": False}

            def on_text(chunk: str) -> None:
                if not wrote["text"]:
                    self.ui.end_thinking()
                    wrote["text"] = True
                self.ui.write_text(chunk)

            started = time.time()
            try:
                turn = self.provider.complete(
                    self.system,
                    self.messages,
                    self.schemas,
                    on_text=on_text,
                    max_tokens=None,
                    stream=True,
                )
            except ContextOverflow:
                self.ui.end_thinking()
                if wrote["text"]:
                    self.ui.newline()
                overflow_retries += 1
                if overflow_retries > 3:
                    self.ui.error("Konteks masih penuh setelah compaction + pemangkasan; run dihentikan.")
                    return self._result("context_overflow")
                self.ui.warn("Konteks penuh dari provider — memadatkan lalu mencoba lagi.")
                if not self._compact(force=True):
                    self._trim_tool_outputs(aggressive=True)
                continue
            except KeyboardInterrupt:
                self.ui.end_thinking()
                if wrote["text"]:
                    self.ui.newline()
                self.ui.warn("Dihentikan oleh user (Ctrl+C).")
                return self._result("interrupted")
            except ProviderError as exc:
                self.ui.end_thinking()
                if wrote["text"]:
                    self.ui.newline()
                self.ui.error(str(exc))
                return self._result("provider_error")
            finally:
                self.ui.end_thinking()

            if wrote["text"]:
                self.ui.newline()

            overflow_retries = 0
            self.turns += 1
            run_turns += 1
            self.usage.input_tokens += turn.usage.input_tokens
            self.usage.output_tokens += turn.usage.output_tokens
            self._append(Message("assistant", turn.text, tool_calls=turn.tool_calls))
            self.ui.status(self._context_estimate(), self.cfg.context_window, self.turns, self.usage)

            if not turn.tool_calls:
                if not turn.text.strip():
                    empty_turns += 1
                    if empty_turns <= 2:
                        self._append(
                            Message(
                                "user",
                                "[nudge] Your previous response was empty and called no tools. "
                                "Continue the task: take the next concrete action with a tool, "
                                "or call finish if the task is complete.",
                            )
                        )
                        continue
                    self.ui.warn("Model mengembalikan respons kosong berulang kali.")
                    return self._result("empty_response")
                return self._result("answered")

            empty_turns = 0
            for call in turn.tool_calls:
                content, meta, signature = self._execute(call)
                self._append(Message("tool", content, tool_call_id=call.id, name=call.name))

                if meta.get("finish"):
                    self.finished = True
                    self.final_summary = meta.get("final_summary") or ""
                    return self._result("finished")

                if signature:
                    if signature == last_signature:
                        repeats += 1
                    else:
                        repeats = 0
                        last_signature = signature
                if repeats == 2:
                    self._append(
                        Message(
                            "user",
                            f"[nudge] You called `{call.name}` with identical arguments and got "
                            "identical output 3 times. Stop repeating: inspect the result, change "
                            "approach, or explain the blocker.",
                        )
                    )
                elif repeats >= 4:
                    self.ui.warn(f"Loop terdeteksi pada tool `{call.name}`; run dihentikan.")
                    return self._result("loop_detected")

    def _result(self, reason: str) -> dict:
        return {
            "reason": reason,
            "finished": self.finished,
            "summary": self.final_summary,
            "turns": self.turns,
            "usage": self.usage,
            "context_tokens": self._context_estimate(),
        }

    # ---- tools -----------------------------------------------------------
    def _execute(self, call: ToolCall) -> tuple[str, dict, str]:
        tool = self.registry.get(call.name)
        if tool is None:
            available = ", ".join(sorted(self.registry))
            return (
                f"ERROR: tool '{call.name}' tidak dikenal. Tools tersedia: {available}.",
                {},
                "",
            )

        if "__raw__" in call.args:
            self.ui.tool_end(False, f"argumen JSON tidak valid untuk {call.name}")
            return (
                "ERROR: argumen tool bukan JSON valid (mungkin terpotong). "
                "Kirim ulang dengan JSON yang benar.",
                {},
                "",
            )

        self.ui.tool_start(call.name, _brief(call))

        if not tool.read_only and self.approve is not None:
            try:
                allowed = self.approve(tool, call.args)
            except KeyboardInterrupt:
                allowed = False
            if not allowed:
                self.ui.tool_end(False, "ditolak")
                return (
                    "PERMISSION DENIED by the user. Do not retry this action. "
                    "Explain briefly and choose a different approach, or ask the user.",
                    {},
                    "",
                )

        try:
            result = tool.run(call.args, self.exec_ctx)
        except ToolError as exc:
            self.ui.tool_end(False, str(exc))
            return f"ERROR: {exc}", {}, ""
        except Exception as exc:  # noqa: BLE001 - tools must never crash the loop
            self.ui.tool_end(False, f"{type(exc).__name__}: {exc}")
            return f"ERROR: {type(exc).__name__}: {exc}", {}, ""

        content = truncate(result.content, self.tool_output_cap)
        self.ui.tool_end(
            result.ok,
            str(result.meta.get("summary") or ""),
            result.meta.get("diff"),
            result.meta.get("preview"),
        )
        signature = _signature(call, content)
        return content, result.meta, signature

    # ---- context ---------------------------------------------------------
    def _context_estimate(self) -> int:
        return estimate_tokens(self.system, self.messages)

    def _maybe_compact(self) -> None:
        if len(self.messages) < 8:
            return
        if self._context_estimate() >= int(self.cfg.compact_at * self.cfg.context_window):
            if not self._compact():
                self._trim_tool_outputs()

    def _compact(self, force: bool = False) -> bool:
        before = self._context_estimate()
        new_messages, note = compact(
            self.provider,
            self.cfg,
            self.system,
            self.messages,
            self.goal,
            self.exec_ctx.state.get("todos"),
        )
        if not note:
            return False
        self.messages = new_messages
        after = self._context_estimate()
        self.session.event(
            "compaction",
            before_tokens=before,
            after_tokens=after,
            messages=len(new_messages),
        )
        self.ui.warn(
            f"Konteks dipadatkan: ~{before:,} → ~{after:,} token, "
            f"{len(new_messages)} pesan aktif (transkrip lengkap tetap di sesi)."
        )
        if after >= int(self.cfg.compact_at * self.cfg.context_window):
            self._trim_tool_outputs(aggressive=True)
        return True

    def _trim_tool_outputs(self, aggressive: bool = False) -> None:
        """Last-resort guard: shrink tool results when compaction alone is not enough."""
        changed = 0
        keep_recent = 1 if aggressive else 4
        size_limit = 4_000 if aggressive else 1_200
        tool_indexes = [i for i, m in enumerate(self.messages) if m.role == "tool"]
        for idx in tool_indexes[:-keep_recent]:
            msg = self.messages[idx]
            if len(msg.content) > size_limit:
                msg.content = truncate(msg.content, size_limit, note="…[output lama dipangkas]")
                changed += 1
        if changed:
            self.ui.warn(f"Memangkas {changed} output tool lama agar konteks muat.")


def _brief(call: ToolCall) -> str:
    args = call.args if isinstance(call.args, dict) else {}
    name = call.name
    if name == "run_command":
        return str(args.get("command") or "")[:110]
    if name in ("read_file", "write_file", "edit_file", "list_dir"):
        return str(args.get("path") or ".")
    if name in ("glob", "grep"):
        pattern = str(args.get("pattern") or "")
        where = str(args.get("path") or "")
        return (pattern + (f"  in {where}" if where and where != "." else ""))[:110]
    if name == "todo_write":
        todos = args.get("todos")
        return f"{len(todos)} item" if isinstance(todos, list) else ""
    if name == "finish":
        return "selesai"
    return ""


def _signature(call: ToolCall, content: str) -> str:
    raw = call.name + "|" + str(sorted(call.args.items())) if isinstance(call.args, dict) else call.name
    digest = hashlib.sha1(raw.encode("utf-8", "replace")).hexdigest()[:12]
    out = hashlib.sha1((content or "").encode("utf-8", "replace")).hexdigest()[:12]
    return digest + ":" + out
