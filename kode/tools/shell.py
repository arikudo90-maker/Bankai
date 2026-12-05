"""Shell execution with timeout, output clipping and risk detection."""

from __future__ import annotations

import os
import re
import subprocess
import time

from .base import ExecContext, Tool, ToolError, ToolResult, optional_int, require, resolve_path, relative

_DANGEROUS = [
    r"\brm\s+(-[a-z]*[rf]|/)",
    r"\bdel\s+/[sq]",
    r"\brd\s+/s",
    r"\brmdir\s+/s",
    r"\bformat\s+[a-z]:",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\bshutdown\b",
    r"\breboot\b",
    r"git\s+push\s+.*(--force|-f\b)",
    r"git\s+reset\s+--hard",
    r"git\s+clean\s+-[a-z]*f",
    r"remove-item.*-recurse",
    r"(curl|wget)[^|]*\|\s*(ba|z)?sh",
    r"(iwr|invoke-webrequest)[^|]*\|\s*iex",
    r"chmod\s+-r\s+777\s+/",
    r"\breg\s+delete",
    r"\bsudo\b",
    r">\s*/dev/sd",
    r":\(\)\s*\{",
    r"\bdiskpart\b",
    r"\bbcdedit\b",
    r"cipher\s+/w",
    r"taskkill\s+/f\s+/im\s+(explorer|winlogon|csrss)",
]
_DANGEROUS_RE = re.compile("|".join(_DANGEROUS), re.IGNORECASE)


class RunCommandTool(Tool):
    name = "run_command"
    description = (
        "Run a shell command in the workspace and return exit code, stdout and stderr. "
        "Use it for builds, tests, package managers, git inspection and running scripts. "
        "Commands are non-interactive; avoid editors, REPLs and servers that never exit. "
        "Set cwd to change directory and timeout_sec for slow commands (max 600)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Command line to execute."},
            "cwd": {"type": "string", "description": "Working directory (relative to workspace)."},
            "timeout_sec": {"type": "integer", "description": "Timeout in seconds (default 120, max 600)."},
        },
        "required": ["command"],
    }

    def is_dangerous(self, args) -> bool:
        return bool(_DANGEROUS_RE.search(str(args.get("command") or "")))

    def run(self, args, ctx: ExecContext) -> ToolResult:
        command = require(args, "command")
        cwd = resolve_path(ctx, str(args.get("cwd") or "."))
        if not cwd.is_dir():
            raise ToolError(f"cwd bukan direktori: {relative(ctx, cwd)}")
        timeout = max(5, min(optional_int(args, "timeout_sec", ctx.shell_timeout), 600))

        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["KODE_AGENT"] = "1"

        started = time.time()
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.time() - started
            out = _decode(exc.stdout)
            err = _decode(exc.stderr)
            body = _format(command, None, out, err, elapsed, note=f"TIMEOUT setelah {timeout}s")
            return ToolResult(
                False,
                body,
                {"summary": f"timeout {timeout}s", "exit_code": None, "preview": _preview(out, err)},
            )
        except OSError as exc:
            raise ToolError(f"Gagal menjalankan command: {exc}") from exc

        elapsed = time.time() - started
        body = _format(command, proc.returncode, proc.stdout, proc.stderr, elapsed)
        return ToolResult(
            proc.returncode == 0,
            body,
            {
                "summary": f"exit {proc.returncode} ({elapsed:.1f}s)",
                "exit_code": proc.returncode,
                "preview": _preview(proc.stdout, proc.stderr),
            },
        )


def _decode(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _format(command: str, code, stdout: str, stderr: str, elapsed: float, note: str = "") -> str:
    status = "timeout" if code is None else f"exit {code}"
    lines = [f"$ {command}", f"[{status} in {elapsed:.2f}s]" + (f" — {note}" if note else "")]
    out = stdout.strip()
    err = stderr.strip()
    if out:
        lines.append("--- stdout ---")
        lines.append(_clip(out))
    if err:
        lines.append("--- stderr ---")
        lines.append(_clip(err))
    if not out and not err:
        lines.append("(tidak ada output)")
    return "\n".join(lines)


def _preview(stdout: str, stderr: str, max_lines: int = 10) -> str:
    parts = []
    if stdout.strip():
        parts.append(stdout.strip())
    if stderr.strip():
        parts.append(stderr.strip())
    if not parts:
        return ""
    lines = "\n".join(parts).splitlines()
    tail = lines[-max_lines:]
    clipped = [line[:200] for line in tail]
    if len(lines) > max_lines:
        clipped.insert(0, f"…({len(lines) - max_lines} baris sebelumnya)")
    return "\n".join(clipped)


def _clip(text: str, limit: int = 20_000) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    return f"{text[:head]}\n…[output dipotong {len(text) - limit} karakter]…\n{text[-tail:]}"
