"""Command line entry point: interactive REPL, headless mode, sessions, demo."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

from . import __version__
from .agent import Agent
from .config import Config, ConfigError, load, mask_key
from .providers import build_provider
from .session import Session
from .tools.base import Tool
from .types import Message
from .ui import Console

DEMO_PROMPT = (
    "Buat file hello.py yang mencetak sapaan dan hasil penjumlahan, "
    "jalankan programnya, lalu verifikasi outputnya."
)


class ApprovalPolicy:
    def __init__(self, mode: str, console: Console):
        self.mode = mode
        self.console = console
        self.always: set[str] = set()
        self.never: set[str] = set()

    def __call__(self, tool: Tool, args: dict) -> bool:
        if tool.name in self.always:
            return True
        if tool.name in self.never:
            return False
        if self.mode == "yolo":
            return True

        dangerous = tool.is_dangerous(args)
        if self.mode == "auto" and not dangerous:
            return True

        if not self.console.interactive:
            self.console.warn(
                f"Tool '{tool.name}' butuh approval tapi tidak ada terminal interaktif; ditolak."
            )
            return False

        answer = self.console.approval(tool.name, describe_action(tool, args)).strip().lower()
        if answer in ("a", "always"):
            self.always.add(tool.name)
            return True
        if answer in ("d", "deny"):
            self.never.add(tool.name)
            return False
        return answer in ("y", "yes")


def describe_action(tool: Tool, args: dict) -> str:
    if tool.name == "run_command":
        return f"$ {args.get('command', '')}\n  cwd: {args.get('cwd') or '.'}"
    if tool.name == "write_file":
        content = str(args.get("content") or "")
        preview = "\n".join(content.splitlines()[:3])[:300]
        return f"path: {args.get('path')} ({len(content)} karakter)\n{preview}"
    if tool.name == "edit_file":
        old = str(args.get("old_string") or "")[:120].replace("\n", "\\n")
        new = str(args.get("new_string") or "")[:120].replace("\n", "\\n")
        return f"path: {args.get('path')}\n- {old}\n+ {new}"
    return json.dumps(args, ensure_ascii=False)[:500]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kode",
        description="Kode Agent — autonomous coding agent (Claude Code style) with an unlimited token budget.",
        epilog=(
            "Contoh:\n"
            "  kode                          # REPL interaktif\n"
            "  kode \"perbaiki bug di app.py\"  # jalankan task lalu lanjut REPL\n"
            "  kode -p \"buat REST API\"         # headless: jalan sampai selesai, lalu keluar\n"
            "  kode --demo                    # coba tanpa API key (model scripted)\n"
            "  kode --resume last             # lanjutkan sesi terakhir\n"
            "  kode --provider ollama --model qwen2.5-coder:7b\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("prompt", nargs="*", help="Task/instruksi awal untuk agent.")
    parser.add_argument("-p", "--print", action="store_true", help="Mode headless: jalankan lalu keluar.")
    parser.add_argument("--provider", help="Preset: anthropic, openai, openrouter, deepseek, groq, ollama, lmstudio, custom.")
    parser.add_argument("--model", help="Nama model (override preset).")
    parser.add_argument("--base-url", help="Base URL OpenAI-compatible / Anthropic (override preset).")
    parser.add_argument("--approval", choices=["ask", "auto", "yolo"], help="Mode izin tool (default: ask).")
    parser.add_argument("--yes", action="store_true", help="Sama dengan --approval auto.")
    parser.add_argument("--max-turns", type=int, default=None, help="Batas turn agent (0 = unlimited, default 0).")
    parser.add_argument("--context-window", type=int, default=None, help="Override ukuran context window (token).")
    parser.add_argument("--resume", nargs="?", const="last", help="Resume sesi: --resume [ID|last].")
    parser.add_argument("--list-sessions", action="store_true", help="Tampilkan daftar sesi lalu keluar.")
    parser.add_argument("--allow-outside", action="store_true", help="Izinkan akses file di luar workspace.")
    parser.add_argument("--demo", action="store_true", help="Mode demo offline tanpa API key.")
    parser.add_argument("--doctor", action="store_true", help="Tampilkan konfigurasi & diagnosa.")
    parser.add_argument("--version", action="store_true", help="Tampilkan versi.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_terminal()
    if args.version:
        print(f"kode {__version__}")
        return 0
    try:
        return _run(args)
    except ConfigError as exc:
        print(f"\nConfig error: {exc}\n", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print()
        return 130


def _setup_terminal() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if os.name == "nt" and sys.stdout.isatty():
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
        except Exception:
            pass


def _run(args) -> int:
    cwd = Path.cwd()
    demo = bool(args.demo)
    workspace = cwd / ".kode" / "demo" if demo else cwd
    if demo:
        workspace.mkdir(parents=True, exist_ok=True)

    if args.list_sessions:
        _print_sessions(Path(workspace) / ".kode" / "sessions")
        return 0

    approval = args.approval
    if args.yes:
        approval = "auto"
    if approval is None and (args.print or demo):
        approval = "auto"

    if demo:
        cfg = Config(
            provider="demo",
            kind="fake",
            model="scripted-demo",
            base_url="fake://demo",
            api_key="demo",
            approval=approval or "auto",
            workspace=str(workspace),
            session_dir=str(Path(workspace) / ".kode" / "sessions"),
            context_window=args.context_window or 32_768,
            max_output_tokens=2048,
        )
        cfg.max_turns = args.max_turns or 0
    else:
        cfg = load(
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            approval=approval,
            max_turns=args.max_turns,
            context_window=args.context_window,
            workspace=str(workspace),
            allow_outside=args.allow_outside,
        )

    if args.doctor:
        _doctor(cfg, demo)
        return 0

    console = Console(interactive=(sys.stdin.isatty() and not args.print))
    task = " ".join(args.prompt).strip()
    piped = False
    if not task and not sys.stdin.isatty():
        data = sys.stdin.read().strip()
        if data:
            task = data
            piped = True
    if demo and not task:
        task = DEMO_PROMPT
    if (args.print or demo or piped) and not task:
        console.error("Tidak ada prompt. Berikan task atau jalankan tanpa -p untuk REPL.")
        return 2

    session_dir = Path(cfg.session_dir)
    resumed = False
    if args.resume:
        resume_id = Session.latest_id(session_dir) if args.resume == "last" else args.resume
        if not resume_id:
            console.error("Tidak ada sesi untuk di-resume.")
            return 1
        try:
            session, history, _meta = Session.load(session_dir, resume_id)
        except FileNotFoundError as exc:
            console.error(str(exc))
            return 1
        history = _repair_history(history)
        resumed = True
        console.info(f"Resume sesi {resume_id} ({len(history)} pesan).")
    else:
        session = Session(
            session_dir,
            meta={"cwd": str(workspace), "provider": cfg.provider, "model": cfg.model, "goal": task[:500]},
        )
        history = []

    provider = build_provider(cfg, demo=demo)
    approver = ApprovalPolicy(cfg.approval, console)
    agent = Agent(cfg, provider, console, session, approve=approver, demo=demo)
    if history:
        agent.set_history(history)

    console.banner(cfg, session.id, demo=demo, resumed=resumed)

    if task:
        code, _result = _run_task(agent, console, task, args.max_turns)
        if args.print or demo or piped:
            return code

    return _repl(agent, console, cfg, approver, args)


def _run_task(agent: Agent, console: Console, task: str, max_turns: int | None):
    agent.session.event("run", goal=task[:4000])
    try:
        result = agent.run(task, max_turns=max_turns)
    except KeyboardInterrupt:
        console.warn("Turn dihentikan (Ctrl+C). Konteks tetap tersimpan.")
        return 130, None

    reason = result["reason"]
    if reason == "finished":
        console.final(result["summary"] or "(selesai tanpa ringkasan)")
        return 0, result
    if reason == "answered":
        return 0, result
    if reason in ("max_turns", "interrupted"):
        console.info("Turn berhenti. Kirim instruksi lanjutan (mis. 'lanjutkan') untuk meneruskan.")
        return 0, result
    return 1, result


def _repl(agent: Agent, console: Console, cfg: Config, approver: ApprovalPolicy, args) -> int:
    while True:
        try:
            line = console.ask()
        except EOFError:
            console.newline()
            return 0
        except KeyboardInterrupt:
            console.newline()
            continue
        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            action = _command(line, agent, console, cfg, approver)
            if action == "quit":
                return 0
            continue
        _run_task(agent, console, line, args.max_turns)


def _command(line: str, agent: Agent, console: Console, cfg: Config, approver: ApprovalPolicy) -> str | None:
    cmd, _, rest = line.partition(" ")
    cmd = cmd.lower()
    rest = rest.strip()

    if cmd in ("/quit", "/exit", "/q"):
        return "quit"
    if cmd == "/help":
        _help(console)
    elif cmd == "/clear":
        agent.messages = []
        agent.goal = ""
        agent.exec_ctx.state.clear()
        agent.session.event("clear")
        console.info("Konteks percakapan dibersihkan (sesi & file tetap).")
    elif cmd == "/compact":
        ok = agent._compact(force=True)
        console.info("Konteks dipadatkan." if ok else "Belum cukup pesan untuk dipadatkan.")
    elif cmd == "/status":
        _status(agent, console, cfg)
    elif cmd == "/todos":
        todos = agent.exec_ctx.state.get("todos") or []
        if not todos:
            console.info("Belum ada todo.")
        for i, todo in enumerate(todos, 1):
            console.info(f"{i}. [{todo.get('status')}] {todo.get('content')}")
    elif cmd == "/model":
        if not rest:
            console.info(f"Model saat ini: {cfg.model}")
        else:
            cfg.model = rest
            agent.provider.cfg.model = rest
            if hasattr(agent.provider, "_new_style"):
                agent.provider._new_style = rest.lower().startswith(("o1", "o3", "o4", "gpt-5"))
            console.info(f"Model diganti ke {rest}.")
    elif cmd == "/approval":
        if rest in ("ask", "auto", "yolo"):
            cfg.approval = rest
            approver.mode = rest
            console.info(f"Mode approval: {rest}.")
        else:
            console.info(f"Mode approval saat ini: {cfg.approval}. Pilihan: ask, auto, yolo.")
    elif cmd == "/sessions":
        _print_sessions(Path(cfg.session_dir))
    elif cmd == "/resume":
        resume_id = rest or "last"
        if resume_id == "last":
            resume_id = Session.latest_id(Path(cfg.session_dir)) or ""
        if not resume_id:
            console.warn("Tidak ada sesi untuk di-resume.")
            return None
        try:
            session, history, _meta = Session.load(Path(cfg.session_dir), resume_id)
        except FileNotFoundError as exc:
            console.warn(str(exc))
            return None
        agent.session = session
        agent.set_history(_repair_history(history))
        console.info(f"Resume sesi {resume_id} ({len(history)} pesan).")
    elif cmd == "/provider":
        console.info(
            "Ganti provider dengan restart CLI: kode --provider <name> [--model ...]. "
            f"Saat ini: {cfg.provider}."
        )
    else:
        console.warn(f"Perintah tidak dikenal: {cmd}. Ketik /help.")
    return None


def _status(agent: Agent, console: Console, cfg: Config) -> None:
    est = agent._context_estimate()
    pct = int(est * 100 / max(1, cfg.context_window))
    console.info(f"provider : {cfg.provider}:{cfg.model}")
    console.info(f"endpoint : {cfg.base_url}")
    console.info(f"approval : {cfg.approval}   budget: {'unlimited' if not cfg.max_turns else cfg.max_turns}")
    console.info(f"context  : ~{est:,} / {cfg.context_window:,} token ({pct}%)")
    console.info(f"turns    : {agent.turns}   input: {agent.usage.input_tokens:,}   output: {agent.usage.output_tokens:,}")
    console.info(f"messages : {len(agent.messages)}   session: {agent.session.id}")
    todos = agent.exec_ctx.state.get("todos") or []
    if todos:
        done = sum(1 for t in todos if t.get("status") == "completed")
        console.info(f"todos    : {done}/{len(todos)} selesai")


def _help(console: Console) -> None:
    rows = [
        ("/help", "tampilkan bantuan ini"),
        ("/status", "provider, konteks, token, sesi"),
        ("/compact", "paksa ringkas konteks sekarang"),
        ("/todos", "tampilkan rencana task"),
        ("/model [nama]", "lihat / ganti model"),
        ("/approval [ask|auto|yolo]", "lihat / ganti mode izin"),
        ("/sessions", "daftar sesi tersimpan"),
        ("/resume [id|last]", "lanjutkan sesi"),
        ("/clear", "hapus riwayat percakapan aktif"),
        ("/quit", "keluar"),
    ]
    console.info("Perintah REPL:")
    for cmd, desc in rows:
        console._print(f"  {cmd:<28} {desc}")


def _print_sessions(directory: Path) -> None:
    rows = Session.list(directory)
    if not rows:
        print(f"(tidak ada sesi di {directory})")
        return
    print(f"{'ID':<24} {'UPDATED':<17} {'MSGS':>4}  {'PROVIDER:MODEL':<32} GOAL")
    for row in rows:
        pm = f"{row['provider']}:{row['model']}"[:32]
        print(f"{row['id']:<24} {row['mtime']:<17} {row['messages']:>4}  {pm:<32} {row['goal']}")


def _doctor(cfg: Config, demo: bool) -> None:
    local = any(host in cfg.base_url.lower() for host in ("localhost", "127.0.0.1", "0.0.0.0"))
    key_state = "ok" if cfg.api_key else ("not required (local)" if local else "MISSING")
    print("Kode Agent doctor")
    print(f"  version       : {__version__}")
    print(f"  provider      : {cfg.provider} ({cfg.kind})" + (" [demo]" if demo else ""))
    print(f"  model         : {cfg.model}")
    print(f"  base_url      : {cfg.base_url}")
    print(f"  api key       : {mask_key(cfg.api_key)} ({key_state})")
    print(f"  context window: {cfg.context_window:,}")
    print(f"  approval      : {cfg.approval}")
    print(f"  workspace     : {cfg.workspace}")
    print(f"  sessions      : {cfg.session_dir}")
    if not demo:
        print("\n  Jika koneksi gagal: cek base_url, API key, dan jaringan/proxy.")
        print("  Tanpa API key sama sekali? Jalankan: kode --demo")


def _repair_history(messages: list[Message]) -> list[Message]:
    """A crashed run can end with tool_calls that never got results; add placeholders."""
    if not messages:
        return messages
    last = messages[-1]
    if last.role == "assistant" and last.tool_calls:
        repaired = list(messages)
        for call in last.tool_calls:
            repaired.append(
                Message(
                    "tool",
                    "Interrupted before this tool produced a result.",
                    tool_call_id=call.id,
                    name=call.name,
                )
            )
        return repaired
    return messages


if __name__ == "__main__":
    raise SystemExit(main())
