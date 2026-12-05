"""Terminal UI: colors, streaming, spinner, tool output, diffs."""

from __future__ import annotations

import sys
import threading
import time

RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
CYAN = "\033[36m"
GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
MAGENTA = "\033[35m"
BLUE = "\033[34m"
GRAY = "\033[90m"


class _Spinner:
    def __init__(self, console: "Console", label: str):
        self.console = console
        self.label = label
        self.started = time.time()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _loop(self) -> None:
        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏" if self.console.unicode else "|/-\\"
        i = 0
        while not self._stop.is_set():
            elapsed = time.time() - self.started
            line = f"\r{frames[i % len(frames)]} {self.label} {elapsed:.1f}s\033[K"
            with self.console.lock:
                self.console.out.write(line)
                self.console.out.flush()
            i += 1
            time.sleep(0.1)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=0.5)
        if self.console.interactive:
            with self.console.lock:
                self.console.out.write("\r\033[K")
                self.console.out.flush()


class Console:
    def __init__(self, color: bool | None = None, interactive: bool | None = None, quiet: bool = False):
        self.out = sys.stdout
        self.err = sys.stderr
        self.quiet = quiet
        tty = bool(getattr(self.out, "isatty", lambda: False)())
        self.interactive = tty if interactive is None else (interactive and tty)
        self.color = tty if color is None else (color and tty)
        self.unicode = "utf" in (getattr(self.out, "encoding", "") or "").lower()
        self.lock = threading.RLock()
        self._spinner: _Spinner | None = None

    # ---- primitives ------------------------------------------------------
    def _c(self, code: str, text: str) -> str:
        return f"{code}{text}{RESET}" if self.color else text

    def _print(self, text: str = "", stream=None) -> None:
        if self.quiet:
            return
        target = stream or self.out
        with self.lock:
            target.write(text + "\n")
            target.flush()

    @property
    def dot(self) -> str:
        return "●" if self.unicode else "*"

    @property
    def corner(self) -> str:
        return "⎿" if self.unicode else "|"

    # ---- high level ------------------------------------------------------
    def banner(self, cfg, session_id: str, demo: bool = False, resumed: bool = False) -> None:
        if self.quiet:
            return
        title = self._c(BOLD + CYAN, "Kode Agent") + self._c(DIM, "  autonomous coding CLI")
        self._print()
        self._print(title)
        self._print(self._c(GRAY, f"  provider  {cfg.provider}:{cfg.model}"))
        self._print(self._c(GRAY, f"  workspace {cfg.workspace}"))
        budget = "unlimited (auto-compaction)" if not cfg.max_turns else f"{cfg.max_turns} turns"
        self._print(
            self._c(GRAY, f"  approval  {cfg.approval}   context  {cfg.context_window:,}   budget  {budget}")
        )
        self._print(self._c(GRAY, f"  session   {session_id}" + ("  (resumed)" if resumed else "")))
        if demo:
            self._print(self._c(YELLOW, "  DEMO MODE — scripted model, no API key needed"))
        self._print(self._c(GRAY, "  ketik /help untuk perintah, Ctrl+C untuk menghentikan turn"))
        self._print()

    def info(self, text: str) -> None:
        self._print(self._c(CYAN, "· ") + text)

    def warn(self, text: str) -> None:
        self._print(self._c(YELLOW, "! ") + self._c(YELLOW, text))

    def error(self, text: str) -> None:
        self._print(self._c(RED, "x ") + self._c(RED, text), stream=self.err)

    # ---- streaming -------------------------------------------------------
    def begin_thinking(self, label: str = "thinking") -> None:
        if self.quiet or not self.interactive:
            return
        self.end_thinking()
        self._spinner = _Spinner(self, label)
        self._spinner.start()

    def end_thinking(self) -> None:
        if self._spinner is not None:
            self._spinner.stop()
            self._spinner = None

    def write_text(self, chunk: str) -> None:
        if self.quiet or not chunk:
            return
        with self.lock:
            self.out.write(chunk)
            self.out.flush()

    def newline(self) -> None:
        if self.quiet:
            return
        with self.lock:
            self.out.write("\n")
            self.out.flush()

    # ---- tools -----------------------------------------------------------
    def tool_start(self, name: str, brief: str) -> None:
        if self.quiet:
            return
        head = self._c(CYAN, f"\n{self.dot} {name}") + (f" {brief}" if brief else "")
        self._print(head)

    def tool_end(self, ok: bool, summary: str, diff: str | None = None, preview: str | None = None) -> None:
        if self.quiet:
            return
        mark = self._c(GREEN if ok else RED, self.corner)
        if summary:
            self._print(f"  {mark} " + self._c(GRAY if ok else RED, summary))
        if preview:
            for line in preview.splitlines()[:12]:
                self._print(self._c(GRAY, "    │ " + line))
        if diff:
            self._print_diff(diff)

    def _print_diff(self, diff: str) -> None:
        if self.quiet:
            return
        for line in diff.splitlines()[:120]:
            if line.startswith(("+++", "---")):
                colored = self._c(GRAY, line)
            elif line.startswith("+"):
                colored = self._c(GREEN, line)
            elif line.startswith("-"):
                colored = self._c(RED, line)
            elif line.startswith("@@"):
                colored = self._c(CYAN, line)
            else:
                colored = self._c(GRAY, line)
            self._print("    " + colored)

    def status(self, ctx_tokens: int, window: int, turns: int, usage) -> None:
        if self.quiet:
            return
        pct = int(ctx_tokens * 100 / max(1, window))
        line = (
            f"  {self._c(GRAY, '·')} {self._c(GRAY, f'ctx {pct}% ({_k(ctx_tokens)}/{_k(window)})')}"
            f"{self._c(GRAY, f'  turn {turns}  in {_k(usage.input_tokens)}  out {_k(usage.output_tokens)}')}"
        )
        self._print(line)

    def final(self, summary: str) -> None:
        if self.quiet:
            return
        self._print()
        self._print(self._c(GREEN + BOLD, "Selesai"))
        for paragraph in summary.splitlines():
            self._print("  " + paragraph if paragraph.strip() else "")
        self._print()

    def rule(self) -> None:
        self._print(self._c(GRAY, "─" * min(72, _term_width())))

    # ---- input -----------------------------------------------------------
    def ask(self, prompt: str = "› ") -> str:
        glyph = "› " if self.unicode else "> "
        try:
            return input(self._c(CYAN + BOLD, glyph) if self.color else glyph)
        except EOFError:
            raise

    def approval(self, tool_name: str, detail: str) -> str:
        if self.quiet:
            return ""
        self._print()
        self._print(self._c(YELLOW, f"Allow {tool_name}?") + self._c(DIM, "   [y]es / [n]o / [a]lways / [d]eny-always"))
        for line in detail.splitlines()[:8]:
            self._print(self._c(GRAY, "  " + line))
        try:
            return input(self._c(YELLOW, "  › ") if self.color else "  > ")
        except EOFError:
            return "n"


def _k(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return str(value)


def _term_width() -> int:
    try:
        import shutil

        return shutil.get_terminal_size().columns
    except Exception:
        return 80
