"""Context accounting and compaction: the engine behind the unlimited budget."""

from __future__ import annotations

import json

from .config import Config
from .providers.base import Provider
from .types import Message


def _message_chars(msg: Message) -> int:
    size = len(msg.content or "") + 24
    for tc in msg.tool_calls:
        size += len(tc.name) + len(json.dumps(tc.args, ensure_ascii=False)) + 40
    return size


def estimate_tokens(system: str, messages: list[Message]) -> int:
    chars = len(system or "") + 6000  # tool schemas + framing
    chars += sum(_message_chars(m) for m in messages)
    return int(chars / 3.6) + 8


SUMMARY_SYSTEM = (
    "You compress the working memory of an autonomous coding agent. "
    "You receive a transcript fragment. Produce a dense handoff note that lets the "
    "agent continue without the raw transcript. Preserve exact file paths, command "
    "outputs that matter, errors, decisions and remaining steps. Never invent facts."
)

SUMMARY_INSTRUCTIONS = """Tulis catatan handoff dengan bagian berikut (ringkas, padat):
1. GOAL — tujuan asli user.
2. DONE — apa yang sudah dikerjakan/terverifikasi.
3. FILES — file yang dibuat/diubah beserta keadaan terakhirnya.
4. DECISIONS — keputusan teknis dan alasannya.
5. ERRORS — error yang muncul dan statusnya (belum/sudah teratasi).
6. NEXT STEPS — langkah konkret berikutnya, berurutan.
7. CONSTRAINTS — aturan user, preferensi, hal yang tidak boleh diubah.
Maksimal ~800 kata. Jangan menyalin kode panjang; cukup path + ringkasan perubahan."""


def _format_transcript(messages: list[Message], per_message: int = 4000, total: int = 100_000) -> str:
    parts: list[str] = []
    size = 0
    for msg in messages:
        label = msg.role.upper()
        if msg.name:
            label += f"({msg.name})"
        if msg.tool_call_id:
            label += f"#{msg.tool_call_id}"
        body = msg.content or ""
        if len(body) > per_message:
            body = body[: per_message // 2] + "\n…[dipotong]…\n" + body[-per_message // 2 :]
        line = f"### {label}\n{body}"
        if msg.tool_calls:
            calls = ", ".join(
                f"{tc.name}({json.dumps(tc.args, ensure_ascii=False)[:500]})" for tc in msg.tool_calls
            )
            line += f"\n[tool_calls] {calls}"
        if size + len(line) > total:
            parts.append(f"…[{len(messages)} pesan; sisa transkrip dipotong]…")
            break
        parts.append(line)
        size += len(line)
    return "\n\n".join(parts)


def fallback_summary(messages: list[Message], goal: str, todos: list[dict] | None) -> str:
    tool_counts: dict[str, int] = {}
    files: list[str] = []
    last_texts: list[str] = []
    for msg in messages:
        for tc in msg.tool_calls:
            tool_counts[tc.name] = tool_counts.get(tc.name, 0) + 1
            path = tc.args.get("path") if isinstance(tc.args, dict) else None
            if isinstance(path, str) and path not in files:
                files.append(path)
        if msg.role == "assistant" and msg.content.strip():
            last_texts.append(msg.content.strip()[:300])
    lines = ["GOAL: " + (goal or "(tidak terekam)")]
    if todos:
        lines.append("PLAN:")
        lines.extend(f"  - [{t.get('status')}] {t.get('content')}" for t in todos)
    if files:
        lines.append("FILES TOUCHED: " + ", ".join(files[:40]))
    if tool_counts:
        lines.append(
            "TOOLS USED: " + ", ".join(f"{k}x{v}" for k, v in sorted(tool_counts.items()))
        )
    if last_texts:
        lines.append("RECENT NOTES:")
        lines.extend("  - " + t.replace("\n", " ") for t in last_texts[-6:])
    return "\n".join(lines)


def summarize(
    provider: Provider,
    cfg: Config,
    messages: list[Message],
    goal: str,
    todos: list[dict] | None,
) -> str:
    # Keep the summarizer request comfortably inside the model's window.
    char_budget = min(100_000, max(20_000, int(cfg.context_window * 2.2)))
    transcript = _format_transcript(messages, total=char_budget)
    prompt = (
        f"{SUMMARY_INSTRUCTIONS}\n\n"
        f"Tujuan asli user: {goal or '(lihat transkrip)'}\n"
        f"Status todo saat ini: {json.dumps(todos or [], ensure_ascii=False)}\n\n"
        f"--- TRANSKRIP ---\n{transcript}\n--- SELESAI ---"
    )
    try:
        turn = provider.complete(
            SUMMARY_SYSTEM,
            [Message("user", prompt)],
            tools=[],
            on_text=None,
            max_tokens=min(2500, cfg.max_output_tokens),
            stream=False,
        )
        text = (turn.text or "").strip()
        if len(text) >= 80:
            return text
    except Exception:  # summarizer failures must never kill the run
        pass
    return fallback_summary(messages, goal, todos)


def compact(
    provider: Provider,
    cfg: Config,
    system: str,
    messages: list[Message],
    goal: str,
    todos: list[dict] | None = None,
) -> tuple[list[Message], str]:
    """Return (new_messages, note). Keeps the goal, a fresh handoff note and the recent tail."""
    if len(messages) < 6:
        return messages, ""

    head: list[Message] = []
    start = 0
    if messages and messages[0].role == "user":
        head = [messages[0]]
        start = 1

    keep_tail = max(4, cfg.keep_tail)
    cut = max(start + 1, len(messages) - keep_tail)
    # Never start the tail with tool results; move forward to a user turn.
    while cut < len(messages) and messages[cut].role != "user":
        cut += 1
    if cut >= len(messages):
        cut = max(start + 1, len(messages) - keep_tail)
        while cut < len(messages) and messages[cut].role == "tool":
            cut += 1

    middle = messages[start:cut]
    tail = messages[cut:]
    if not middle:
        return messages, ""

    summary = summarize(provider, cfg, middle, goal, todos)
    note = (
        "[CONTEXT COMPACTION — internal handoff, not a user message]\n"
        "Earlier turns were summarized because the context window filled. "
        "Disk state (files, git, todos) is unchanged. Use this note, then continue.\n\n"
        f"{summary}\n\n"
        "[End of compaction. Do not repeat work marked DONE. Continue with NEXT STEPS.]"
    )
    new_messages = head + [Message("user", note)] + tail
    return new_messages, note
