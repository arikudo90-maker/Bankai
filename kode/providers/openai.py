"""OpenAI-compatible provider (OpenAI, OpenRouter, DeepSeek, Groq, Ollama, vLLM...)."""

from __future__ import annotations

import json
import re

from ..config import Config, _is_local
from ..types import Message, ToolCall, Turn, Usage
from .base import (
    Provider,
    _tool_schema_openai,
    iter_sse,
    parse_json,
    read_all,
    usage_from,
)


class OpenAIProvider(Provider):
    name = "openai"

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        # o-series / gpt-5 style models use a different token parameter.
        self._new_style = cfg.model.lower().startswith(("o1", "o3", "o4", "gpt-5"))
        # Local servers without the model's tool template (Ollama chatml/no-jinja)
        # mishandle the `tools` parameter and can blank out tool-call output.
        # For those we describe tools in the prompt and parse JSON text instead.
        self._text_tools = cfg.provider == "ollama" and _is_local(cfg.base_url)

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        if self.cfg.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/kode-agent"
            headers["X-Title"] = "Kode Agent"
        return headers

    def _payload(self, system, messages, tools, max_tokens, stream) -> dict:
        system_text = system or ""
        if tools and self._text_tools:
            system_text = (system_text + "\n\n" + _tool_protocol(tools)).strip()
        payload: dict = {
            "model": self.cfg.model,
            "messages": self._convert(system_text, messages),
        }
        token_limit = max_tokens or self.cfg.max_output_tokens
        if self._new_style:
            payload["max_completion_tokens"] = token_limit
        else:
            payload["max_tokens"] = token_limit
            if self.cfg.temperature is not None:
                payload["temperature"] = self.cfg.temperature
        if tools and not self._text_tools:
            payload["tools"] = _tool_schema_openai(tools)
            payload["tool_choice"] = "auto"
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _convert(self, system: str, messages: list[Message]) -> list[dict]:
        out: list[dict] = []
        if system:
            out.append({"role": "system", "content": system})
        for msg in messages:
            if msg.role == "system":
                continue
            if msg.role == "assistant":
                if msg.tool_calls and self._text_tools:
                    parts = [msg.content] if msg.content else []
                    for tc in msg.tool_calls:
                        parts.append(
                            json.dumps(
                                {"name": tc.name, "arguments": tc.args}, ensure_ascii=False
                            )
                        )
                    out.append({"role": "assistant", "content": "\n".join(parts)})
                    continue
                item: dict = {"role": "assistant", "content": msg.content or ""}
                if msg.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": tc.id or f"call_{i}",
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.args, ensure_ascii=False),
                            },
                        }
                        for i, tc in enumerate(msg.tool_calls)
                    ]
                out.append(item)
            elif msg.role == "tool":
                if self._text_tools:
                    out.append(
                        {
                            "role": "user",
                            "content": f"[tool result: {msg.name or 'tool'}]\n{msg.content or ''}",
                        }
                    )
                    continue
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "call_0",
                        "content": msg.content or "",
                    }
                )
            else:
                out.append({"role": "user", "content": msg.content or " "})
        return out

    # ---- stream ----------------------------------------------------------
    def _parse_stream(self, resp, on_text) -> Turn:
        text_parts: list[str] = []
        slots: dict[int, dict] = {}
        usage = Usage()
        stop_reason = ""

        for data in iter_sse(resp):
            if data.strip() == "[DONE]":
                break
            obj = parse_json(data, "chunk")
            if obj.get("usage"):
                usage = usage_from(obj["usage"])
            for choice in obj.get("choices") or []:
                if choice.get("finish_reason"):
                    stop_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if content:
                    text_parts.append(content)
                    if on_text:
                        on_text(content)
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0) or 0)
                    slot = slots.setdefault(idx, {"id": "", "name": "", "args": ""})
                    if tc.get("id") and not slot["id"]:
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name") and not slot["name"]:
                        slot["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["args"] += fn["arguments"]

        return Turn(
            text="".join(text_parts),
            tool_calls=_finalize_calls(slots),
            stop_reason=stop_reason,
            usage=usage,
        )

    def _parse_full(self, resp) -> Turn:
        obj = parse_json(read_all(resp))
        choice = (obj.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        calls = []
        for i, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{i}"),
                    name=str(fn.get("name") or ""),
                    args=_parse_args(fn.get("arguments")),
                )
            )
        return Turn(
            text=message.get("content") or "",
            tool_calls=calls,
            stop_reason=choice.get("finish_reason") or "",
            usage=usage_from(obj.get("usage")),
        )

    def _postprocess(self, turn: Turn, tools: list[dict]) -> Turn:
        # Small local models often emit a tool call as JSON text instead of
        # native tool_calls. Recover it, but only for local endpoints and only
        # for tool names that were actually offered.
        if turn.tool_calls or not turn.text.strip() or not _is_local(self.cfg.base_url):
            return turn
        names = {t.get("name") for t in tools if isinstance(t, dict) and t.get("name")}
        if not names:
            return turn
        calls = _text_tool_calls(turn.text, names)
        if calls:
            turn.tool_calls = calls
            turn.text = ""
        return turn


def _parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {"__raw__": raw}
    except (json.JSONDecodeError, TypeError):
        return {"__raw__": str(raw)}


def _finalize_calls(slots: dict[int, dict]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for idx in sorted(slots):
        slot = slots[idx]
        if not slot["name"]:
            continue
        calls.append(
            ToolCall(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                args=_parse_args(slot["args"]),
            )
        )
    return calls


def _text_tool_calls(text: str, valid_names: set[str]) -> list[ToolCall]:
    """Extract tool calls that a model rendered as JSON text (local models)."""
    chunks = re.findall(r"```(?:json)?\s*(.*?)```", text, re.S | re.I) + [text]
    for chunk in chunks:
        for obj in _iter_json_objects(chunk):
            items = obj.get("tool_calls") if isinstance(obj, dict) else None
            seq = items if isinstance(items, list) else [obj]
            calls: list[ToolCall] = []
            for item in seq:
                call = _coerce_call(item, valid_names)
                if call is not None:
                    call.id = f"call_text_{len(calls)}"
                    calls.append(call)
            if calls:
                return calls
    return []


def _iter_json_objects(text: str):
    decoder = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        yield obj
        i = text.find("{", end)


def _coerce_call(obj, valid_names: set[str]) -> ToolCall | None:
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("tool")
    args = obj.get("arguments", obj.get("parameters", obj.get("args")))
    fn = obj.get("function")
    if isinstance(fn, str) and not name:
        name = fn  # Hermes-style: {"function": "name", "arguments": {...}}
    elif isinstance(fn, dict):
        name = name or fn.get("name")
        if args is None:
            args = fn.get("arguments", fn.get("parameters"))
    if not isinstance(name, str) or name not in valid_names or args is None:
        return None
    return ToolCall(id="", name=name, args=_normalize_args(args))


def _tool_protocol(tools: list[dict]) -> str:
    schemas = json.dumps(tools, ensure_ascii=False, indent=2)
    return (
        "# Tools\n"
        "To call a tool, reply with ONLY one JSON object and no extra prose:\n"
        '{"name": "<tool_name>", "arguments": { ... }}\n'
        "A ```json fenced block is also accepted. Use exactly the property names from the "
        "schemas, never invent tools, and never add extra keys.\n"
        "After a call you will receive a message starting with `[tool result: ...]`; read it "
        "and take the next step. When the task is genuinely complete, call `finish`.\n"
        "Available tools (JSON schemas):\n" + schemas
    )


def _normalize_args(raw) -> dict:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {"__raw__": raw}
    if not isinstance(raw, dict):
        return {"__raw__": raw}
    return _unwrap(raw)


def _unwrap(value):
    # Some models wrap each argument as {"type": "...", "value": ...}.
    if isinstance(value, dict) and "value" in value and set(value) <= {"type", "value", "description"}:
        return _unwrap(value["value"])
    if isinstance(value, dict):
        return {k: _unwrap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwrap(v) for v in value]
    return value
