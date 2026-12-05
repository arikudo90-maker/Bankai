"""OpenAI-compatible provider (OpenAI, OpenRouter, DeepSeek, Groq, Ollama, vLLM...)."""

from __future__ import annotations

import json

from ..config import Config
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
        payload: dict = {
            "model": self.cfg.model,
            "messages": self._convert(system, messages),
        }
        token_limit = max_tokens or self.cfg.max_output_tokens
        if self._new_style:
            payload["max_completion_tokens"] = token_limit
        else:
            payload["max_tokens"] = token_limit
            if self.cfg.temperature is not None:
                payload["temperature"] = self.cfg.temperature
        if tools:
            payload["tools"] = _tool_schema_openai(tools)
            payload["tool_choice"] = "auto"
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        return payload

    @staticmethod
    def _convert(system: str, messages: list[Message]) -> list[dict]:
        out: list[dict] = []
        if system:
            out.append({"role": "system", "content": system})
        for msg in messages:
            if msg.role == "system":
                continue
            if msg.role == "assistant":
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
