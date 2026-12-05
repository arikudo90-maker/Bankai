"""Native Anthropic Messages API provider (streaming + tool use)."""

from __future__ import annotations

import json

from ..config import Config
from ..types import Message, ToolCall, Turn, Usage
from .base import Provider, ProviderError, iter_sse, parse_json, read_all, usage_from


class AnthropicProvider(Provider):
    name = "anthropic"

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "x-api-key": self.cfg.api_key,
            "anthropic-version": "2023-06-01",
        }

    def _payload(self, system, messages, tools, max_tokens, stream) -> dict:
        payload: dict = {
            "model": self.cfg.model,
            "max_tokens": max_tokens or self.cfg.max_output_tokens,
            "messages": self._convert(messages),
        }
        if system:
            payload["system"] = system
        if self.cfg.temperature is not None:
            payload["temperature"] = self.cfg.temperature
        if tools:
            payload["tools"] = [
                {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "input_schema": t.get("parameters") or {"type": "object", "properties": {}},
                }
                for t in tools
            ]
        if stream:
            payload["stream"] = True
        return payload

    @staticmethod
    def _convert(messages: list[Message]) -> list[dict]:
        out: list[dict] = []
        for msg in messages:
            if msg.role == "assistant":
                blocks: list[dict] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id or "call_0",
                            "name": tc.name,
                            "input": tc.args,
                        }
                    )
                if not blocks:
                    blocks.append({"type": "text", "text": "(empty)"})
                out.append({"role": "assistant", "content": blocks})
            elif msg.role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "call_0",
                    "content": msg.content or "",
                }
                if (
                    out
                    and out[-1]["role"] == "user"
                    and all(b.get("type") == "tool_result" for b in out[-1]["content"])
                ):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            elif msg.role == "user":
                out.append({"role": "user", "content": [{"type": "text", "text": msg.content or " "}]})
            # system messages are passed separately

        merged: list[dict] = []
        for item in out:
            if merged and merged[-1]["role"] == item["role"]:
                merged[-1]["content"].extend(item["content"])
            else:
                merged.append({"role": item["role"], "content": list(item["content"])})
        return merged

    def _parse_stream(self, resp, on_text) -> Turn:
        text_parts: list[str] = []
        calls: dict[int, dict] = {}
        usage = Usage()
        stop_reason = ""

        for data in iter_sse(resp):
            event = parse_json(data, "event")
            etype = event.get("type")
            if etype == "error":
                err = event.get("error") or {}
                raise ProviderError(str(err.get("message") or "stream error"))
            if etype == "message_start":
                usage.input_tokens = int(
                    ((event.get("message") or {}).get("usage") or {}).get("input_tokens") or 0
                )
            elif etype == "content_block_start":
                idx = int(event.get("index", 0))
                block = event.get("content_block") or {}
                if block.get("type") == "tool_use":
                    calls[idx] = {
                        "id": block.get("id") or f"call_{idx}",
                        "name": block.get("name") or "",
                        "json": "",
                    }
                elif block.get("type") == "text" and block.get("text"):
                    text_parts.append(block["text"])
                    if on_text:
                        on_text(block["text"])
            elif etype == "content_block_delta":
                idx = int(event.get("index", 0))
                delta = event.get("delta") or {}
                if delta.get("type") == "text_delta":
                    chunk = delta.get("text") or ""
                    if chunk:
                        text_parts.append(chunk)
                        if on_text:
                            on_text(chunk)
                elif delta.get("type") == "input_json_delta":
                    if idx in calls:
                        calls[idx]["json"] += delta.get("partial_json") or ""
            elif etype == "message_delta":
                stop_reason = (event.get("delta") or {}).get("stop_reason") or stop_reason
                usage.output_tokens = int((event.get("usage") or {}).get("output_tokens") or usage.output_tokens)

        return Turn(
            text="".join(text_parts),
            tool_calls=_finalize(calls),
            stop_reason=stop_reason,
            usage=usage,
        )

    def _parse_full(self, resp) -> Turn:
        obj = parse_json(read_all(resp))
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in obj.get("content") or []:
            if block.get("type") == "text":
                text_parts.append(block.get("text") or "")
            elif block.get("type") == "tool_use":
                calls.append(
                    ToolCall(
                        id=str(block.get("id") or f"call_{len(calls)}"),
                        name=str(block.get("name") or ""),
                        args=block.get("input") if isinstance(block.get("input"), dict) else {},
                    )
                )
        return Turn(
            text="".join(text_parts),
            tool_calls=calls,
            stop_reason=obj.get("stop_reason") or "",
            usage=usage_from(obj.get("usage")),
        )


def _finalize(calls: dict[int, dict]) -> list[ToolCall]:
    out: list[ToolCall] = []
    for idx in sorted(calls):
        slot = calls[idx]
        if not slot["name"]:
            continue
        raw = slot["json"].strip()
        args: dict = {}
        if raw:
            try:
                parsed = json.loads(raw)
                args = parsed if isinstance(parsed, dict) else {"__raw__": raw}
            except json.JSONDecodeError:
                args = {"__raw__": raw}
        out.append(ToolCall(id=slot["id"], name=slot["name"], args=args))
    return out
