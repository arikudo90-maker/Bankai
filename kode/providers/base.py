"""Base provider: HTTP plumbing, SSE parsing, retries, error classification."""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from typing import Callable, Iterable, Iterator

from ..config import Config
from ..types import Message, Turn, Usage  # re-exported

OnText = Callable[[str], None] | None


class ProviderError(Exception):
    def __init__(self, message: str, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


class ContextOverflow(ProviderError):
    """The request exceeded the model's context window; caller should compact."""


class AuthError(ProviderError):
    pass


_OVERFLOW_MARKERS = (
    "context length",
    "context_length",
    "too many tokens",
    "maximum context",
    "prompt is too long",
    "input is too long",
    "reduce the length",
    "exceeds the maximum",
    "request too large",
)


def _looks_like_overflow(text: str) -> bool:
    lowered = (text or "").lower()
    return any(marker in lowered for marker in _OVERFLOW_MARKERS)


def iter_sse(resp) -> Iterator[str]:
    """Yield SSE payload strings from an open HTTP response."""
    data_lines: list[str] = []
    while True:
        raw = resp.readline()
        if not raw:
            break
        for line in raw.decode("utf-8", "replace").splitlines():
            if not line.strip():
                if data_lines:
                    yield "\n".join(data_lines)
                    data_lines = []
                continue
            if line.startswith(":"):
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
    if data_lines:
        yield "\n".join(data_lines)


def _chat_url(cfg: Config) -> str:
    base = cfg.base_url.rstrip("/")
    if cfg.kind == "anthropic":
        if base.endswith("/v1"):
            return base + "/messages"
        return base + "/v1/messages"
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _tool_schema_openai(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": t} for t in tools]


class Provider:
    """Subclasses implement _headers / _payload / _parse_stream / _parse_full."""

    name = "base"

    def __init__(self, cfg: Config):
        self.cfg = cfg

    # ---- hooks -----------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        raise NotImplementedError

    def _payload(
        self,
        system: str,
        messages: list[Message],
        tools: list[dict],
        max_tokens: int | None,
        stream: bool,
    ) -> dict:
        raise NotImplementedError

    def _parse_stream(self, resp, on_text: OnText) -> Turn:
        raise NotImplementedError

    def _parse_full(self, resp) -> Turn:
        raise NotImplementedError

    def _postprocess(self, turn: Turn, tools: list[dict]) -> Turn:
        return turn

    # ---- public ----------------------------------------------------------
    def complete(
        self,
        system: str,
        messages: list[Message],
        tools: list[dict],
        on_text: OnText = None,
        max_tokens: int | None = None,
        stream: bool = True,
    ) -> Turn:
        url = _chat_url(self.cfg)
        emitted = {"any": False}

        def emit(chunk: str) -> None:
            if not chunk:
                return
            emitted["any"] = True
            if on_text:
                on_text(chunk)

        payload = self._payload(system, messages, tools, max_tokens, stream)
        attempts = max(1, self.cfg.max_retries)
        last_error: Exception | None = None

        for attempt in range(attempts):
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=self._headers(),
                    method="POST",
                )
                resp = urllib.request.urlopen(req, timeout=self.cfg.request_timeout)
                try:
                    turn = (
                        self._parse_stream(resp, emit if on_text else None)
                        if stream
                        else self._parse_full(resp)
                    )
                finally:
                    resp.close()
                return self._postprocess(turn, tools)
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")
                last_error = ProviderError(
                    _short_error(exc.code, body), status=exc.code, body=body
                )
                if _looks_like_overflow(body):
                    raise ContextOverflow(
                        f"Context overflow ({exc.code})", status=exc.code, body=body
                    ) from exc
                if exc.code in (401, 403):
                    raise AuthError(
                        f"Auth ditolak ({exc.code}). Cek API key/provider. {body[:300]}",
                        status=exc.code,
                        body=body,
                    ) from exc
                # Some OpenAI-compatible servers reject stream_options; retry once without it.
                if (
                    exc.code in (400, 422)
                    and payload.get("stream_options") is not None
                    and "stream_options" in body
                ):
                    payload.pop("stream_options", None)
                    continue
                if exc.code in (408, 409, 425, 429, 500, 502, 503, 504) and attempt < attempts - 1:
                    if emitted["any"]:
                        raise last_error
                    time.sleep(_backoff(attempt))
                    continue
                raise last_error from exc
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
                last_error = ProviderError(f"Koneksi gagal: {exc}")
                if emitted["any"] or attempt >= attempts - 1:
                    raise last_error from exc
                time.sleep(_backoff(attempt))
            except ProviderError:
                raise
            except Exception as exc:  # malformed stream / JSON
                raise ProviderError(f"Respons provider tidak valid: {exc}") from exc

        raise last_error or ProviderError("Provider gagal tanpa detail")


def _backoff(attempt: int) -> float:
    return min(30.0, 1.5 ** attempt)


def _short_error(status: int, body: str) -> str:
    snippet = " ".join((body or "").split())[:400]
    return f"Provider error {status}: {snippet}"


def read_all(resp) -> bytes:
    chunks: list[bytes] = []
    while True:
        chunk = resp.read(65536)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def parse_json(data: bytes | str, label: str = "response") -> dict:
    try:
        obj = json.loads(data)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ProviderError(f"{label} bukan JSON valid: {str(data)[:300]}") from exc
    if isinstance(obj, dict) and obj.get("error"):
        err = obj["error"]
        message = err.get("message") if isinstance(err, dict) else str(err)
        raise ProviderError(str(message))
    return obj


def join_text(parts: Iterable[str]) -> str:
    return "".join(parts)


def usage_from(obj: dict | None) -> Usage:
    if not isinstance(obj, dict):
        return Usage()
    return Usage(
        input_tokens=int(obj.get("input_tokens") or obj.get("prompt_tokens") or 0),
        output_tokens=int(obj.get("output_tokens") or obj.get("completion_tokens") or 0),
    )
