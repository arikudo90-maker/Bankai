"""Provider presets and layered configuration (file -> env -> CLI)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(Exception):
    pass


PRESETS: dict[str, dict] = {
    "anthropic": {
        "kind": "anthropic",
        "base_url": "https://api.anthropic.com",
        "model": "claude-sonnet-4-5",
        "key_env": "ANTHROPIC_API_KEY",
        "context_window": 200_000,
    },
    "openai": {
        "kind": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4.1",
        "key_env": "OPENAI_API_KEY",
        "context_window": 128_000,
    },
    "openrouter": {
        "kind": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "anthropic/claude-sonnet-4",
        "key_env": "OPENROUTER_API_KEY",
        "context_window": 200_000,
    },
    "deepseek": {
        "kind": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "key_env": "DEEPSEEK_API_KEY",
        "context_window": 64_000,
    },
    "groq": {
        "kind": "openai",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "key_env": "GROQ_API_KEY",
        "context_window": 128_000,
    },
    "ollama": {
        "kind": "openai",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5-coder:7b",
        "key_env": None,
        "context_window": 32_768,
    },
    "lmstudio": {
        "kind": "openai",
        "base_url": "http://localhost:1234/v1",
        "model": "local-model",
        "key_env": None,
        "context_window": 32_768,
    },
    "custom": {
        "kind": "openai",
        "base_url": "",
        "model": "",
        "key_env": "KODE_API_KEY",
        "context_window": 128_000,
    },
}

AUTODETECT_ORDER = [
    ("ANTHROPIC_API_KEY", "anthropic"),
    ("OPENAI_API_KEY", "openai"),
    ("OPENROUTER_API_KEY", "openrouter"),
    ("DEEPSEEK_API_KEY", "deepseek"),
    ("GROQ_API_KEY", "groq"),
]


@dataclass
class Config:
    provider: str = "openai"
    kind: str = "openai"
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    context_window: int = 128_000
    max_output_tokens: int = 8192
    temperature: float | None = 0.2
    approval: str = "ask"  # ask | auto | yolo
    max_turns: int = 0  # 0 = unlimited
    compact_at: float = 0.72
    keep_tail: int = 8
    max_tool_output: int = 60_000
    request_timeout: int = 600
    max_retries: int = 5
    shell_timeout: int = 120
    allow_outside: bool = False
    workspace: str = ""
    session_dir: str = ""

    @property
    def summary(self) -> str:
        return f"{self.provider}:{self.model} @ {self.base_url}"


def _read_json(path: Path) -> dict:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else None


def _as_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value, default: float | None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _is_local(url: str) -> bool:
    lowered = (url or "").lower()
    return "localhost" in lowered or "127.0.0.1" in lowered or "0.0.0.0" in lowered


def _autodetect_provider() -> str:
    for env_name, provider in AUTODETECT_ORDER:
        if _env(env_name):
            return provider
    return "openai"


def _keyword_window(model: str) -> int | None:
    name = (model or "").lower()
    if "claude" in name:
        return 200_000
    if name.startswith(("o1", "o3", "o4")) or "gpt-5" in name:
        return 200_000
    if "gpt-4.1" in name or "gpt-4o" in name:
        return 128_000
    if "deepseek" in name:
        return 64_000
    if "qwen" in name:
        return 32_768
    if "llama" in name:
        return 128_000
    return None


def load(
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    approval: str | None = None,
    max_turns: int | None = None,
    context_window: int | None = None,
    workspace: str | None = None,
    allow_outside: bool = False,
) -> Config:
    global_cfg = _read_json(Path.home() / ".kode" / "config.json")
    root = Path(workspace or os.getcwd()).resolve()
    project_cfg = _read_json(root / ".kode" / "config.json")
    merged: dict = {**global_cfg, **project_cfg}

    provider_name = (
        provider
        or _env("KODE_PROVIDER")
        or merged.get("provider")
        or _autodetect_provider()
    ).strip().lower()

    preset = PRESETS.get(provider_name, PRESETS["custom"]).copy()
    if provider_name in merged.get("providers", {}):
        preset.update(merged["providers"][provider_name])

    chosen_model = (
        model
        or _env("KODE_MODEL")
        or merged.get("model")
        or preset.get("model")
        or ""
    )
    chosen_base = (
        base_url
        or _env("KODE_BASE_URL")
        or merged.get("base_url")
        or preset.get("base_url")
        or ""
    )

    key_env = preset.get("key_env")
    api_key = (
        _env("KODE_API_KEY")
        or (_env(key_env) if key_env else None)
        or merged.get("api_key")
        or ""
    )
    if not api_key and key_env != "KODE_API_KEY":
        api_key = _env("KODE_API_KEY") or ""

    window = (
        context_window
        or _as_int(_env("KODE_CONTEXT_WINDOW"), 0)
        or _as_int(merged.get("context_window"), 0)
        or _as_int(preset.get("context_window"), 0)
        or _keyword_window(chosen_model)
        or 128_000
    )

    cfg = Config(
        provider=provider_name,
        kind=str(preset.get("kind") or "openai"),
        model=chosen_model,
        base_url=chosen_base.rstrip("/"),
        api_key=api_key,
        context_window=window,
        max_output_tokens=_as_int(merged.get("max_output_tokens"), 8192),
        temperature=_as_float(merged.get("temperature"), 0.2),
        approval=(approval or _env("KODE_APPROVAL") or merged.get("approval") or "ask"),
        max_turns=max_turns if max_turns is not None else _as_int(merged.get("max_turns"), 0),
        compact_at=_as_float(merged.get("compact_at"), 0.72) or 0.72,
        keep_tail=_as_int(merged.get("keep_tail"), 8),
        max_tool_output=_as_int(merged.get("max_tool_output"), 60_000),
        request_timeout=_as_int(merged.get("request_timeout"), 600),
        max_retries=_as_int(merged.get("max_retries"), 5),
        shell_timeout=_as_int(merged.get("shell_timeout"), 120),
        allow_outside=bool(allow_outside or merged.get("allow_outside")),
        workspace=str(root),
        session_dir=str(root / ".kode" / "sessions"),
    )

    if cfg.approval not in ("ask", "auto", "yolo"):
        cfg.approval = "ask"
    if not cfg.model:
        raise ConfigError(
            "Model belum diatur. Pakai --model, set KODE_MODEL, atau isi .kode/config.json."
        )
    if not cfg.base_url:
        raise ConfigError("base_url belum diatur untuk provider ini.")
    if not cfg.api_key and not _is_local(cfg.base_url):
        raise ConfigError(
            f"API key untuk '{cfg.provider}' tidak ditemukan. "
            f"Set {key_env or 'KODE_API_KEY'} atau KODE_API_KEY, "
            "atau jalankan `kode --demo` untuk mencoba tanpa API key."
        )
    return cfg


def mask_key(key: str) -> str:
    if not key:
        return "(none)"
    if len(key) <= 8:
        return "*" * len(key)
    return key[:4] + "…" + key[-4:]
