"""Provider factory."""

from __future__ import annotations

from ..config import Config, ConfigError
from .base import ContextOverflow, Provider, ProviderError, Turn, Usage
from .fake import FakeProvider, build_demo_provider

__all__ = [
    "ContextOverflow",
    "Provider",
    "ProviderError",
    "Turn",
    "Usage",
    "FakeProvider",
    "build_demo_provider",
    "build_provider",
]


def build_provider(cfg: Config, demo: bool = False) -> Provider:
    if demo:
        return build_demo_provider()
    if cfg.kind == "anthropic":
        from .anthropic import AnthropicProvider

        return AnthropicProvider(cfg)
    if cfg.kind == "openai":
        from .openai import OpenAIProvider

        return OpenAIProvider(cfg)
    raise ConfigError(f"Provider kind tidak dikenal: {cfg.kind}")
