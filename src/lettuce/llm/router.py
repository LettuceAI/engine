"""Backend selection from config."""

from __future__ import annotations

from typing import Any

from .backend import LLMBackend
from .anthropic import AnthropicBackend
from .openai import OpenAIBackend
from .ollama import OllamaBackend
from .openrouter import OpenRouterBackend


_BACKENDS: dict[str, type] = {
    "anthropic": AnthropicBackend,
    "openai": OpenAIBackend,
    "ollama": OllamaBackend,
    "openrouter": OpenRouterBackend,
}


def create_backend(name: str, config: dict[str, Any] | None = None) -> LLMBackend:
    """Create an LLM backend by name with optional config overrides."""
    if name not in _BACKENDS:
        raise ValueError(f"Unknown backend '{name}'. Available: {list(_BACKENDS.keys())}")

    cls = _BACKENDS[name]
    kwargs = dict(config) if config else {}
    return cls(**kwargs)
