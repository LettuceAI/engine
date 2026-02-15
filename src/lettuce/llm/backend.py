"""Abstract LLM backend protocol."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class Message:
    role: str  # "user" or "assistant"
    content: str


@dataclass
class CompletionRequest:
    system: str
    messages: list[Message]
    max_tokens: int = 1024
    temperature: float = 0.9
    stop_sequences: list[str] = field(default_factory=list)


@dataclass
class CompletionResponse:
    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""


@runtime_checkable
class LLMBackend(Protocol):
    async def complete(self, request: CompletionRequest) -> CompletionResponse: ...

    async def stream(self, request: CompletionRequest) -> AsyncIterator[str]:
        """Stream response chunks. Default: yield full response as one chunk."""
        response = await self.complete(request)
        yield response.content

    @property
    def name(self) -> str: ...
