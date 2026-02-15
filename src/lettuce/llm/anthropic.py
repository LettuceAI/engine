"""Claude / Anthropic LLM backend."""

from __future__ import annotations

import anthropic
import structlog

from collections.abc import AsyncIterator

from .backend import CompletionRequest, CompletionResponse

log = structlog.get_logger()


class AnthropicBackend:
    def __init__(self, model: str = "claude-sonnet-4-5-20250929", max_tokens: int = 1024):
        self._client = anthropic.AsyncAnthropic()
        self._model = model
        self._max_tokens = max_tokens

    @property
    def name(self) -> str:
        return "anthropic"

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        messages = [{"role": m.role, "content": m.content} for m in request.messages]

        resp = await self._client.messages.create(
            model=self._model,
            max_tokens=request.max_tokens or self._max_tokens,
            temperature=request.temperature,
            system=request.system,
            messages=messages,
        )

        content = resp.content[0].text if resp.content else ""
        log.debug(
            "anthropic_completion",
            model=self._model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )

        return CompletionResponse(
            content=content,
            model=self._model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            stop_reason=resp.stop_reason or "",
        )

    async def stream(self, request: CompletionRequest) -> AsyncIterator[str]:
        messages = [{"role": m.role, "content": m.content} for m in request.messages]

        async with self._client.messages.stream(
            model=self._model,
            max_tokens=request.max_tokens or self._max_tokens,
            temperature=request.temperature,
            system=request.system,
            messages=messages,
        ) as stream:
            async for text in stream.text_stream:
                yield text
