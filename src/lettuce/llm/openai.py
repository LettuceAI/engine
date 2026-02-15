"""OpenAI GPT LLM backend."""

from __future__ import annotations

import openai
import structlog

from collections.abc import AsyncIterator

from .backend import CompletionRequest, CompletionResponse

log = structlog.get_logger()


class OpenAIBackend:
    def __init__(self, model: str = "gpt-4o", max_tokens: int = 1024):
        self._client = openai.AsyncOpenAI()
        self._model = model
        self._max_tokens = max_tokens

    @property
    def name(self) -> str:
        return "openai"

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        messages = [{"role": "system", "content": request.system}]
        messages.extend({"role": m.role, "content": m.content} for m in request.messages)

        resp = await self._client.chat.completions.create(
            model=self._model,
            max_tokens=request.max_tokens or self._max_tokens,
            temperature=request.temperature,
            messages=messages,
        )

        choice = resp.choices[0]
        content = choice.message.content or ""
        usage = resp.usage

        log.debug(
            "openai_completion",
            model=self._model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )

        return CompletionResponse(
            content=content,
            model=self._model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            stop_reason=choice.finish_reason or "",
        )

    async def stream(self, request: CompletionRequest) -> AsyncIterator[str]:
        messages = [{"role": "system", "content": request.system}]
        messages.extend({"role": m.role, "content": m.content} for m in request.messages)

        resp = await self._client.chat.completions.create(
            model=self._model,
            max_tokens=request.max_tokens or self._max_tokens,
            temperature=request.temperature,
            messages=messages,
            stream=True,
        )

        async for chunk in resp:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                yield delta.content
