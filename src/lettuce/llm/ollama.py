"""Ollama (local model) LLM backend."""

from __future__ import annotations

import aiohttp
import structlog

import json as json_module
from collections.abc import AsyncIterator

from .backend import CompletionRequest, CompletionResponse

log = structlog.get_logger()


class OllamaBackend:
    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str = "http://localhost:11434",
        max_tokens: int = 1024,
    ):
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._max_tokens = max_tokens

    @property
    def name(self) -> str:
        return "ollama"

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        messages = [{"role": "system", "content": request.system}]
        messages.extend({"role": m.role, "content": m.content} for m in request.messages)

        payload = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens or self._max_tokens,
            },
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self._base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                data = await resp.json()

        content = data.get("message", {}).get("content", "")
        eval_count = data.get("eval_count", 0)
        prompt_eval_count = data.get("prompt_eval_count", 0)

        log.debug(
            "ollama_completion",
            model=self._model,
            input_tokens=prompt_eval_count,
            output_tokens=eval_count,
        )

        return CompletionResponse(
            content=content,
            model=self._model,
            input_tokens=prompt_eval_count,
            output_tokens=eval_count,
            stop_reason=data.get("done_reason", ""),
        )

    async def stream(self, request: CompletionRequest) -> AsyncIterator[str]:
        messages = [{"role": "system", "content": request.system}]
        messages.extend({"role": m.role, "content": m.content} for m in request.messages)

        payload = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens or self._max_tokens,
            },
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self._base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.content:
                    line = line.strip()
                    if not line:
                        continue
                    data = json_module.loads(line)
                    content = data.get("message", {}).get("content", "")
                    if content:
                        yield content
