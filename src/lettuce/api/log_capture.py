"""Structured log broadcaster for live WebSocket streaming."""

from __future__ import annotations

import asyncio
from collections import defaultdict


class LogBroadcaster:
    """Captures structlog events and broadcasts to WebSocket clients per character."""

    def __init__(self):
        self._subscribers: dict[str, list[asyncio.Queue]] = defaultdict(list)

    def subscribe(self, slug: str) -> asyncio.Queue:
        """Add a subscriber for a character's logs. Returns a queue to read from."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=256)
        self._subscribers[slug].append(queue)
        return queue

    def unsubscribe(self, slug: str, queue: asyncio.Queue) -> None:
        """Remove a subscriber."""
        try:
            self._subscribers[slug].remove(queue)
        except ValueError:
            pass
        if not self._subscribers[slug]:
            del self._subscribers[slug]

    async def emit(self, slug: str, event: dict) -> None:
        """Broadcast a log event to all subscribers for a character."""
        for queue in list(self._subscribers.get(slug, [])):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                # Drop oldest to make room
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                try:
                    queue.put_nowait(event)
                except asyncio.QueueFull:
                    pass
