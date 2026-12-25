"""Authenticated WebSocket subscription manager with bounded per-client queues."""
from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any


class WebSocketManager:
    """Broadcasts structured event envelopes without blocking training on slow clients."""

    def __init__(self, *, max_queue_size: int = 128) -> None:
        self.max_queue_size = max_queue_size
        self._channels: dict[str, set[asyncio.Queue[dict[str, Any]]]] = defaultdict(set)
        self._seq = 0

    def subscribe(self, channel: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self.max_queue_size)
        self._channels[channel].add(q)
        return q

    def unsubscribe(self, channel: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._channels.get(channel)
        if subs is not None:
            subs.discard(queue)
            if not subs:
                del self._channels[channel]

    def publish(self, channel: str, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._seq += 1
        envelope = {
            "seq": self._seq,
            "channel": channel,
            "event_type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
        }
        subs = list(self._channels.get(channel, ()))
        for q in subs:
            if q.full():
                try:
                    q.get_nowait()  # Drop oldest transient event for slow client
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(envelope)
            except asyncio.QueueFull:
                pass
        return envelope
