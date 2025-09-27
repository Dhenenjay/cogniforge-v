"""Event streaming utilities for Cogniforge."""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from typing import Any, Dict, List, Tuple

EventPayload = Dict[str, Any]


class EventBus:
    """Thread-safe event fan-out for server-sent events."""

    def __init__(self, history_size: int = 128) -> None:
        if history_size <= 0:
            raise ValueError("history_size must be positive")
        self._history = deque(maxlen=history_size)
        self._subscribers: List[Tuple[asyncio.Queue, asyncio.AbstractEventLoop]] = []
        self._lock = threading.Lock()

    def emit(self, event: EventPayload) -> None:
        """Broadcast an event dictionary to all active subscribers."""

        payload = self._validate(event)
        with self._lock:
            self._history.append(payload)
            subscribers = list(self._subscribers)
        for queue, loop in subscribers:
            if loop.is_closed():
                continue
            if loop.is_running():
                loop.call_soon_threadsafe(queue.put_nowait, payload)

    async def register(self) -> Tuple[List[EventPayload], asyncio.Queue]:
        """Register a subscriber and return (history, queue)."""

        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        with self._lock:
            history = list(self._history)
            self._subscribers.append((queue, loop))
        return history, queue

    async def unregister(self, queue: asyncio.Queue) -> None:
        """Remove a subscriber queue from the fan-out list."""

        with self._lock:
            self._subscribers = [
                (existing_queue, loop)
                for existing_queue, loop in self._subscribers
                if existing_queue is not queue
            ]

    def history(self) -> List[EventPayload]:
        with self._lock:
            return list(self._history)

    @staticmethod
    def _validate(event: EventPayload) -> EventPayload:
        if not isinstance(event, dict):
            raise TypeError("event must be a dictionary")
        if "phase" not in event or "message" not in event:
            raise ValueError("event must include 'phase' and 'message' keys")
        metrics = event.get("metrics") or {}
        if not isinstance(metrics, dict):
            raise ValueError("'metrics' must be a dictionary")

        normalized_metrics = {str(key): value for key, value in metrics.items()}
        return {
            "phase": str(event["phase"]),
            "message": str(event["message"]),
            "metrics": normalized_metrics,
        }


event_bus = EventBus()

__all__ = ["event_bus", "EventBus"]
