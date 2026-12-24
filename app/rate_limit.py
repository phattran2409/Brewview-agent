import time
from collections import deque


class SlidingWindowLimiter:
    """In-memory per-key limit. Enough for one local process; replace with Redis when scaled out."""

    def __init__(self, limit: int, window_seconds: float = 60.0, clock=time.monotonic):
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        now = self._clock()
        hits = self._hits.setdefault(key, deque())
        while hits and hits[0] <= now - self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            return False
        hits.append(now)
        return True
