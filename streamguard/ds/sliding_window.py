"""Rolling-window counters — payments and distinct merchants per minute.
"""

from collections import deque
from typing import Any, List


class VelocityCounter:
    """Events inside a rolling time window."""

    __slots__ = ("window", "_events", "_total")

    def __init__(self, window_seconds: float):
        self.window = float(window_seconds)
        self._events = deque()
        self._total = 0

    def add(self, ts: float) -> int:
        self._events.append(ts)
        self._total += 1
        self._expire(ts)
        return len(self._events)

    def _expire(self, now: float) -> None:
        cutoff = now - self.window
        while self._events and self._events[0] < cutoff:
            self._events.popleft()

    def count(self, now: float) -> int:
        self._expire(now)
        return len(self._events)

    @property
    def lifetime_total(self) -> int:
        return self._total

    def __len__(self) -> int:
        return len(self._events)


class DistinctWindow:
    """Distinct keys inside a rolling time window."""

    __slots__ = ("window", "_events", "_counts")

    def __init__(self, window_seconds: float):
        self.window = float(window_seconds)
        self._events = deque()      # (ts, key) in arrival order
        self._counts = {}           # key -> occurrences still in the window

    def add(self, ts: float, key: Any) -> int:
        self._events.append((ts, key))
        self._counts[key] = self._counts.get(key, 0) + 1
        self._expire(ts)
        return len(self._counts)

    def _expire(self, now: float) -> None:
        cutoff = now - self.window
        while self._events and self._events[0][0] < cutoff:
            _, key = self._events.popleft()
            c = self._counts.get(key, 0) - 1
            if c <= 0:
                self._counts.pop(key, None)
            else:
                self._counts[key] = c

    def count(self, now: float) -> int:
        self._expire(now)
        return len(self._counts)

    def keys(self, now: float) -> List[Any]:
        self._expire(now)
        return list(self._counts)

    def __len__(self) -> int:
        return len(self._counts)
