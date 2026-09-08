"""Sliding-window max/min in O(1) amortised.
Amortised O(1): each element is pushed once and popped at most once.
"""

from collections import deque
from typing import Literal, Optional


class MonotonicWindow:
    __slots__ = ("window", "mode", "_dq", "_count")

    def __init__(self, window_seconds: float, mode: Literal["max", "min"] = "max"):
        self.window = float(window_seconds)
        self.mode = mode
        self._dq = deque()          # (timestamp, value), monotonic in value
        self._count = 0

    def push(self, ts: float, value: float) -> None:
        if self.mode == "max":
            while self._dq and self._dq[-1][1] <= value:
                self._dq.pop()
        else:
            while self._dq and self._dq[-1][1] >= value:
                self._dq.pop()
        self._dq.append((ts, value))
        self._count += 1
        self.evict(ts)

    def evict(self, now: float) -> None:
        cutoff = now - self.window
        while self._dq and self._dq[0][0] < cutoff:
            self._dq.popleft()

    def value(self, now: Optional[float] = None) -> Optional[float]:
        if now is not None:
            self.evict(now)
        return self._dq[0][1] if self._dq else None

    def __len__(self) -> int:
        return len(self._dq)

    @property
    def total_pushed(self) -> int:
        return self._count
