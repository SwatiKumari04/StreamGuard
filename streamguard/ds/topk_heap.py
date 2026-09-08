"""Bounded MIN-heap — keep the K riskiest items from an unbounded stream.

Array layout: parent (i-1)//2, children 2i+1 and 2i+2.
"""

from typing import Any, List, Tuple


class TopKHeap:
    __slots__ = ("k", "_h", "_seq", "n_seen", "n_admitted")

    def __init__(self, k: int = 20):
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = k
        self._h: List[Tuple[float, int, Any]] = []   # (score, seq, payload)
        self._seq = self.n_seen = self.n_admitted = 0

    def _sift_up(self, i: int) -> None:
        item = self._h[i]
        while i > 0:
            p = (i - 1) >> 1
            if self._h[p][:2] <= item[:2]:
                break
            self._h[i] = self._h[p]
            i = p
        self._h[i] = item

    def _sift_down(self, i: int) -> None:
        n, item = len(self._h), self._h[i]
        while True:
            left = 2 * i + 1
            if left >= n:
                break
            right = left + 1
            small = right if right < n and self._h[right][:2] < self._h[left][:2] else left
            if item[:2] <= self._h[small][:2]:
                break
            self._h[i] = self._h[small]
            i = small
        self._h[i] = item

    def push(self, score: float, payload: Any) -> bool:
        """Offer an item; True if it entered the top K."""
        self.n_seen += 1
        self._seq += 1
        entry = (float(score), self._seq, payload)

        if len(self._h) < self.k:
            self._h.append(entry)
            self._sift_up(len(self._h) - 1)
        elif score <= self._h[0][0]:
            return False                    # O(1) reject: worse than the weakest
        else:
            self._h[0] = entry              # replace root, restore invariant
            self._sift_down(0)
        self.n_admitted += 1
        return True

    def peek_min(self):
        return self._h[0] if self._h else None

    def items(self) -> List[Tuple[float, Any]]:
        """Top-K, highest first. O(K log K)."""
        return [(e[0], e[2]) for e in sorted(self._h, key=lambda e: (-e[0], e[1]))]

    def __len__(self) -> int:
        return len(self._h)

    @property
    def admission_rate(self) -> float:
        return self.n_admitted / self.n_seen if self.n_seen else 0.0

    def is_valid_heap(self) -> bool:
        """Test hook: verify the min-heap invariant everywhere."""
        n = len(self._h)
        return all(self._h[i][:2] <= self._h[c][:2]
                   for i in range(n) for c in (2 * i + 1, 2 * i + 2) if c < n)
