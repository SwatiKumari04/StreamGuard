"""Count-Min sketch — approximate frequency in fixed memory.
 """

import hashlib
import math
from typing import Union

Key = Union[str, bytes]


class CountMinSketch:
    __slots__ = ("w", "d", "_t", "_total")

    def __init__(self, epsilon: float = 0.001, delta: float = 0.01):
        self.w = math.ceil(math.e / epsilon)
        self.d = math.ceil(math.log(1.0 / delta))
        self._t = [[0] * self.w for _ in range(self.d)]
        self._total = 0

    def _indices(self, key: Key):
        data = key.encode() if isinstance(key, str) else key
        dg = hashlib.blake2b(data, digest_size=16).digest()
        h1 = int.from_bytes(dg[:8], "little")
        h2 = int.from_bytes(dg[8:], "little") | 1
        for i in range(self.d):
            yield i, (h1 + i * h2) % self.w

    def add(self, key: Key, count: int = 1) -> None:
        for row, col in self._indices(key):
            self._t[row][col] += count
        self._total += count

    def estimate(self, key: Key) -> int:
        return min(self._t[r][c] for r, c in self._indices(key))

    def relative_frequency(self, key: Key) -> float:
        return self.estimate(key) / self._total if self._total else 0.0

    @property
    def total(self) -> int:
        return self._total

    def stats(self) -> dict:
        return {"width": self.w, "depth": self.d,
                "cells": self.w * self.d, "total": self._total}
