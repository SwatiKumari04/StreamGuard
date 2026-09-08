 
import hashlib
import math
from typing import Union

Key = Union[str, bytes]


class CountingBloomFilter:
    __slots__ = ("m", "k", "n_added", "_c", "_max")

    def __init__(self, expected_items: int = 100_000, false_positive_rate: float = 0.01):
        if expected_items <= 0:
            raise ValueError("expected_items must be positive")
        if not 0.0 < false_positive_rate < 1.0:
            raise ValueError("false_positive_rate must be in (0, 1)")
        ln2 = math.log(2)
        self.m = max(8, math.ceil(-(expected_items * math.log(false_positive_rate)) / ln2 ** 2))
        self.k = max(1, round((self.m / expected_items) * ln2))
        self._c = bytearray((self.m + 1) // 2)
        self._max = 15
        self.n_added = 0

    def _slots(self, key: Key):
        """Kirsch-Mitzenmacher double hashing: g_i = h1 + i*h2 mod m."""
        data = key.encode() if isinstance(key, str) else key
        d = hashlib.blake2b(data, digest_size=16).digest()
        h1 = int.from_bytes(d[:8], "little")
        h2 = int.from_bytes(d[8:], "little") | 1        # odd => better cycling
        for i in range(self.k):
            yield (h1 + i * h2) % self.m

    def _get(self, i: int) -> int:
        b = self._c[i >> 1]
        return b & 0x0F if i & 1 == 0 else b >> 4

    def _set(self, i: int, v: int) -> None:
        j, b = i >> 1, self._c[i >> 1]
        self._c[j] = (b & 0xF0) | (v & 0x0F) if i & 1 == 0 else (b & 0x0F) | ((v & 0x0F) << 4)

    def add(self, key: Key) -> None:
        for i in self._slots(key):
            c = self._get(i)
            if c < self._max:               # saturating counter
                self._set(i, c + 1)
        self.n_added += 1

    def remove(self, key: Key) -> bool:
        idxs = list(self._slots(key))
        if any(self._get(i) == 0 for i in idxs):
            return False                    # definitely never added
        for i in idxs:
            c = self._get(i)
            if c < self._max:
                self._set(i, c - 1)
        self.n_added = max(0, self.n_added - 1)
        return True

    def __contains__(self, key: Key) -> bool:
        return all(self._get(i) > 0 for i in self._slots(key))

    @property
    def estimated_fp_rate(self) -> float:
        if not self.n_added:
            return 0.0
        return (1 - math.exp(-self.k * self.n_added / self.m)) ** self.k

    @property
    def size_bytes(self) -> int:
        return len(self._c)

    def stats(self) -> dict:
        return {"bits": self.m, "hashes": self.k, "items": self.n_added,
                "bytes": self.size_bytes, "fp_rate": round(self.estimated_fp_rate, 5)}
