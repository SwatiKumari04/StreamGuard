"""LRU cache — hash map + doubly linked list, O(1) worst case.

dict          -> O(1) lookup by key
doubly linked -> O(1) unlink (needs the predecessor, so not singly linked)

"""

from typing import Any, Callable, Iterator, List, Optional, Tuple


class _Node:
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key: Any = None, value: Any = None):
        self.key, self.value = key, value
        self.prev = self.next = None


class LRUCache:
    __slots__ = ("capacity", "_map", "_head", "_tail", "hits", "misses",
                 "evictions", "_on_evict")

    def __init__(self, capacity: int = 1024,
                 on_evict: Optional[Callable[[Any, Any], None]] = None):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._map = {}
        self._head, self._tail = _Node(), _Node()
        self._head.next, self._tail.prev = self._tail, self._head
        self.hits = self.misses = self.evictions = 0
        self._on_evict = on_evict

    def _unlink(self, n: _Node) -> None:
        n.prev.next, n.next.prev = n.next, n.prev

    def _push_front(self, n: _Node) -> None:
        n.prev, n.next = self._head, self._head.next
        self._head.next.prev = n
        self._head.next = n

    def _touch(self, n: _Node) -> None:
        self._unlink(n)
        self._push_front(n)

    def get(self, key: Any, default: Any = None) -> Any:
        n = self._map.get(key)
        if n is None:
            self.misses += 1
            return default
        self.hits += 1
        self._touch(n)
        return n.value

    def put(self, key: Any, value: Any) -> None:
        n = self._map.get(key)
        if n is not None:
            n.value = value
            self._touch(n)
            return
        if len(self._map) >= self.capacity:
            self._evict()
        n = _Node(key, value)
        self._map[key] = n
        self._push_front(n)

    def get_or_create(self, key: Any, factory: Callable[[], Any]) -> Any:
        """The engine's hot path: fetch, or build and insert if absent."""
        n = self._map.get(key)
        if n is not None:
            self.hits += 1
            self._touch(n)
            return n.value
        self.misses += 1
        value = factory()
        self.put(key, value)
        return value

    def _evict(self) -> None:
        victim = self._tail.prev
        if victim is self._head:
            return
        self._unlink(victim)
        del self._map[victim.key]
        self.evictions += 1
        if self._on_evict:
            self._on_evict(victim.key, victim.value)

    def __len__(self) -> int:
        return len(self._map)

    def __contains__(self, key: Any) -> bool:
        return key in self._map

    def keys_mru_first(self, limit: int = 10) -> List[Any]:
        out, n = [], self._head.next
        while n is not self._tail and len(out) < limit:
            out.append(n.key)
            n = n.next
        return out

    def items(self) -> Iterator[Tuple[Any, Any]]:
        n = self._head.next
        while n is not self._tail:
            yield n.key, n.value
            n = n.next

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def stats(self) -> dict:
        return {"size": len(self._map), "capacity": self.capacity, "hits": self.hits,
                "misses": self.misses, "evictions": self.evictions,
                "hit_rate": round(self.hit_rate, 4)}
