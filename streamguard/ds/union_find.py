"""Union-Find — incremental connected components for fraud-ring detection.

Path compression + union by size => O(alpha(n)) amortised, effectively O(1).
"""

from typing import Dict, Hashable, List


class UnionFind:
    __slots__ = ("_parent", "_size", "_members", "_n_components", "_ops", "_hops")

    def __init__(self):
        self._parent: Dict[Hashable, Hashable] = {}
        self._size: Dict[Hashable, int] = {}
        self._members: Dict[Hashable, List[Hashable]] = {}
        self._n_components = 0
        self._ops = self._hops = 0      # instrumentation for the benchmark

    def add(self, x: Hashable) -> Hashable:
        if x not in self._parent:
            self._parent[x] = x
            self._size[x] = 1
            self._members[x] = [x]
            self._n_components += 1
        return x

    def find(self, x: Hashable) -> Hashable:
        self.add(x)
        root, hops = x, 0
        while self._parent[root] != root:       # pass 1: locate the root
            root = self._parent[root]
            hops += 1
        while self._parent[x] != root:          # pass 2: compress the path
            self._parent[x], x = root, self._parent[x]
        self._ops += 1
        self._hops += hops
        return root

    def union(self, a: Hashable, b: Hashable) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self._size[ra] < self._size[rb]:     # union by size
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size[rb]
        self._members[ra].extend(self._members.pop(rb))
        self._n_components -= 1
        return True

    def connected(self, a: Hashable, b: Hashable) -> bool:
        return self.find(a) == self.find(b)

    def component_size(self, x: Hashable) -> int:
        return self._size[self.find(x)]

    def components(self, min_size: int = 1) -> List[List[Hashable]]:
        out = [list(m) for m in self._members.values() if len(m) >= min_size]
        out.sort(key=len, reverse=True)
        return out

    @property
    def n_components(self) -> int:
        return self._n_components

    @property
    def n_elements(self) -> int:
        return len(self._parent)

    @property
    def avg_path_length(self) -> float:
        """Average hops per find — stays near 1 if compression is working."""
        return (self._hops / self._ops) if self._ops else 0.0
