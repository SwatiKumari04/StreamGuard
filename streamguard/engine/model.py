"""Isolation Forest, implemented from scratch. No scikit-learn.

    E[h(x)] = mean path length over t trees
    c(n)    = 2*H(n-1) - 2(n-1)/n          normalising constant
    s(x)    = 2 ** (-E[h(x)] / c(n))       1 = anomaly, 0.5 = no structure

train O(t*psi*log psi) | score O(t*log psi) = O(1) for fixed params
"""

import json
import math
import random
from typing import List, Optional, Sequence

Vector = Sequence[float]


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "size")

    def __init__(self):
        self.feature, self.threshold = -1, 0.0
        self.left = self.right = None
        self.size = 0                   # points reaching this node (leaves only)

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def average_path_length(n: int) -> float:
    """c(n): expected path length of an unsuccessful search in a random BST."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n)


class IsolationTree:
    __slots__ = ("root", "height_limit")

    def __init__(self, height_limit: int):
        self.root: Optional[_Node] = None
        self.height_limit = height_limit

    def fit(self, data: List[Vector], rng: random.Random) -> "IsolationTree":
        self.root = self._grow(data, 0, rng)
        return self

    def _grow(self, data: List[Vector], depth: int, rng: random.Random) -> _Node:
        node = _Node()
        n = len(data)
        if depth >= self.height_limit or n <= 1:
            node.size = n
            return node

        # pick a random feature that actually varies
        candidates = list(range(len(data[0])))
        rng.shuffle(candidates)
        chosen, lo, hi = -1, 0.0, 0.0
        for f in candidates:
            cmin = min(r[f] for r in data)
            cmax = max(r[f] for r in data)
            if cmax - cmin > 1e-12:
                chosen, lo, hi = f, cmin, cmax
                break
        if chosen == -1:                        # all rows identical
            node.size = n
            return node

        node.feature = chosen
        node.threshold = rng.uniform(lo, hi)
        left = [r for r in data if r[chosen] < node.threshold]
        right = [r for r in data if r[chosen] >= node.threshold]
        if not left or not right:               # degenerate split
            node.size = n
            return node

        node.left = self._grow(left, depth + 1, rng)
        node.right = self._grow(right, depth + 1, rng)
        return node

    def path_length(self, x: Vector) -> float:
        node, depth = self.root, 0
        while node is not None and not node.is_leaf:
            node = node.left if x[node.feature] < node.threshold else node.right
            depth += 1
        if node is not None and node.size > 1:  # leaf holds several points
            depth += average_path_length(node.size)
        return float(depth)


class IsolationForest:
    def __init__(self, n_trees: int = 100, sample_size: int = 256, seed: int = 7):
        self.n_trees, self.sample_size, self.seed = n_trees, sample_size, seed
        self.trees: List[IsolationTree] = []
        self._c, self.n_features, self.fitted = 1.0, 0, False

    def fit(self, data: List[Vector]) -> "IsolationForest":
        if not data:
            raise ValueError("cannot fit on an empty dataset")
        rng = random.Random(self.seed)
        self.n_features = len(data[0])
        psi = min(self.sample_size, len(data))
        # log2(psi) is the average depth of a balanced tree over psi points;
        # anything unisolated by then is normal, so deeper adds cost not signal
        limit = max(1, math.ceil(math.log2(psi)))
        self._c = average_path_length(psi)
        self.trees = [
            IsolationTree(limit).fit(rng.sample(data, psi) if len(data) > psi else list(data), rng)
            for _ in range(self.n_trees)
        ]
        self.fitted = True
        return self

    def score(self, x: Vector) -> float:
        """Anomaly score in (0, 1); higher = more anomalous."""
        if not self.fitted:
            return 0.5
        expected = sum(t.path_length(x) for t in self.trees) / len(self.trees)
        return 2.0 ** (-expected / self._c) if self._c > 0 else 0.5

    def to_json(self) -> str:
        def enc(n):
            if n is None:
                return None
            return {"s": n.size} if n.is_leaf else {
                "f": n.feature, "t": n.threshold, "l": enc(n.left), "r": enc(n.right)}
        return json.dumps({"n_trees": self.n_trees, "sample_size": self.sample_size,
                           "seed": self.seed, "c": self._c, "n_features": self.n_features,
                           "trees": [enc(t.root) for t in self.trees]})

    @classmethod
    def from_json(cls, blob: str) -> "IsolationForest":
        p = json.loads(blob)
        f = cls(p["n_trees"], p["sample_size"], p["seed"])
        f._c, f.n_features = p["c"], p["n_features"]

        def dec(d):
            if d is None:
                return None
            node = _Node()
            if "s" in d:
                node.size = d["s"]
                return node
            node.feature, node.threshold = d["f"], d["t"]
            node.left, node.right = dec(d["l"]), dec(d["r"])
            return node

        for root in p["trees"]:
            tree = IsolationTree(1)
            tree.root = dec(root)
            f.trees.append(tree)
        f.fitted = True
        return f
