"""Data-structure tests.
"""

import os
import random
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

from _runner import run                                                         # noqa: E402
from streamguard.ds import (CountingBloomFilter, CountMinSketch, DistinctWindow,   # noqa: E402
                         LRUCache, MonotonicWindow, TopKHeap, UnionFind,
                         VelocityCounter)
from streamguard.engine.geo import haversine_km, implied_speed_kmh                 # noqa: E402


#   monotonic deque
def test_monotonic_matches_bruteforce():
    rng, w, mw, events = random.Random(1), 10.0, MonotonicWindow(10.0), []
    for i in range(2000):
        ts, value = i * 0.37, rng.uniform(0, 1000)
        events.append((ts, value))
        mw.push(ts, value)
        assert abs(mw.value(ts) - max(v for t, v in events if t >= ts - w)) < 1e-9


def test_monotonic_min_mode():
    mw = MonotonicWindow(100.0, "min")
    for i, v in enumerate([5, 3, 8, 1, 9]):
        mw.push(float(i), float(v))
    assert mw.value() == 1.0


def test_monotonic_expires():
    mw = MonotonicWindow(5.0)
    mw.push(0.0, 100.0)
    assert mw.value(0.0) == 100.0 and mw.value(10.0) is None


#   union-find
def test_union_find_components():
    uf = UnionFind()
    for a, b in [("a", "b"), ("b", "c"), ("x", "y")]:
        uf.union(a, b)
    assert uf.connected("a", "c") and not uf.connected("a", "x")
    assert uf.component_size("a") == 3 and uf.n_components == 2


def test_union_find_matches_bruteforce():
    """Cross-check against naive label propagation."""
    rng, n, uf = random.Random(7), 300, UnionFind()
    labels = list(range(n))
    for _ in range(600):
        a, b = rng.randrange(n), rng.randrange(n)
        uf.union(a, b)
        la, lb = labels[a], labels[b]
        if la != lb:
            labels = [la if x == lb else x for x in labels]
    for _ in range(400):
        a, b = rng.randrange(n), rng.randrange(n)
        assert uf.connected(a, b) == (labels[a] == labels[b])


def test_union_find_path_compression_is_flat():
    uf = UnionFind()
    for i in range(1, 5000):        # worst-case chain
        uf.union(i - 1, i)
    for i in range(5000):
        uf.find(i)
    assert uf.avg_path_length < 2.0, "path compression is not flattening the tree"


# bloom filter
def test_bloom_no_false_negatives():
    bf = CountingBloomFilter(5000, 0.01)
    keys = [f"device_{i}" for i in range(5000)]
    for k in keys:
        bf.add(k)
    assert all(k in bf for k in keys), "a Bloom filter must never false-negative"


def test_bloom_false_positive_rate_within_budget():
    bf = CountingBloomFilter(5000, 0.01)
    for i in range(5000):
        bf.add(f"device_{i}")
    fp = sum(1 for i in range(10000) if f"absent_{i}" in bf)
    assert fp / 10000 < 0.03, f"observed FP rate {fp / 10000}"


def test_bloom_counting_supports_removal():
    bf = CountingBloomFilter(1000, 0.01)
    bf.add("dev_1")
    assert "dev_1" in bf and bf.remove("dev_1") and "dev_1" not in bf
    assert bf.remove("never_added") is False


#  LRU cache
def test_lru_evicts_least_recently_used():
    c = LRUCache(3)
    for k, v in [("a", 1), ("b", 2), ("c", 3)]:
        c.put(k, v)
    c.get("a")                      # 'a' now recent -> 'b' is coldest
    c.put("d", 4)
    assert "b" not in c and all(k in c for k in "acd") and c.evictions == 1


def test_lru_update_does_not_grow():
    c = LRUCache(2)
    c.put("k", 1)
    c.put("k", 2)
    assert len(c) == 1 and c.get("k") == 2


def test_lru_matches_bruteforce():
    rng, cap, c, order = random.Random(3), 16, LRUCache(16), []
    for _ in range(3000):
        key = rng.randrange(40)
        c.put(key, key)
        if key in order:
            order.remove(key)
        order = [key, *order][:cap]
        assert sorted(c.keys_mru_first(cap)) == sorted(order)


#  top-K heap
def test_topk_matches_sorted():
    rng, k, heap = random.Random(11), 20, TopKHeap(20)
    values = [rng.uniform(0, 1000) for _ in range(5000)]
    for v in values:
        heap.push(v, v)
    assert [round(s, 6) for s, _ in heap.items()] == \
           [round(v, 6) for v in sorted(values, reverse=True)[:k]]


def test_topk_invariant_holds_throughout():
    rng, heap = random.Random(12), TopKHeap(8)
    for _ in range(2000):
        heap.push(rng.uniform(0, 100), None)
        assert heap.is_valid_heap()
    assert len(heap) == 8


#   rolling windows
def test_velocity_counter_expires():
    v = VelocityCounter(60.0)
    for i in range(10):
        v.add(float(i))
    assert v.count(9.0) == 10 and v.count(100.0) == 0


def test_distinct_window_counts_unique_keys():
    d = DistinctWindow(10.0)
    d.add(0.0, "m1"); d.add(1.0, "m1"); d.add(2.0, "m2")
    assert d.count(2.0) == 2 and d.count(50.0) == 0


def test_distinct_window_matches_bruteforce():
    rng, win, d, events = random.Random(5), 12.0, DistinctWindow(12.0), []
    for i in range(1500):
        ts, key = i * 0.4, f"m{rng.randrange(15)}"
        events.append((ts, key))
        d.add(ts, key)
        assert d.count(ts) == len({k for t, k in events if t >= ts - win})


#   count-min sketch
def test_count_min_never_underestimates():
    rng, cms, truth = random.Random(9), CountMinSketch(), {}
    for _ in range(20000):
        key = f"merchant_{rng.randrange(500)}"
        cms.add(key)
        truth[key] = truth.get(key, 0) + 1
    assert all(cms.estimate(k) >= v for k, v in truth.items())


#  geography
def test_haversine_known_distance():
    km = haversine_km(19.0760, 72.8777, 28.6139, 77.2090)   # Mumbai -> Delhi
    assert 1100 < km < 1200, km


def test_impossible_travel_speed():
    assert implied_speed_kmh(19.0760, 72.8777, 0.0, 51.5074, -0.1278, 600.0) > 900


if __name__ == "__main__":
    sys.exit(run(globals()))
