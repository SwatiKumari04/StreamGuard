"""Benchmarks — prove the complexity claims instead of asserting them.

    python bench/benchmark.py

1. per-operation cost as n grows 50x  (flat row => constant time)
2. Bloom filter vs a Python set, in megabytes
3. end-to-end throughput, latency and accuracy
"""

import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from streamguard.data.generator import StreamGenerator                    # noqa: E402
from streamguard.ds import (CountingBloomFilter, CountMinSketch, LRUCache,  # noqa: E402
                         MonotonicWindow, TopKHeap, UnionFind)
from streamguard.engine import FraudEngine                                # noqa: E402

BAR = "=" * 74
SIZES = [10_000, 100_000, 500_000]
rng = random.Random(0)


def timed(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def row(label: str, build, work) -> None:
    """Print per-operation microseconds for each size in SIZES."""
    costs = []
    for n in SIZES:
        obj, data = build(n)
        costs.append(timed(lambda: work(obj, data)) / n * 1e6)
    print(f"{label:<26}" + "".join(f"{c:>13.3f} µs" for c in costs))


def bench_structures() -> None:
    print(BAR)
    print("1. PER-OPERATION COST vs INPUT SIZE  (flat row => constant time)")
    print(BAR)
    print(f"{'structure':<26}" + "".join(f"{f'n={s:,}':>16}" for s in SIZES))
    print("-" * 74)

    row("MonotonicWindow.push",
        lambda n: (MonotonicWindow(60.0), [(i * 0.001, rng.uniform(0, 1000)) for i in range(n)]),
        lambda o, d: [o.push(t, v) for t, v in d])
    row("UnionFind.union",
        lambda n: (UnionFind(), [(rng.randrange(n), rng.randrange(n)) for _ in range(n)]),
        lambda o, d: [o.union(a, b) for a, b in d])
    row("BloomFilter.add",
        lambda n: (CountingBloomFilter(n, 0.01), [f"dev_{i}" for i in range(n)]),
        lambda o, d: [o.add(k) for k in d])
    row("LRUCache.put",
        lambda n: (LRUCache(10_000), [rng.randrange(20_000) for _ in range(n)]),
        lambda o, d: [o.put(k, k) for k in d])
    row("TopKHeap.push (K=25)",
        lambda n: (TopKHeap(25), [rng.uniform(0, 1000) for _ in range(n)]),
        lambda o, d: [o.push(v, None) for v in d])
    row("CountMinSketch.add",
        lambda n: (CountMinSketch(), [f"m_{rng.randrange(5000)}" for _ in range(n)]),
        lambda o, d: [o.add(k) for k in d])

    print("\nEach row stays roughly flat across a 50x increase in n.")
    print("An O(n) structure would grow 50x across the same row.")

    print(f"\n{'-' * 74}\nTop-K by heap vs by full sort")
    n = 500_000
    vals = [rng.uniform(0, 1000) for _ in range(n)]
    h = TopKHeap(25)
    t_heap = timed(lambda: [h.push(v, None) for v in vals])
    t_sort = timed(lambda: sorted(vals, reverse=True)[:25])
    print(f"  heap, K=25, O(n log K) : {t_heap * 1000:8.1f} ms   memory O(K) = 25 items")
    print(f"  full sort,  O(n log n) : {t_sort * 1000:8.1f} ms   memory O(n) = {n:,} items")
    print("  (sort is fast because it is C, but it needs the whole stream in memory)")


def bench_memory() -> None:
    print(f"\n{BAR}\n2. MEMORY: counting Bloom filter vs a Python set\n{BAR}")
    n = 200_000
    keys = [f"device_fingerprint_{i:012d}" for i in range(n)]
    bf = CountingBloomFilter(n, 0.01)
    for k in keys:
        bf.add(k)
    set_bytes = sys.getsizeof(set(keys)) + sum(sys.getsizeof(k) for k in keys)
    measured = sum(1 for i in range(50_000) if f"absent_{i}" in bf) / 50_000

    print(f"  items stored          : {n:,}")
    print(f"  Python set            : {set_bytes / 1048576:8.2f} MB")
    print(f"  counting Bloom filter : {bf.size_bytes / 1048576:8.2f} MB"
          f"   ({set_bytes / bf.size_bytes:.0f}x smaller)")
    print(f"  measured FP rate      : {measured:8.4f}")
    print(f"  predicted FP rate     : {bf.estimated_fp_rate:8.4f}")


def bench_pipeline() -> None:
    print(f"\n{BAR}\n3. END-TO-END PIPELINE\n{BAR}")
    gen = StreamGenerator(n_cards=1000, seed=42)
    eng = FraudEngine(profile_capacity=5000, top_k=25)
    eng.blacklist_devices(gen.known_bad_devices)

    print(f"  training (3,000 clean txns, 100 trees) : "
          f"{timed(lambda: eng.train(gen.warmup(3000))):.2f} s")
    print(f"  calibrated anomaly floor               : {eng.anomaly_floor:.4f}")

    n = 20_000
    txns = list(gen.stream(n, fraud_rate=0.03))
    t0 = time.perf_counter()
    decisions = [eng.ingest(t) for t in txns]
    elapsed = time.perf_counter() - t0

    tp = fp = fn = tn = 0
    by_label = {}
    for txn, d in zip(txns, decisions):
        flagged, fraud = d.verdict != "ALLOW", txn.label != "legit"
        bucket = by_label.setdefault(txn.label, [0, 0])
        bucket[0] += flagged
        bucket[1] += 1
        tp, fp, fn, tn = (tp + (flagged and fraud), fp + (flagged and not fraud),
                          fn + (not flagged and fraud), tn + (not flagged and not fraud))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    lat = sorted(d.latency_us for d in decisions)

    print(f"\n  transactions scored                    : {n:,}")
    print(f"  wall clock                             : {elapsed:.2f} s")
    print(f"  throughput                             : {n / elapsed:,.0f} txn/sec")
    print(f"  latency  p50 / p95 / p99               : "
          f"{lat[n // 2]:.0f} / {lat[int(n * .95)]:.0f} / {lat[int(n * .99)]:.0f} µs")
    print(f"\n  confusion    TP {tp:<6} FP {fp:<6} FN {fn:<6} TN {tn:,}")
    print(f"  precision / recall / F1                : "
          f"{precision:.4f} / {recall:.4f} / {f1:.4f}")

    print("\n  recall by fraud pattern")
    for label in sorted(by_label):
        flagged, total = by_label[label]
        tag = "  (false-positive rate)" if label == "legit" else ""
        print(f"    {label:<20} {flagged / total:6.2%}  of {total:,}{tag}")

    s = eng.stats()
    print("\n  structure state after the run")
    print(f"    LRU            {s['lru']['size']}/{s['lru']['capacity']} profiles, "
          f"hit rate {s['lru']['hit_rate']:.1%}, {s['lru']['evictions']} evictions")
    print(f"    Union-Find     {s['graph']['entities']:,} entities in "
          f"{s['graph']['components']:,} components, "
          f"avg find path {s['graph']['avg_find_path']}")
    print(f"    Bloom filter   {s['bloom']['bytes'] / 1024:.0f} KB, "
          f"{s['bloom']['hashes']} hashes")
    print(f"    Top-K heap     admitted {s['alert_admission_rate']:.1%} of offers")
    print(f"    rings detected {len(eng.rings())}")


if __name__ == "__main__":
    bench_structures()
    bench_memory()
    bench_pipeline()
    print(f"\n{BAR}\ndone.\n")
