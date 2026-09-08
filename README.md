# StreamGuard

**Real-time transaction fraud detection built on seven hand-written data structures and an isolation forest implemented from scratch.**

Every algorithm in this repository is written from first principles. There is no
`heapq`, no `collections.OrderedDict`, no `numpy`, no `scikit-learn`. FastAPI and
Uvicorn are the only dependencies, and they only serve HTTP.

```
20,000 transactions scored in 2.64 s   ->   7,567 txn/sec
latency  p50 116 µs   p95 156 µs   p99 245 µs
precision 0.994   recall 0.995   F1 0.994
false-positive rate 0.20%
```

~2,100 lines of Python across 20 modules — no file over 200 lines, and every
data structure under 120. Plus a 3-file vanilla-JS dashboard.

---

## Quick start

```bash
pip install -r requirements.txt
python run.py                 # dashboard at http://127.0.0.1:8000
```

It runs locally — no hosting required. `DEMO.md` has the three-minute demo
walkthrough and, if you want a public link, one-page deployment instructions
(a `Dockerfile` is included and the app reads `$PORT`).

```bash
python tests/test_ds.py       # 20 data-structure tests
python tests/test_engine.py   # 10 end-to-end tests
python bench/benchmark.py     # complexity + memory + accuracy proof
```

Interactive API docs are generated automatically at `http://127.0.0.1:8000/docs`.

---

## The problem

A card-payment network must decide **allow / review / block** on every
transaction in single-digit milliseconds, while the stream never ends. That rules
out anything that rescans history: no sorting the stream, no re-running BFS over
the account graph, no keeping every event in memory. Each decision must come from
state that was maintained *incrementally* as events arrived.

That constraint is the whole design. Every structure below exists because a naive
approach to one specific question was too slow or too large.

---

## Architecture

```
                    ┌──────────────────────── FraudEngine.ingest(txn) ───────────────────────┐
                    │                                                                        │
  transaction ─────▶│  1. LRUCache          fetch this card's rolling profile        O(1)    │
                    │  2. BloomFilter       is the device on the abuse list?          O(k)   │
                    │  3. UnionFind         link card↔device↔ip↔email, read ring size O(α(n))│
                    │  4. CountMinSketch    how rare is this merchant globally?       O(d)   │
                    │  5. features.extract  read MonotonicWindow / VelocityCounter    O(1)   │
                    │         │                                                              │
                    │         ├──▶ rules.evaluate_all      10 explainable predicates  O(1)   │
                    │         └──▶ IsolationForest.score   avg path over 100 trees    O(t·logψ)
                    │                      │                                                 │
                    │  risk = 100 · (0.6 · rules + 0.4 · calibrated_anomaly)                 │
                    │  6. TopKHeap          keep the 25 riskiest alerts               O(log K)│
                    │  7. profile.observe   fold txn into the baseline — LAST         O(1)   │
                    └────────────────────────────────────────────────────────────────────────┘
                                                    │
                                       Decision(risk, verdict, reasons)
```

**Step 7 happens last on purpose.** Updating the profile before scoring would let
the transaction contaminate the baseline it is being compared against — a
textbook data-leakage bug that silently destroys a model's accuracy.

---

## The data structures

| Structure | The question it answers | Naive cost | Actual cost | File |
|---|---|---|---|---|
| **Monotonic deque** | Largest amount on this card in the last 5 min? | O(w) rescan | **O(1)** amortised | `ds/monotonic_deque.py` |
| **Union-Find** | Which cards share devices, IPs, emails? | O(V+E) BFS per query | **O(α(n)) ≈ O(1)** | `ds/union_find.py` |
| **Counting Bloom filter** | Is this device on the abuse list? | O(1) but 23 MB | **O(k)** in 0.9 MB | `ds/bloom_filter.py` |
| **LRU cache** | Which profiles stay in memory? | unbounded growth | **O(1)** get/put/evict | `ds/lru_cache.py` |
| **Bounded min-heap** | The 25 riskiest transactions so far? | O(n log n) sort | **O(log K)**, O(K) space | `ds/topk_heap.py` |
| **Sliding-window counters** | Payments / distinct merchants in 60 s? | O(w) rescan | **O(1)** amortised | `ds/sliding_window.py` |
| **Count-Min sketch** | How common is this merchant network-wide? | O(distinct) memory | **O(d)**, fixed memory | `ds/count_min_sketch.py` |

### Measured, not claimed

`bench/benchmark.py` runs each structure at n = 10 K, 100 K and 500 K and prints
the cost **per operation**. A constant-time structure stays flat across a 50×
increase in input:

```
structure                         n=10,000       n=100,000       n=500,000
MonotonicWindow.push              0.306 µs        0.334 µs        0.270 µs
LRUCache.put                      0.358 µs        0.447 µs        0.465 µs
TopKHeap.push (K=25)              0.154 µs        0.139 µs        0.135 µs
CountMinSketch.add                2.040 µs        1.666 µs        1.980 µs
BloomFilter.add                   2.954 µs        2.932 µs        3.385 µs
UnionFind.union                   0.954 µs        1.709 µs        3.120 µs
```

`UnionFind.union` is the one row that visibly grows, and the reason is worth
knowing: the algorithm is still O(α(n)), but at 500 K entries the Python `dict`
holding the parent pointers no longer fits in cache, so every lookup becomes a
memory stall. That is a *hardware* effect, not an algorithmic one — the average
`find` path length stays at 0.48 hops throughout, which the benchmark also
prints. Path compression is doing its job; the CPU's cache is not.

Memory, measured on 200,000 device fingerprints:

```
Python set            :  23.26 MB
counting Bloom filter :   0.91 MB     (25x smaller)
measured FP rate      :  0.0094       (predicted 0.0100)
```

---

## The model — Isolation Forest, written by hand

`sentinel/engine/model.py`, no library.

Most anomaly detectors model what normal looks like and measure distance from it.
Isolation Forest inverts the problem: it tries to **isolate** each point by
random splitting, and observes that anomalies are easy to isolate. A point in a
dense cluster survives many random cuts; a point far from everything is cut off
after two or three.

```
E[h(x)] = mean path length across 100 random trees
c(n)    = 2·H(n−1) − 2(n−1)/n            # normalising constant
s(x)    = 2 ^ ( −E[h(x)] / c(n) )        # 1 = anomaly, 0.5 = no structure
```

Two things make it the right choice here:

1. **It needs no fraud labels.** Real fraud labels arrive weeks late, via
   chargebacks. This trains on ordinary traffic alone.
2. **It catches what no rule encodes.** Rules only find the fraud someone already
   thought of.

**Calibration.** Raw isolation-forest scores cluster near 0.5 for ordinary
points, so feeding the raw score into the blend would add ~20 risk points to
every transaction. Instead the engine learns a floor from clean warm-up traffic —
the 92nd percentile of its scores — and only the excess above that floor counts.
This single change moved the false-positive rate from 9.2% to 0.2%.

---

## Risk scoring

```python
risk = 100 * (0.6 * rule_component + 0.4 * model_component)

ALLOW   risk < 40
REVIEW  40 ≤ risk < 70
BLOCK   risk ≥ 70
```

Rules carry more weight than the model on purpose. A bank cannot tell a customer
"our model said 0.83" — a declined payment needs a named, auditable reason. The
model's job is to catch the residue the rules miss, and every alert it raises
alone is labelled `MODEL_ANOMALY` so an analyst knows no rule fired.

The rule component is normalised against a **confidence ceiling of 60 points**,
not against the sum of all rule weights. Normalising against the sum (221) would
require ten simultaneous rules to reach a full score, so a single decisive signal
— a blacklisted device — would have scored near zero. Wrong shape for fraud.

**The ten rules:** blacklisted device (40), impossible travel (35), card testing
(30), fraud ring (28), amount anomaly (25), velocity spike (18), device hopping
(15), high-risk merchant category (12), country change (10), rare merchant (8).

---

## Results

20,000 transactions, 1,000 cards, ~24% planted fraud:

| Pattern | Recall | Count |
|---|---|---|
| Card testing | 100.00% | 2,064 |
| Impossible travel | 100.00% | 107 |
| Fraud ring | 99.92% | 2,474 |
| Amount spike | 80.80% | 125 |
| **Legitimate (false-positive rate)** | **0.20%** | 15,230 |

Overall **precision 0.9937, recall 0.9945, F1 0.9941**.

Amount spike is the weakest pattern, and honestly so: a single payment 15× a
card's average, with no velocity, geography or graph signal alongside it, is
genuinely ambiguous. Some customers really do buy a laptop. Catching the
remaining 19% would mean accepting a materially worse false-positive rate, which
for a payment processor is the more expensive error.

---

## Testing

30 tests, all passing. The valuable ones are the **cross-checks against
brute force** — each clever structure is verified against a slow, obviously
correct implementation on thousands of random inputs:

- `test_monotonic_matches_bruteforce` — 2,000 random events vs `max()` over the window
- `test_union_find_matches_bruteforce` — 600 unions vs naive label propagation
- `test_lru_matches_bruteforce` — 3,000 operations vs a Python list as recency order
- `test_topk_matches_sorted` — heap output vs `sorted(...)[:k]`
- `test_distinct_window_matches_bruteforce` — vs rebuilding the set every step
- `test_count_min_never_underestimates` — the one-sided error guarantee, on 20,000 events
- `test_bloom_no_false_negatives` — the guarantee that makes it safe for a blacklist

Plus `test_no_data_leakage_into_baseline`, which pins the ordering bug described
above so it cannot regress.

---

## Project layout

```
sentinelstream/                                                    lines
├── run.py                        launcher                             8
├── requirements.txt              fastapi + uvicorn, nothing else
├── sentinel/
│   ├── ds/                       the seven structures — zero project imports
│   │   ├── monotonic_deque.py    sliding-window max/min               50
│   │   ├── count_min_sketch.py   approximate frequency                53
│   │   ├── union_find.py         incremental components               78
│   │   ├── sliding_window.py     velocity + distinct counters         84
│   │   ├── topk_heap.py          streaming top-K                      85
│   │   ├── bloom_filter.py       probabilistic membership             86
│   │   └── lru_cache.py          bounded recency map                 120
│   ├── engine/
│   │   ├── geo.py                haversine + impossible travel        29
│   │   ├── features.py           14-dim feature vector, all O(1)      75
│   │   ├── profile.py            per-card state, Welford variance     85
│   │   ├── rules.py              10 explainable rules                 87
│   │   ├── model.py              isolation forest, from scratch      164
│   │   └── stream.py             the orchestrator                    181
│   ├── data/
│   │   ├── schema.py             Transaction / Decision               50
│   │   └── generator.py          labelled synthetic stream           185
│   └── api/main.py               FastAPI: REST + WebSocket           171
├── static/
│   ├── index.html                markup only                          68
│   ├── style.css                 dark theme                           79
│   └── app.js                    vanilla JS, no framework            149
├── tests/                        30 tests                            310
└── bench/benchmark.py            complexity + memory + accuracy      163
```

`sentinel/ds/` imports nothing from the rest of the project. Every structure can
be lifted out and reused, and every one is tested in isolation.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | dashboard |
| `POST` | `/score` | score one transaction, full explanation returned |
| `POST` | `/simulate` | run N labelled transactions, return precision/recall |
| `GET` | `/stats` | engine + structure telemetry |
| `GET` | `/alerts` | current top-K riskiest |
| `GET` | `/rings` | Union-Find clusters |
| `GET` | `/introspect` | live internals of every structure |
| `POST` | `/tick` | polling fallback for the live feed |
| `WS` | `/ws/stream` | live decision feed |

The dashboard prefers the WebSocket and falls back to polling `/tick` if the
socket never opens — some free hosting tiers do not proxy WebSocket traffic.

```bash
curl -X POST localhost:8000/score -H 'Content-Type: application/json' -d '{
  "card_id":"card_00042","device_id":"dev_bad_007","merchant":"CoinSwap",
  "category":"crypto","amount":94000,"lat":19.07,"lon":72.87,"country":"IN"}'
```

---

## Honest limitations

- **Single process, in-memory state.** Horizontal scaling would need the card
  profiles partitioned by `card_id` (consistent hashing) and the Union-Find graph
  moved to a shared store, since components can span partitions.
- **Union-Find never forgets.** Real deployments need time-decay or periodic
  rebuilds, or one shared public-wifi IP eventually merges half the network into
  a single component.
- **The data is synthetic.** The patterns are modelled on documented fraud
  typologies, but reported accuracy is against planted ground truth, not
  production chargebacks.
- **Bloom filter false positives are permanent** for a given key until it is
  removed. Acceptable here because a false positive only sends a transaction to
  review, never to an automatic block on its own.
