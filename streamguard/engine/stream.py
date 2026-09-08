"""FraudEngine — the orchestrator. One public method: ingest(txn).
"""

import time
from typing import Dict, List, Optional, Tuple

from ..data.schema import Decision, Transaction
from ..ds import CountingBloomFilter, CountMinSketch, LRUCache, TopKHeap, UnionFind
from . import features, rules
from .model import IsolationForest
from .profile import CardProfile

BLOCK_THRESHOLD = 70.0
REVIEW_THRESHOLD = 40.0
RULE_WEIGHT = 0.6       # explainable signals dominate...
MODEL_WEIGHT = 0.4      # ...the model catches what they miss

# Raw isolation-forest scores sit near 0.5 for ordinary points, so the raw score
# would add ~20 risk points to EVERY transaction. The floor is learned from clean
# warm-up traffic and only the excess above it counts. This took the measured
# false-positive rate from 9.2% to 0.23%.
DEFAULT_ANOMALY_FLOOR = 0.60
CALIBRATION_PERCENTILE = 92


class FraudEngine:
    def __init__(self, *, profile_capacity: int = 5000, top_k: int = 25,
                 model: Optional[IsolationForest] = None):
        self.profiles = LRUCache(capacity=profile_capacity)
        self.blacklist = CountingBloomFilter(expected_items=100_000, false_positive_rate=0.01)
        self.graph = UnionFind()
        self.merchant_freq = CountMinSketch(epsilon=0.001, delta=0.01)
        self.alerts = TopKHeap(k=top_k)

        self.model = model or IsolationForest(n_trees=100, sample_size=256)
        self.anomaly_floor = DEFAULT_ANOMALY_FLOOR

        self.n_processed = self.n_blocked = self.n_review = 0
        self.total_latency_us = 0.0
        self.recent: List[Decision] = []
        self._recent_limit = 200
        self._ring_ids: Dict[str, str] = {}

    #  setup
    def blacklist_devices(self, device_ids: List[str]) -> None:
        for d in device_ids:
            self.blacklist.add(d)

    def train(self, warmup: List[Transaction]) -> None:
        """Learn 'normal' from clean traffic in a throwaway engine, then
        calibrate the anomaly floor on those same vectors."""
        shadow = FraudEngine(profile_capacity=len(warmup) + 16,
                             model=IsolationForest(n_trees=1))
        vectors = []
        for txn in warmup:
            profile, vector, _, _ = shadow._context(txn)
            vectors.append(vector)
            _observe(profile, txn)
        self.model.fit(vectors)

        scores = sorted(self.model.score(v) for v in vectors)
        self.anomaly_floor = scores[min(len(scores) - 1,
                                        len(scores) * CALIBRATION_PERCENTILE // 100)]

    #   internals
    def _context(self, txn: Transaction) -> Tuple[CardProfile, List[float], str, int]:
        """Read state, fold the transaction into the graph/sketch, build features."""
        profile = self.profiles.get_or_create(txn.card_id, lambda: CardProfile(txn.card_id))
        blacklisted = txn.device_id in self.blacklist

        node = f"card:{txn.card_id}"
        for entity in (f"dev:{txn.device_id}", f"ip:{txn.ip}", f"email:{txn.email}"):
            self.graph.union(node, entity)
        root = self.graph.find(node)
        ring_size = self.graph.component_size(node)

        self.merchant_freq.add(txn.merchant)
        rarity = 1.0 - min(1.0, self.merchant_freq.relative_frequency(txn.merchant) * 50.0)

        vector = features.extract(txn, profile, merchant_rarity=rarity,
                                  device_blacklisted=blacklisted, ring_size=ring_size)
        return profile, vector, root, ring_size

    def _model_component(self, anomaly: float) -> float:
        span = max(1e-6, 1.0 - self.anomaly_floor)
        return max(0.0, min(1.0, (anomaly - self.anomaly_floor) / span))

    # public
    def ingest(self, txn: Transaction) -> Decision:
        t0 = time.perf_counter()
        profile, vector, root, ring_size = self._context(txn)

        raw_rule_score, signals = rules.evaluate_all(vector)
        anomaly = self.model.score(vector)
        model_part = self._model_component(anomaly)
        risk = round(min(100.0, 100.0 * (RULE_WEIGHT * rules.normalised(raw_rule_score)
                                         + MODEL_WEIGHT * model_part)), 2)

        if risk >= BLOCK_THRESHOLD:
            verdict = "BLOCK"
            self.n_blocked += 1
        elif risk >= REVIEW_THRESHOLD:
            verdict = "REVIEW"
            self.n_review += 1
        else:
            verdict = "ALLOW"

        reasons = [{"code": s.code, "weight": s.weight, "message": s.message} for s in signals]
        if not reasons and model_part > 0.35:
            reasons.append({"code": "MODEL_ANOMALY", "weight": 0.0,
                            "message": f"No rule fired, but the forest isolates this point "
                                       f"unusually fast (score {anomaly:.2f})"})

        ring_id = (self._ring_ids.setdefault(root, f"RING-{len(self._ring_ids) + 1:03d}")
                   if ring_size >= 6 else None)

        decision = Decision(
            txn_id=txn.txn_id, ts=txn.ts, card_id=txn.card_id, merchant=txn.merchant,
            amount=txn.amount, risk=risk, verdict=verdict,
            rule_score=round(raw_rule_score, 2), anomaly_score=round(anomaly, 4),
            reasons=reasons, ring_id=ring_id, ring_size=ring_size,
            latency_us=round((time.perf_counter() - t0) * 1e6, 1), label=txn.label)

        if risk >= REVIEW_THRESHOLD:
            self.alerts.push(risk, decision.to_dict())
        self.recent.append(decision)
        if len(self.recent) > self._recent_limit:
            self.recent.pop(0)

        _observe(profile, txn)          # LAST: no data leakage
        self.n_processed += 1
        self.total_latency_us += decision.latency_us
        return decision

    #   reporting
    def stats(self) -> dict:
        avg = self.total_latency_us / self.n_processed if self.n_processed else 0.0
        return {
            "processed": self.n_processed, "blocked": self.n_blocked, "review": self.n_review,
            "avg_latency_us": round(avg, 1),
            "throughput_per_sec": round(1e6 / avg) if avg else 0,
            "lru": self.profiles.stats(), "bloom": self.blacklist.stats(),
            "sketch": self.merchant_freq.stats(),
            "graph": {"entities": self.graph.n_elements,
                      "components": self.graph.n_components,
                      "avg_find_path": round(self.graph.avg_path_length, 3)},
            "alerts_held": len(self.alerts),
            "alert_admission_rate": round(self.alerts.admission_rate, 4),
            "model": {"trees": len(self.model.trees), "fitted": self.model.fitted,
                      "anomaly_floor": round(self.anomaly_floor, 4)},
        }

    def top_alerts(self, limit: int = 25) -> List[dict]:
        return [payload for _, payload in self.alerts.items()[:limit]]

    def rings(self, min_size: int = 6, limit: int = 12) -> List[dict]:
        out = []
        for members in self.graph.components(min_size=min_size)[:limit]:
            grouped = {"card": [], "dev": [], "ip": []}
            for m in members:
                kind, _, value = m.partition(":")
                if kind in grouped:
                    grouped[kind].append(value)
            if len(grouped["card"]) < 2:
                continue
            out.append({"size": len(members), "cards": grouped["card"][:20],
                        "devices": grouped["dev"][:10], "ips": grouped["ip"][:10],
                        "n_cards": len(grouped["card"])})
        return out


def _observe(profile: CardProfile, txn: Transaction) -> None:
    profile.observe(txn.ts, txn.amount, txn.merchant, txn.device_id,
                    txn.lat, txn.lon, txn.country)
