"""Ten explainable rules — the auditable half of the risk score.
"""

from dataclasses import dataclass
from typing import Callable, List, Tuple

from .features import FEATURE_NAMES

F = {name: i for i, name in enumerate(FEATURE_NAMES)}   # read by name, not index


@dataclass(frozen=True, slots=True)
class Signal:
    code: str
    weight: float
    message: str


@dataclass(frozen=True, slots=True)
class Rule:
    code: str
    weight: float
    describe: Callable[[List[float]], str]
    predicate: Callable[[List[float]], bool]

    def evaluate(self, v):
        return Signal(self.code, self.weight, self.describe(v)) if self.predicate(v) else None


RULES: List[Rule] = [
    Rule("BLACKLISTED_DEVICE", 40.0,
         lambda v: "Device is on the confirmed-abuse list (Bloom filter hit)",
         lambda v: v[F["device_blacklisted"]] > 0.5),
    Rule("IMPOSSIBLE_TRAVEL", 35.0,
         lambda v: f"Implied speed {v[F['travel_speed_kmh']]:,.0f} km/h exceeds any aircraft",
         lambda v: v[F["travel_speed_kmh"]] > 900.0),
    Rule("CARD_TESTING", 30.0,
         lambda v: f"{int(v[F['velocity_60s']])} payments across "
                   f"{int(v[F['distinct_merchants_60s']])} merchants in 60s",
         lambda v: v[F["velocity_60s"]] >= 6 and v[F["distinct_merchants_60s"]] >= 4),
    Rule("FRAUD_RING", 28.0,
         lambda v: f"Card sits in a linked-entity cluster of {int(v[F['ring_size']])} nodes",
         lambda v: v[F["ring_size"]] >= 6),
    Rule("AMOUNT_ANOMALY", 25.0,
         lambda v: f"Amount is {v[F['amount_over_mean']]:.1f}x this card's average "
                   f"(z = {v[F['amount_zscore']]:.1f})",
         lambda v: v[F["amount_zscore"]] >= 4.0 or v[F["amount_over_mean"]] >= 9.0),
    Rule("VELOCITY_SPIKE", 18.0,
         lambda v: f"{int(v[F['velocity_60s']])} payments in the last 60 seconds",
         lambda v: v[F["velocity_60s"]] >= 10),
    Rule("DEVICE_HOPPING", 15.0,
         lambda v: f"{int(v[F['distinct_devices_1h']])} distinct devices in the last hour",
         lambda v: v[F["distinct_devices_1h"]] >= 3),
    Rule("HIGH_RISK_MERCHANT", 12.0,
         lambda v: "Merchant category is crypto / gift card / gambling",
         lambda v: v[F["high_risk_category"]] > 0.5),
    Rule("COUNTRY_CHANGE", 10.0,
         lambda v: "Country changed since the previous payment on this card",
         lambda v: v[F["country_changed"]] > 0.5),
    Rule("RARE_MERCHANT", 8.0,
         lambda v: "Merchant is almost never seen in network traffic",
         lambda v: v[F["merchant_rarity"]] > 0.97),
]

MAX_RULE_SCORE = sum(r.weight for r in RULES)   # 221

# We normalise against a confidence ceiling, NOT against MAX_RULE_SCORE.
# Dividing by 221 would need ten simultaneous rules to reach 1.0, so a single
# decisive signal (a blacklisted device) would score near zero — wrong shape for
# fraud. At 60: one critical rule ~= 0.6, two corroborating rules ~= 1.0.
RULE_SCORE_CEILING = 60.0


def evaluate_all(vector: List[float]) -> Tuple[float, List[Signal]]:
    signals = [s for s in (r.evaluate(vector) for r in RULES) if s]
    signals.sort(key=lambda s: s.weight, reverse=True)
    return sum(s.weight for s in signals), signals


def normalised(raw_score: float) -> float:
    return min(1.0, raw_score / RULE_SCORE_CEILING)
