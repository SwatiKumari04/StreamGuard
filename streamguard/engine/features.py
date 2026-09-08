"""Feature extraction — (transaction + rolling state) -> 14 numbers.
"""

import math
from typing import List

from ..data.schema import Transaction
from . import geo
from .profile import CardProfile

FEATURE_NAMES: List[str] = [
    "log_amount",              # 0  scale-free amount
    "amount_over_mean",        # 1  amount / this card's average ticket
    "amount_zscore",           # 2  std deviations from this card's normal
    "amount_over_window_max",  # 3  amount / max in the last 5 min
    "velocity_60s",            # 4  payments in the last minute
    "distinct_merchants_60s",  # 5  distinct merchants in the last minute
    "distinct_devices_1h",     # 6  distinct devices in the last hour
    "secs_since_last",         # 7  gap since previous payment (log, capped)
    "travel_speed_kmh",        # 8  implied speed since previous payment
    "country_changed",         # 9  1 if country differs from previous
    "high_risk_category",      # 10 crypto / gift card / gambling
    "merchant_rarity",         # 11 1 - global popularity of this merchant
    "device_blacklisted",      # 12 Bloom filter hit
    "ring_size",               # 13 size of this card's entity cluster
]
N_FEATURES = len(FEATURE_NAMES)
HIGH_RISK_CATEGORIES = {"crypto", "gift_card", "gambling"}


def extract(txn: Transaction, p: CardProfile, *, merchant_rarity: float,
            device_blacklisted: bool, ring_size: int) -> List[float]:
    amount = max(txn.amount, 0.01)

    over_mean = amount / p.mean if p.n >= 3 and p.mean > 1 else 1.0
    wmax = p.amount_window.value(txn.ts)
    over_wmax = amount / wmax if wmax and wmax > 1 else 1.0

    gap = p.seconds_since_last(txn.ts)
    gap = 86400.0 if gap == float("inf") else min(gap, 86400.0)

    last = p.last_location()
    if last is None:
        speed = 0.0
    else:
        lat0, lon0, t0 = last
        speed = geo.implied_speed_kmh(lat0, lon0, t0, txn.lat, txn.lon, txn.ts)
        speed = 99_999.0 if math.isinf(speed) else min(speed, 99_999.0)

    return [
        math.log1p(amount),
        min(over_mean, 100.0),
        max(-10.0, min(p.zscore(amount), 20.0)),
        min(over_wmax, 100.0),
        float(p.velocity.count(txn.ts)),
        float(p.merchants.count(txn.ts)),
        float(p.devices.count(txn.ts)),
        math.log1p(gap),
        speed,
        1.0 if (p.last_country and p.last_country != txn.country) else 0.0,
        1.0 if txn.category in HIGH_RISK_CATEGORIES else 0.0,
        float(merchant_rarity),
        1.0 if device_blacklisted else 0.0,
        float(ring_size),
    ]


def to_named(vector: List[float]) -> dict:
    return {n: round(v, 4) for n, v in zip(FEATURE_NAMES, vector)}
