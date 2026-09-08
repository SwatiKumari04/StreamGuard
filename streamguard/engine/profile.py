"""Per-card rolling state — one object per active card, held in the LRU.
"""

import math
from typing import Optional, Tuple

from ..ds import DistinctWindow, MonotonicWindow, VelocityCounter

AMOUNT_WINDOW_S = 300.0     # 5 min
VELOCITY_WINDOW_S = 60.0
MERCHANT_WINDOW_S = 60.0
DEVICE_WINDOW_S = 3600.0    # 1 hour


class CardProfile:
    __slots__ = ("card_id", "amount_window", "velocity", "merchants", "devices",
                 "n", "mean", "_m2", "last_ts", "last_lat", "last_lon",
                 "last_country", "first_seen")

    def __init__(self, card_id: str):
        self.card_id = card_id
        self.amount_window = MonotonicWindow(AMOUNT_WINDOW_S, "max")
        self.velocity = VelocityCounter(VELOCITY_WINDOW_S)
        self.merchants = DistinctWindow(MERCHANT_WINDOW_S)
        self.devices = DistinctWindow(DEVICE_WINDOW_S)
        self.n, self.mean, self._m2 = 0, 0.0, 0.0       # Welford accumulators
        self.last_ts = self.last_lat = self.last_lon = None
        self.last_country = self.first_seen = None

    @property
    def variance(self) -> float:
        return self._m2 / (self.n - 1) if self.n > 1 else 0.0

    @property
    def stddev(self) -> float:
        return math.sqrt(self.variance)

    def zscore(self, amount: float) -> float:
        if self.n < 3:
            return 0.0
        sd = self.stddev
        if sd < 1e-6:
            return 0.0 if abs(amount - self.mean) < 1e-6 else 6.0
        return (amount - self.mean) / sd

    def observe(self, ts, amount, merchant, device, lat, lon, country) -> None:
        """Fold a transaction into the baseline. Call AFTER scoring it."""
        self.amount_window.push(ts, amount)
        self.velocity.add(ts)
        self.merchants.add(ts, merchant)
        self.devices.add(ts, device)

        self.n += 1                                  # Welford
        delta = amount - self.mean
        self.mean += delta / self.n
        self._m2 += delta * (amount - self.mean)

        self.last_ts, self.last_lat, self.last_lon = ts, lat, lon
        self.last_country = country
        if self.first_seen is None:
            self.first_seen = ts

    def seconds_since_last(self, now: float) -> float:
        return float("inf") if self.last_ts is None else max(0.0, now - self.last_ts)

    def last_location(self) -> Optional[Tuple[float, float, float]]:
        if self.last_ts is None:
            return None
        return self.last_lat, self.last_lon, self.last_ts

    def snapshot(self) -> dict:
        return {"card_id": self.card_id, "txn_count": self.n,
                "mean_amount": round(self.mean, 2), "stddev_amount": round(self.stddev, 2),
                "window_max": self.amount_window.value(),
                "velocity_60s": len(self.velocity),
                "distinct_merchants_60s": len(self.merchants),
                "distinct_devices_1h": len(self.devices)}
