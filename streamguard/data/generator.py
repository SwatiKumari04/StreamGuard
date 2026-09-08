"""Labelled synthetic payment stream with four planted fraud patterns.
"""

import random
import time
from typing import Iterator, List, Optional

from .schema import Transaction

CITIES = [  # (name, lat, lon, country) - first 8 are home cities
    ("Mumbai", 19.0760, 72.8777, "IN"), ("Delhi", 28.6139, 77.2090, "IN"),
    ("Bengaluru", 12.9716, 77.5946, "IN"), ("Kolkata", 22.5726, 88.3639, "IN"),
    ("Chennai", 13.0827, 80.2707, "IN"), ("Hyderabad", 17.3850, 78.4867, "IN"),
    ("Pune", 18.5204, 73.8567, "IN"), ("Jamshedpur", 22.8046, 86.2029, "IN"),
    ("Singapore", 1.3521, 103.8198, "SG"), ("Dubai", 25.2048, 55.2708, "AE"),
    ("London", 51.5074, -0.1278, "GB"), ("New York", 40.7128, -74.0060, "US"),
    ("Lagos", 6.5244, 3.3792, "NG"), ("Kyiv", 50.4501, 30.5234, "UA"),
]

MERCHANTS = {
    "grocery": ["BigBasket", "DMart", "Reliance Fresh", "Blinkit", "Zepto"],
    "food": ["Swiggy", "Zomato", "Dominos", "Cafe Coffee Day", "Haldiram"],
    "transport": ["Uber", "Ola", "IRCTC", "IndiGo", "Rapido"],
    "retail": ["Amazon", "Flipkart", "Myntra", "Croma", "Decathlon"],
    "utility": ["Airtel", "Jio Recharge", "Tata Power", "BSES", "MahaNagar Gas"],
    "entertainment": ["BookMyShow", "Netflix", "Spotify", "PVR", "Hotstar"],
    # categories fraudsters prefer: resellable or irreversible
    "crypto": ["CoinSwap", "BitVault", "ChainPay", "TokenBridge"],
    "gift_card": ["GiftHub", "PrepaidPlus", "VoucherKart", "InstaCard"],
    "gambling": ["BetStar", "LuckyReels", "AceOdds"],
}
HIGH_RISK = ["crypto", "gift_card", "gambling"]
ALL_CATEGORIES = list(MERCHANTS)
NORMAL_CATEGORIES = [c for c in ALL_CATEGORIES if c not in HIGH_RISK]
CATEGORY_OF = {m: c for c, names in MERCHANTS.items() for m in names}


def _jitter(lat, lon, rng, km=12.0):
    """Move a point by up to ~km kilometres (1 deg latitude ~ 111 km)."""
    d = km / 111.0
    return lat + rng.uniform(-d, d), lon + rng.uniform(-d, d)


class Cardholder:
    __slots__ = ("card_id", "device_id", "ip", "email", "home", "avg_amount",
                 "favourites", "last_ts", "last_lat", "last_lon")

    def __init__(self, idx: int, rng: random.Random):
        self.card_id = f"card_{idx:05d}"
        self.device_id = f"dev_{idx:05d}"
        self.ip = f"49.{rng.randint(1,254)}.{rng.randint(1,254)}.{rng.randint(1,254)}"
        self.email = f"user{idx:05d}@mail.com"
        self.home = rng.choice(CITIES[:8])
        self.avg_amount = rng.choice([250, 500, 900, 1500, 3000, 6000])
        self.favourites = [rng.choice(MERCHANTS[rng.choice(NORMAL_CATEGORIES)])
                           for _ in range(rng.randint(3, 6))]
        self.last_ts, self.last_lat, self.last_lon = 0.0, self.home[1], self.home[2]


class StreamGenerator:
    def __init__(self, n_cards: int = 400, seed: int = 42):
        self.rng = random.Random(seed)
        self.cards = [Cardholder(i, self.rng) for i in range(n_cards)]
        split = int(n_cards * 0.85)
        self.clean_cards = self.cards[:split]
        self.victim_cards = self.cards[split:]
        self._counter = 0
        self.t = time.time()
        self.known_bad_devices = [f"dev_bad_{i:03d}" for i in range(60)]

    def _next_id(self) -> str:
        self._counter += 1
        return f"txn_{self._counter:08d}"

    def _advance(self, seconds: float) -> float:
        self.t += seconds
        return self.t

    def _txn(self, c, ts, merchant, amount, lat, lon, label, *,
             device=None, ip=None, email=None, country=None) -> Transaction:
        return Transaction(
            txn_id=self._next_id(), ts=ts, card_id=c.card_id,
            device_id=device or c.device_id, ip=ip or c.ip, email=email or c.email,
            merchant=merchant, category=CATEGORY_OF.get(merchant, "retail"),
            amount=round(amount, 2), lat=lat, lon=lon,
            country=country or c.home[3], label=label)

    def _bad_ip(self, prefix: str) -> str:
        return f"{prefix}.{self.rng.randint(1,254)}.{self.rng.randint(1,254)}"

    # normal event
    def normal(self, pool: Optional[List[Cardholder]] = None) -> Transaction:
        c = self.rng.choice(pool if pool is not None else self.clean_cards)
        merchant = (self.rng.choice(c.favourites) if self.rng.random() < 0.7
                    else self.rng.choice(MERCHANTS[self.rng.choice(NORMAL_CATEGORIES)]))
        amount = max(20.0, self.rng.lognormvariate(0, 0.55) * c.avg_amount)
        ts = self._advance(self.rng.expovariate(1 / 2.5))

        # bound the hop by elapsed time -- a person tops out around 60 km/h
        max_km = min(15.0, 60.0 * max(0.0, ts - c.last_ts) / 3600.0)
        lat, lon = _jitter(c.last_lat, c.last_lon, self.rng, km=max(0.05, max_km))
        c.last_ts, c.last_lat, c.last_lon = ts, lat, lon
        return self._txn(c, ts, merchant, amount, lat, lon, "legit")

    # fraud events
    def card_testing(self) -> List[Transaction]:
        c = self.rng.choice(self.victim_cards)
        device = self.rng.choice(self.known_bad_devices)
        out = []
        for _ in range(self.rng.randint(8, 25)):
            merchant = self.rng.choice(MERCHANTS[self.rng.choice(ALL_CATEGORIES)])
            lat, lon = _jitter(c.home[1], c.home[2], self.rng, km=3)
            out.append(self._txn(c, self._advance(self.rng.uniform(0.4, 2.2)), merchant,
                                 self.rng.uniform(1.0, 45.0), lat, lon, "card_testing",
                                 device=device, ip=self._bad_ip("185.220")))
        return out

    def impossible_travel(self) -> List[Transaction]:
        c = self.rng.choice(self.victim_cards)
        far = self.rng.choice([x for x in CITIES if x[3] != c.home[3]])
        lat1, lon1 = _jitter(c.home[1], c.home[2], self.rng)
        lat2, lon2 = _jitter(far[1], far[2], self.rng)
        first = self._txn(c, self._advance(1.0), self.rng.choice(c.favourites),
                          c.avg_amount * self.rng.uniform(0.5, 1.5), lat1, lon1, "legit")
        second = self._txn(c, self._advance(self.rng.uniform(120, 600)),
                           self.rng.choice(MERCHANTS["gift_card"]),
                           c.avg_amount * self.rng.uniform(3, 9), lat2, lon2,
                           "impossible_travel", device=f"dev_x_{self.rng.randint(1,999)}",
                           ip=self._bad_ip("91.108"), country=far[3])
        return [first, second]

    def fraud_ring(self, size: int = 0) -> List[Transaction]:
        size = min(size or self.rng.randint(4, 9), len(self.victim_cards))
        members = self.rng.sample(self.victim_cards, size)
        devices = [f"dev_ring_{self.rng.randint(1, 40):03d}" for _ in range(2)]
        ips = [self._bad_ip("45.83") for _ in range(2)]
        out = []
        for c in members:
            for _ in range(self.rng.randint(2, 4)):
                merchant = self.rng.choice(MERCHANTS[self.rng.choice(HIGH_RISK)])
                lat, lon = _jitter(c.home[1], c.home[2], self.rng, km=40)
                out.append(self._txn(c, self._advance(self.rng.uniform(1.0, 8.0)), merchant,
                                     c.avg_amount * self.rng.uniform(4, 14), lat, lon,
                                     "fraud_ring", device=self.rng.choice(devices),
                                     ip=self.rng.choice(ips),
                                     email=f"drop{self.rng.randint(1,20)}@tempmail.io"))
        return out

    def amount_spike(self) -> List[Transaction]:
        c = self.rng.choice(self.victim_cards)
        merchant = self.rng.choice(MERCHANTS[self.rng.choice(HIGH_RISK)])
        lat, lon = _jitter(c.home[1], c.home[2], self.rng)
        return [self._txn(c, self._advance(self.rng.uniform(1, 4)), merchant,
                          c.avg_amount * self.rng.uniform(15, 40), lat, lon, "amount_spike")]

    #  the stream
    def stream(self, n: int, fraud_rate: float = 0.03) -> Iterator[Transaction]:
        emitted, pending = 0, []
        episodes = [self.card_testing, self.impossible_travel,
                    self.fraud_ring, self.amount_spike]
        while emitted < n:
            if pending:
                yield pending.pop(0)
                emitted += 1
            elif self.rng.random() < fraud_rate:
                pending = self.rng.choice(episodes)()
            else:
                yield self.normal()
                emitted += 1

    def warmup(self, n: int = 3000) -> List[Transaction]:
        """Clean traffic across ALL cards, so victims also have a baseline."""
        return [self.normal(pool=self.cards) for _ in range(n)]
