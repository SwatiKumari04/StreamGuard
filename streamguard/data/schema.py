"""The two record types that flow through the system.
"""

from dataclasses import asdict, dataclass, field
from typing import List, Optional


@dataclass(slots=True)
class Transaction:
    txn_id: str
    ts: float                       # unix epoch seconds
    card_id: str
    device_id: str
    ip: str
    email: str
    merchant: str
    category: str
    amount: float
    lat: float
    lon: float
    country: str
    label: Optional[str] = None     # ground truth; never read by the engine

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class Decision:
    txn_id: str
    ts: float
    card_id: str
    merchant: str
    amount: float
    risk: float                     # 0..100
    verdict: str                    # ALLOW | REVIEW | BLOCK
    rule_score: float
    anomaly_score: float
    reasons: List[dict] = field(default_factory=list)
    ring_id: Optional[str] = None
    ring_size: int = 1
    latency_us: float = 0.0
    label: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)
