"""FastAPI app — REST + WebSocket around the FraudEngine.
"""

import asyncio
import json
import os
import time
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..data.generator import StreamGenerator
from ..data.schema import Transaction
from ..engine import FraudEngine

STATIC_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "static"))

app = FastAPI(title="StreamGuard", version="1.0.0",
              description="Real-time fraud detection over hand-written data structures.")

generator = StreamGenerator(n_cards=400, seed=42)
engine = FraudEngine(profile_capacity=5000, top_k=25)


@app.on_event("startup")
def _startup() -> None:
    engine.blacklist_devices(generator.known_bad_devices)
    t0 = time.perf_counter()
    engine.train(generator.warmup(2500))
    app.state.train_seconds = round(time.perf_counter() - t0, 2)


class TransactionIn(BaseModel):
    txn_id: Optional[str] = None
    ts: Optional[float] = None
    card_id: str
    device_id: str
    ip: str = "0.0.0.0"
    email: str = "unknown@example.com"
    merchant: str
    category: str = "retail"
    amount: float = Field(gt=0)
    lat: float = 0.0
    lon: float = 0.0
    country: str = "IN"

    def to_transaction(self) -> Transaction:
        data = self.model_dump()
        data["txn_id"] = self.txn_id or f"api_{int(time.time() * 1000)}"
        data["ts"] = self.ts if self.ts is not None else time.time()
        return Transaction(**data)


class SimulateIn(BaseModel):
    n: int = Field(default=500, ge=1, le=20000)
    fraud_rate: float = Field(default=0.03, ge=0.0, le=0.5)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_fitted": engine.model.fitted,
            "trees": len(engine.model.trees), "processed": engine.n_processed,
            "train_seconds": getattr(app.state, "train_seconds", None)}


@app.post("/score")
def score(payload: TransactionIn) -> dict:
    return engine.ingest(payload.to_transaction()).to_dict()


@app.post("/simulate")
def simulate(payload: SimulateIn) -> dict:
    """Score N labelled transactions and report precision / recall."""
    counts = {"ALLOW": 0, "REVIEW": 0, "BLOCK": 0}
    tp = fp = fn = tn = 0
    t0 = time.perf_counter()

    for txn in generator.stream(payload.n, fraud_rate=payload.fraud_rate):
        decision = engine.ingest(txn)
        counts[decision.verdict] += 1
        flagged, fraud = decision.verdict != "ALLOW", txn.label != "legit"
        tp, fp, fn, tn = (tp + (flagged and fraud), fp + (flagged and not fraud),
                          fn + (not flagged and fraud), tn + (not flagged and not fraud))

    elapsed = time.perf_counter() - t0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"processed": payload.n, "seconds": round(elapsed, 3),
            "throughput_per_sec": round(payload.n / elapsed) if elapsed else 0,
            "verdicts": counts, "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


@app.get("/stats")
def stats() -> dict:
    return engine.stats()


@app.get("/alerts")
def alerts(limit: int = 25) -> dict:
    return {"alerts": engine.top_alerts(limit=limit)}


@app.get("/rings")
def rings(min_size: int = 6) -> dict:
    return {"rings": engine.rings(min_size=min_size)}


@app.get("/recent")
def recent(limit: int = 50) -> dict:
    return {"recent": [d.to_dict() for d in engine.recent[-limit:]][::-1]}


@app.get("/introspect")
def introspect() -> dict:
    """Live internals of every data structure — the demo / teaching view."""
    keys = engine.profiles.keys_mru_first(1)
    heap_min = engine.alerts.peek_min()
    return {
        "lru_cache": {**engine.profiles.stats(),
                      "mru_keys": engine.profiles.keys_mru_first(8)},
        "bloom_filter": engine.blacklist.stats(),
        "count_min_sketch": engine.merchant_freq.stats(),
        "union_find": {"entities": engine.graph.n_elements,
                       "components": engine.graph.n_components,
                       "avg_find_path_length": round(engine.graph.avg_path_length, 4),
                       "largest_component": len(engine.graph.components()[0])
                                            if engine.graph.n_elements else 0},
        "top_k_heap": {"k": engine.alerts.k, "held": len(engine.alerts),
                       "seen": engine.alerts.n_seen, "admitted": engine.alerts.n_admitted,
                       "admission_rate": round(engine.alerts.admission_rate, 4),
                       "heap_valid": engine.alerts.is_valid_heap(),
                       "weakest_survivor": heap_min[0] if heap_min else None},
        "isolation_forest": {"trees": len(engine.model.trees),
                             "sample_size": engine.model.sample_size,
                             "anomaly_floor": round(engine.anomaly_floor, 4)},
        "hottest_card_profile": engine.profiles.get(keys[0]).snapshot() if keys else None,
    }


def _tick(n: int = 6, fraud_rate: float = 0.06) -> list:
    """Push a small batch through the engine and return the decisions."""
    return [engine.ingest(txn).to_dict()
            for txn in generator.stream(n, fraud_rate=fraud_rate)]


@app.post("/tick")
def tick(n: int = 6) -> dict:
    """Polling equivalent of the WebSocket feed.

    Free hosting tiers often do not proxy WebSocket connections, so the
    dashboard falls back to polling this endpoint and behaves identically.
    """
    return {"decisions": _tick(min(max(n, 1), 50)), "stats": engine.stats()}


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            for decision in _tick():
                await ws.send_text(json.dumps(decision))
            await ws.send_text(json.dumps({"_type": "stats", **engine.stats()}))
            await asyncio.sleep(0.5)
    except (WebSocketDisconnect, Exception):
        return


@app.get("/")
def index():
    path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(path):
        return FileResponse(path)
    return JSONResponse({"error": "dashboard not found", "expected": path}, status_code=404)


if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
