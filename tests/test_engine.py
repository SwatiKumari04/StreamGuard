"""End-to-end tests: the engine must actually catch the planted fraud.
"""

import os
import random
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

from _runner import run                                                # noqa: E402
from streamguard.data.generator import StreamGenerator                    # noqa: E402
from streamguard.engine import FraudEngine                                # noqa: E402
from streamguard.engine.model import IsolationForest, average_path_length  # noqa: E402


def _engine(seed: int = 42):
    gen = StreamGenerator(n_cards=400, seed=seed)
    eng = FraudEngine(profile_capacity=5000)
    eng.blacklist_devices(gen.known_bad_devices)
    eng.train(gen.warmup(2000))
    return gen, eng


def _cluster(n=500, seed=0):
    rng = random.Random(seed)
    return [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(n)]


# ----------------------------------------------------------------- the model
def test_isolation_forest_separates_outliers():
    forest = IsolationForest(n_trees=100, sample_size=128).fit(_cluster())
    inlier, outlier = forest.score([0.0, 0.0]), forest.score([25.0, 25.0])
    assert outlier > inlier and outlier > 0.65, (inlier, outlier)


def test_average_path_length_formula():
    assert average_path_length(1) == 0.0 and average_path_length(2) == 1.0
    assert 8.0 < average_path_length(256) < 12.0


def test_model_serialisation_roundtrip():
    a = IsolationForest(n_trees=25, sample_size=64).fit(_cluster(300, seed=1))
    b = IsolationForest.from_json(a.to_json())
    assert abs(a.score([3.0, -2.0]) - b.score([3.0, -2.0])) < 1e-9


# -------------------------------------------------------------- the pipeline
def test_catches_card_testing():
    gen, eng = _engine()
    verdicts = [eng.ingest(t).verdict for t in gen.card_testing()]
    assert sum(v != "ALLOW" for v in verdicts) / len(verdicts) > 0.7, verdicts


def test_catches_impossible_travel():
    gen, eng = _engine()
    first, second = gen.impossible_travel()
    eng.ingest(first)
    d = eng.ingest(second)
    assert d.verdict != "ALLOW"
    assert any(r["code"] == "IMPOSSIBLE_TRAVEL" for r in d.reasons), d.reasons


def test_catches_fraud_ring_and_links_members():
    gen, eng = _engine()
    for txn in gen.fraud_ring(size=8):
        eng.ingest(txn)
    rings = eng.rings(min_size=6)
    assert rings and rings[0]["n_cards"] >= 4


def test_accuracy_on_full_stream():
    gen, eng = _engine()
    tp = fp = fn = 0
    for txn in gen.stream(4000, fraud_rate=0.04):
        flagged, fraud = eng.ingest(txn).verdict != "ALLOW", txn.label != "legit"
        tp, fp, fn = tp + (flagged and fraud), fp + (flagged and not fraud), \
            fn + (not flagged and fraud)
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    assert precision > 0.85, f"precision {precision:.3f}"
    assert recall > 0.90, f"recall {recall:.3f}"


def test_no_data_leakage_into_baseline():
    """The transaction being scored must not already be inside its own baseline."""
    gen, eng = _engine()
    txn = gen.normal()
    before = eng.profiles.get(txn.card_id)
    n_before = before.n if before else 0
    eng.ingest(txn)
    assert eng.profiles.get(txn.card_id).n == n_before + 1


def test_lru_bounds_memory():
    gen = StreamGenerator(n_cards=400, seed=3)
    eng = FraudEngine(profile_capacity=50)
    eng.train(gen.warmup(400))
    for txn in gen.stream(3000, fraud_rate=0.0):
        eng.ingest(txn)
    assert len(eng.profiles) <= 50 and eng.profiles.evictions > 0


def test_latency_budget():
    gen, eng = _engine()
    for txn in gen.stream(2000, fraud_rate=0.03):
        eng.ingest(txn)
    assert eng.stats()["avg_latency_us"] < 2000, eng.stats()["avg_latency_us"]


if __name__ == "__main__":
    sys.exit(run(globals()))
