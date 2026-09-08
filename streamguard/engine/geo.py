"""Haversine distance and the impossible-travel test. O(1), stateless.
"""

import math

EARTH_RADIUS_KM = 6371.0
MAX_HUMAN_SPEED_KMH = 900.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, a)))


def implied_speed_kmh(lat1, lon1, t1, lat2, lon2, t2) -> float:
    hours = abs(t2 - t1) / 3600.0
    if hours <= 1e-9:       # same instant, different place
        return float("inf") if haversine_km(lat1, lon1, lat2, lon2) > 1.0 else 0.0
    return haversine_km(lat1, lon1, lat2, lon2) / hours


def is_impossible_travel(speed_kmh: float) -> bool:
    return speed_kmh > MAX_HUMAN_SPEED_KMH
