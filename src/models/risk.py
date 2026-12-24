"""
Late-arrival probability and risk tiers.
Authored and engineered by Manish Kumar Desireddi.
"""

from typing import Tuple

TIER_FLOORS = ((0.60, "CRITICAL"), (0.30, "ELEVATED"), (0.10, "LOW"))


def risk_tier(probability: float) -> str:
    for floor, tier in TIER_FLOORS:
        if probability >= floor:
            return tier
    return "NO RISK"


def late_risk(arrival_tail: float) -> Tuple[float, str]:
    """Capped below certainty because the tail is a share of a finite error sample."""
    prob = round(min(0.99, arrival_tail), 3)
    return prob, risk_tier(prob)
