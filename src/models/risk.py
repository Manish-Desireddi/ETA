"""
Late-arrival probability and risk tiers.
Authored and engineered by Manish Kumar Desireddi.
"""

from typing import Callable, Optional, Tuple
import math

# The 80% interval spans 2.563 standard deviations of a normal distribution.
P10_P90_SIGMAS = 2.563
MIN_SIGMA_HOURS = 0.40
CLASSIFIER_WEIGHT = 0.15
TIER_FLOORS = ((0.60, "CRITICAL"), (0.30, "ELEVATED"), (0.10, "LOW"))


def risk_tier(probability: float) -> str:
    for floor, tier in TIER_FLOORS:
        if probability >= floor:
            return tier
    return "NO RISK"


def late_probability(
    p10_total_delay: float,
    p50_total_delay: float,
    p90_total_delay: float,
    allowance: float,
    classifier_prob: float,
    tail_calibrator: Optional[Callable[[float], Optional[float]]] = None,
) -> Tuple[float, str]:
    """P(total delay > allowance): calibrated interval tail blended with the direct classifier."""
    sigma = max(MIN_SIGMA_HOURS, (p90_total_delay - p10_total_delay) / P10_P90_SIGMAS)
    z = (allowance - p50_total_delay) / sigma
    tail = tail_calibrator(z) if tail_calibrator is not None else None
    if tail is None:
        tail = 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))
    prob = CLASSIFIER_WEIGHT * classifier_prob + (1.0 - CLASSIFIER_WEIGHT) * tail
    prob = round(max(0.0, min(0.99, prob)), 3)
    return prob, risk_tier(prob)
