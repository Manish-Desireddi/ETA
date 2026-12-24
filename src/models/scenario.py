"""
What-if effects for the simulator.

Speed and extra dwell are arithmetic: a leg driven at half speed takes twice as long. The two
effects that are not arithmetic, hub load and how an earlier delay changes later stages, are
measured on completed training trips. They are observational estimates, not experiments, so their
95% ranges are stored and served with them.
Authored and engineered by Manish Kumar Desireddi.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence
import json
import math

import numpy as np

from src.data.features import STAGE_HISTORY_CLIP_HOURS, FeatureExtractor
from src.models.arrival import apply_adjustments, stage_floors

# Fewer repeats than this say nothing about variation within a hub or leg.
MIN_VISITS = 3


@dataclass(frozen=True)
class Effect:
    hours: float
    low: float
    high: float
    n_stages: int


@dataclass(frozen=True)
class ScenarioEffects:
    # Extra dwell hours each time a hub's trailing 24 h load doubles.
    load_doubling: Effect
    # Hours a stage changes per hour of delay it inherits; negative means time is won back.
    carry: Dict[str, Effect]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ScenarioEffects":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(Effect(**raw["load_doubling"]), {kind: Effect(**e) for kind, e in raw["carry"].items()})


def _demean(values: np.ndarray, group: np.ndarray) -> np.ndarray:
    counts = np.bincount(group)
    return values - np.column_stack([np.bincount(group, column) / counts for column in values.T])[group]


def _within_group_effects(rows: Sequence[tuple]) -> List[Effect]:
    """
    Least squares of the stage residual on (load, inherited delay) inside each hub or leg, holding
    the hour of day fixed. Errors are clustered by trip because its stages share a truck and a day.
    """
    place, trip, hour, load, inherited, residual = (np.array(column) for column in zip(*rows))
    group = np.unique(place, return_inverse=True)[1]
    repeated = np.bincount(group)[group] >= MIN_VISITS
    group = np.unique(group[repeated], return_inverse=True)[1]
    clip = lambda v: np.clip(v[repeated], -STAGE_HISTORY_CLIP_HOURS, STAGE_HISTORY_CLIP_HOURS)  # noqa: E731

    X = _demean(np.column_stack([load[repeated], clip(inherited), np.eye(24)[hour[repeated]][:, 1:]]), group)
    y = _demean(clip(residual)[:, None], group)[:, 0]
    coef = np.linalg.lstsq(X, y, rcond=None)[0]

    clusters = np.unique(trip[repeated], return_inverse=True)[1]
    scores = np.zeros((clusters.max() + 1, X.shape[1]))
    np.add.at(scores, clusters, X * (y - X @ coef)[:, None])
    bread = np.linalg.pinv(X.T @ X)
    error = np.sqrt(np.diag(bread @ (scores.T @ scores) @ bread))
    return [
        Effect(*(round(float(v), 4) for v in (b, b - 1.96 * s, b + 1.96 * s)), n_stages=int(len(y)))
        for b, s in zip(coef[:2], error[:2])
    ]


def fit_scenario_effects(extractor: FeatureExtractor, stages_by_shipment: Dict[str, List[dict]]) -> ScenarioEffects:
    """Pass completed training trips only."""
    rows: Dict[str, List[tuple]] = {"DWELL": [], "TRANSIT": []}
    for trip, stages in stages_by_shipment.items():
        for before, stage in zip(stages, stages[1:]):
            kind, start = stage["stage_type"], stage["actual_start_ts"]
            load, _, _ = extractor.get_node_congestion(stage["from_node"], start)
            place = stage["from_node"] if kind == "DWELL" else f"{stage['from_node']}|{stage['to_node']}"
            rows[kind].append((
                place, trip, start.hour, math.log2(max(1.0, load)),
                float(before["accumulated_delay_hours"]), float(stage["duration_residual_hours"]),
            ))
    load_doubling, dwell_carry = _within_group_effects(rows["DWELL"])
    _, transit_carry = _within_group_effects(rows["TRANSIT"])
    return ScenarioEffects(load_doubling, {"DWELL": dwell_carry, "TRANSIT": transit_carry})


def apply_scenario(
    stages: Sequence[dict], effects: ScenarioEffects, elapsed_hours: float,
    congestion_mult: float = 1.0, dwell_offset_hrs: float = 0.0, speed_mult: float = 1.0,
) -> List[dict]:
    """The served stage forecasts moved by the scenario; neutral inputs return them unchanged."""
    load_hours = effects.load_doubling.hours * math.log2(congestion_mult)
    moves, stretches, upstream = [], [], 0.0
    for i, (stage, floor) in enumerate(zip(stages, stage_floors(stages, elapsed_hours))):
        stretch = 1.0
        if stage["stage_type"] == "TRANSIT":
            duration = float(stage["actual_duration_hours"])
            # A leg already under way only has its unfinished part left to speed up or slow down.
            left = max(0.0, 1.0 - elapsed_hours / duration) if i == 0 else 1.0
            stretch += left * (1.0 / speed_mult - 1.0)
            move = duration * (stretch - 1.0)
        else:
            move = dwell_offset_hrs + load_hours
        move += effects.carry[stage["stage_type"]].hours * upstream
        move = max(move, floor - float(stage["predicted_residual_p50"]))
        upstream += move
        moves.append(move)
        stretches.append(stretch)

    scenario = apply_adjustments(stages, moves, elapsed_hours)
    for stage, stretch in zip(scenario, stretches):
        median = stage["predicted_residual_p50"]
        stage["predicted_residual_p10"] = median - stretch * (median - stage["predicted_residual_p10"])
        stage["predicted_residual_p90"] = median + stretch * (stage["predicted_residual_p90"] - median)
    return scenario
