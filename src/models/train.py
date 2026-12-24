"""
Single training path shared by the benchmark runner and API cold start.
Authored and engineered by Manish Kumar Desireddi.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import polars as pl

from src.data.features import FeatureExtractor
from src.data.schema import get_db_connection
from src.models.arrival import TripArrivalModel
from src.models.cascade import ChainedStageCascadeRegressor
from src.models.scenario import ScenarioEffects, fit_scenario_effects

ARRIVAL_FILE = "arrival_model.joblib"
CASCADE_FILE = "cascade_model.joblib"
SCENARIO_FILE = "scenario_effects.json"


@dataclass
class TrainedModels:
    arrival: TripArrivalModel
    cascade: ChainedStageCascadeRegressor
    scenario: ScenarioEffects


@dataclass
class JourneyStore:
    shipments: Dict[str, dict]
    stages: Dict[str, List[dict]]


def load_journeys(db_path: Path) -> JourneyStore:
    conn = get_db_connection(db_path, read_only=True)
    try:
        ships = conn.execute("SELECT * FROM shipments").df().to_dict(orient="records")
        rows = conn.execute("SELECT * FROM shipment_stages ORDER BY shipment_id, stage_sequence").df()
    finally:
        conn.close()
    stages: Dict[str, List[dict]] = {}
    for row in rows.to_dict(orient="records"):
        stages.setdefault(row["shipment_id"], []).append(row)
    return JourneyStore({s["shipment_id"]: s for s in ships}, stages)


def train_models(train_df: pl.DataFrame, extractor: FeatureExtractor, journeys: JourneyStore) -> TrainedModels:
    ids = set(train_df["shipment_id"].unique().to_list())
    arrival = TripArrivalModel()
    arrival.fit(train_df, extractor, journeys.stages)
    cascade = ChainedStageCascadeRegressor()
    cascade.fit_rollout_aware(
        train_df, extractor,
        {sid: journeys.shipments[sid] for sid in ids},
        {sid: journeys.stages[sid] for sid in ids},
    )
    scenario = fit_scenario_effects(extractor, {sid: journeys.stages[sid] for sid in sorted(ids)})
    return TrainedModels(arrival, cascade, scenario)


def load_models(models_dir: Path) -> Optional[TrainedModels]:
    """None unless every part of a training run is present."""
    paths = [models_dir / name for name in (ARRIVAL_FILE, CASCADE_FILE, SCENARIO_FILE)]
    if not all(path.exists() for path in paths):
        return None
    return TrainedModels(joblib.load(paths[0]), joblib.load(paths[1]), ScenarioEffects.load(paths[2]))


def save_models(models: TrainedModels, models_dir: Path) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(models.arrival, models_dir / ARRIVAL_FILE, compress=3)
    joblib.dump(models.cascade, models_dir / CASCADE_FILE, compress=3)
    models.scenario.save(models_dir / SCENARIO_FILE)
