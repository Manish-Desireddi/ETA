"""
CascadeETA ML Service & In-Memory Inference/Simulation Engine.
Provides sub-second querying, stage-cascade dynamic rollout, counterfactual simulations,
and TreeSHAP feature attribution calculations.
Ensures thread-safe read-only DuckDB access and persisted model loading.
Authored and engineered by Manish Kumar Desireddi.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import datetime
import json
import os
import threading
import logging
import time
import numpy as np

from src.config import settings
from src.data.schema import get_db_connection
from src.data.features import FeatureExtractor
from src.models.arrival import ArrivalForecast, TripArrivalModel, apply_adjustments, stage_adjustments, stage_floors
from src.models.cascade import ChainedStageCascadeRegressor, FEATURE_COLUMNS
from src.models.risk import late_risk
from src.models.scenario import ScenarioEffects, apply_scenario
from src.models.train import TrainedModels, load_journeys, load_models, save_models, train_models
from src.models.explainer import StageCascadeTreeShapExplainer
from src.models.split import create_out_of_time_split

logger = logging.getLogger("cascade_eta.service")


def to_datetime(val: Any) -> datetime.datetime:
    dt = None
    if isinstance(val, datetime.datetime):
        dt = val
    elif hasattr(val, "to_pydatetime"):
        dt = val.to_pydatetime()
    elif isinstance(val, str):
        val_str = val.strip()
        if "." in val_str:
            try:
                dt = datetime.datetime.strptime(val_str[:26], "%Y-%m-%d %H:%M:%S.%f")
            except Exception:
                pass
        if dt is None:
            try:
                dt = datetime.datetime.fromisoformat(val_str.rstrip("Z"))
            except Exception:
                try:
                    dt = datetime.datetime.strptime(val_str[:19], "%Y-%m-%d %H:%M:%S")
                except Exception:
                    dt = datetime.datetime.now()
    else:
        dt = datetime.datetime.now()
    if dt.tzinfo is not None:
        dt = dt.replace(tzinfo=None)
    return dt


# The feed's scan timestamps are naive Indian local time.
FEED_UTC_OFFSET = "+05:30"


def to_iso8601(val: Any) -> str:
    if val is None:
        return ""
    return to_datetime(val).strftime("%Y-%m-%dT%H:%M:%S") + FEED_UTC_OFFSET


def resolve_inspection_stage(shipment: Dict[str, Any], n_stages: int, requested: Optional[int]) -> int:
    """
    Last stage treated as observed. For a truck still on the road this cannot pass its latest
    completed stage, otherwise the replay would read scans that have not happened yet.
    """
    known = min(int(shipment["current_stage_sequence"]), n_stages - 1)
    if requested is None:
        return max(1, known)
    ceiling = known if shipment["status"] == "IN_TRANSIT" else n_stages - 1
    return max(1, min(ceiling, int(requested)))


FEATURE_SHIPMENT_KEYS = (
    "total_scheduled_duration_hours", "sla_target_hours",
    "scheduled_arrival_ts", "scheduled_departure_ts",
)


@dataclass
class TripForecast:
    inspection_stage: int
    elapsed_hours: float
    known_delay: float
    allowance: float
    arrival: ArrivalForecast
    raw_stages: List[Dict[str, Any]]
    stages: List[Dict[str, Any]]
    adjustments: List[float]

    @property
    def total_delays(self) -> Tuple[float, float, float]:
        a = self.arrival
        return self.known_delay + a.p10, self.known_delay + a.median, self.known_delay + a.p90

    @property
    def risk(self) -> Tuple[float, str]:
        return late_risk(self.arrival.probability_above(self.allowance - self.known_delay))

    def arrival_times(self) -> Tuple[datetime.datetime, datetime.datetime, datetime.datetime]:
        eta, a = to_datetime(self.stages[-1]["projected_end_ts"]), self.arrival
        return (
            eta + datetime.timedelta(hours=a.p10 - a.median), eta,
            eta + datetime.timedelta(hours=a.p90 - a.median),
        )


class CascadeETAMLService:
    _instance = None
    _lock = threading.Lock()

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or Path(settings.database_path)
        self.feature_extractor = FeatureExtractor(db_path=self.db_path)
        self.cascade_model: Optional[ChainedStageCascadeRegressor] = None
        self.arrival_model: Optional[TripArrivalModel] = None
        self.scenario_effects: Optional[ScenarioEffects] = None
        self.explainer: Optional[StageCascadeTreeShapExplainer] = None
        self._is_initialized = False
        self._started = time.monotonic()
        self._feature_inputs_by_id: Dict[str, Dict[str, Any]] = {}
        self._db_lock = threading.Lock()
        
        # High-performance in-memory cache for sub-10ms API responses
        self._shipments_by_id: Dict[str, Dict[str, Any]] = {}
        self._shipments_list: List[Dict[str, Any]] = []
        self._stages_by_shipment: Dict[str, List[Dict[str, Any]]] = {}
        self._counts: Dict[str, Any] = {}
        self._hub_names: Dict[str, str] = {}
        self._hub_locations: List[Dict[str, Any]] = []
        self._replay_ts: Optional[str] = None

    @classmethod
    def get_instance(cls, db_path: Optional[Path] = None) -> "CascadeETAMLService":
        with cls._lock:
            if cls._instance is None:
                cls._instance = CascadeETAMLService(db_path=db_path)
                cls._instance.initialize()
            return cls._instance

    def _forecast(
        self, shipment: Dict[str, Any], stages: List[Dict[str, Any]], inspection_stage: int
    ) -> TripForecast:
        """Trip-level arrival forecast with the cascade's stage split adjusted to add up to it."""
        completed, remaining = stages[:inspection_stage], stages[inspection_stage:]
        last_scan = to_datetime(completed[-1]["actual_end_ts"])
        # At the latest finished stage "now" is the replay clock; an earlier horizon is a rewind to
        # the moment that stage ended.
        elapsed = 0.0
        if shipment["status"] == "IN_TRANSIT" and inspection_stage == int(shipment["current_stage_sequence"]):
            elapsed = max(0.0, (to_datetime(self._replay_ts) - last_scan).total_seconds() / 3600.0)

        nxt = remaining[0]
        features = self.feature_extractor.extract_features_for_stage(
            shipment=shipment,
            completed_stages=completed,
            target_stage_seq=int(nxt["stage_sequence"]),
            projected_start_ts=last_scan,
            target_stage_sched_duration=float(nxt["scheduled_duration_hours"]),
            stage_type=nxt["stage_type"],
            target_nodes=(nxt["from_node"], nxt["to_node"]),
        )
        center, scale = self.arrival_model.predict(self.feature_extractor, features, stages, inspection_stage)
        arrival = self.arrival_model.forecast(center, scale, remaining, elapsed)
        raw = self._rollout(shipment, stages, inspection_stage)
        adjustments = stage_adjustments(raw, arrival, elapsed)
        return TripForecast(
            inspection_stage=inspection_stage,
            elapsed_hours=elapsed,
            known_delay=float(completed[-1]["accumulated_delay_hours"]),
            allowance=max(0.5, float(shipment["sla_target_hours"]) - float(shipment["total_scheduled_duration_hours"])),
            arrival=arrival,
            raw_stages=raw,
            stages=apply_adjustments(raw, adjustments, elapsed),
            adjustments=adjustments,
        )

    def _rollout(
        self, shipment: Dict[str, Any], stages: List[Dict[str, Any]], inspection_stage: int
    ) -> List[Dict[str, Any]]:
        return self.cascade_model.rollout_cascade(
            feature_extractor=self.feature_extractor,
            shipment=shipment,
            completed_stages=stages[:inspection_stage],
            inspection_stage=inspection_stage,
            stage_schedules={int(st["stage_sequence"]): float(st["scheduled_duration_hours"]) for st in stages},
            stages_meta=stages,
        )

    def _hub_name(self, node_id: str) -> str:
        return self._hub_names.get(str(node_id), str(node_id))

    def _load_in_memory_cache(self) -> None:
        """Loads shipments and shipment_stages tables into memory for sub-10ms query execution."""
        with self._db_lock:
            conn = get_db_connection(self.db_path, read_only=True)
            try:
                query = """
                SELECT s.*, 
                       COALESCE(st.max_stage, 5) AS max_stage_count
                FROM shipments s
                LEFT JOIN (
                    SELECT shipment_id, MAX(stage_sequence) AS max_stage
                    FROM shipment_stages
                    GROUP BY shipment_id
                ) st ON s.shipment_id = st.shipment_id
                WHERE s.status <> 'PENDING'
                ORDER BY s.status = 'IN_TRANSIT' DESC, s.scheduled_departure_ts DESC
                """
                ship_rows = conn.execute(query).df().to_dict(orient="records")
                stages_rows = conn.execute(
                    """
                    SELECT st.* FROM shipment_stages st JOIN shipments s USING (shipment_id)
                    WHERE s.status <> 'PENDING' ORDER BY shipment_id, stage_sequence
                    """
                ).df().to_dict(orient="records")
                hubs = conn.execute("SELECT node_id, hub_name, latitude, longitude FROM hubs ORDER BY node_id").fetchall()
                self._hub_names = {node: name for node, name, _, _ in hubs if name}
                self._hub_locations = [
                    {"node_id": node, "name": name or node, "latitude": lat, "longitude": lon}
                    for node, name, lat, lon in hubs if lat is not None
                ]
                self._replay_ts = conn.execute(
                    "SELECT value FROM pipeline_metadata WHERE key = 'replay_ts'"
                ).fetchone()[0]
            finally:
                conn.close()

        self._stages_by_shipment = {}
        for st in stages_rows:
            self._stages_by_shipment.setdefault(st["shipment_id"], []).append(dict(st))

        self._shipments_by_id = {}
        self._feature_inputs_by_id = {}
        processed_list = []
        for r in ship_rows:
            s_id = str(r["shipment_id"])
            max_stage = int(r.get("max_stage_count", 5))
            current_stage_seq = int(r.get("current_stage_sequence", max_stage if r["status"] == "COMPLETED" else 2))

            if r["status"] == "IN_TRANSIT":
                stages = self._stages_by_shipment[s_id]
                forecast = self._forecast(r, stages, resolve_inspection_stage(r, len(stages), None))
                delay = round(forecast.total_delays[1], 2)
                probability, tier = forecast.risk
                running = forecast.raw_stages[0]
                over = forecast.elapsed_hours - (
                    float(running["scheduled_duration_hours"]) + float(running["predicted_residual_p90"])
                )
                live = {
                    "last_hub_node": str(stages[forecast.inspection_stage - 1]["to_node"]),
                    "sla_breach_probability": probability,
                    "p50_eta_ts": to_iso8601(forecast.arrival_times()[1]),
                    "stalled_hours": round(over, 2) if over > 0.0 else None,
                }
            else:
                live = {}
                delay = round(float(r["total_delay_hours"]), 2)
                # Arrived: the outcome is known, so there is no intermediate tier.
                tier = "CRITICAL" if r["sla_breached"] else "NO RISK"

            arrived = r["status"] == "COMPLETED"
            item = {
                "shipment_id": s_id,
                "carrier_id": str(r["carrier_id"]),
                "route_id": str(r["route_id"]),
                "origin_node": str(r["origin_node"]),
                "destination_node": str(r["destination_node"]),
                "origin_name": self._hub_name(r["origin_node"]),
                "destination_name": self._hub_name(r["destination_node"]),
                "status": str(r["status"]),
                "scheduled_departure_ts": to_iso8601(r["scheduled_departure_ts"]),
                "scheduled_arrival_ts": to_iso8601(r["scheduled_arrival_ts"]),
                "total_scheduled_duration_hours": round(float(r["total_scheduled_duration_hours"]), 2),
                "total_actual_duration_hours": round(float(r["total_actual_duration_hours"]), 2) if arrived else None,
                "total_delay_hours": delay,
                "sla_target_hours": round(float(r["sla_target_hours"]), 2),
                "sla_breached": bool(r["sla_breached"]) if arrived else None,
                "risk_tier": tier,
                "current_stage_sequence": current_stage_seq,
                "total_stages": max_stage,
                **live,
            }
            self._shipments_by_id[s_id] = {**dict(r), **item}
            # Display fields in `item` are rounded / stringified; keep the raw values the feature
            # extractor reads so every endpoint produces identical rollouts for a shipment.
            self._feature_inputs_by_id[s_id] = {k: r[k] for k in FEATURE_SHIPMENT_KEYS}
            processed_list.append(item)

        self._shipments_list = processed_list
        total_shipments = len(processed_list)
        total_stages = len(stages_rows)
        in_transit_count = sum(1 for s in processed_list if s["status"] == "IN_TRANSIT")
        completed_count = sum(1 for s in processed_list if s["status"] == "COMPLETED")
        self._counts = {
            "total_shipments": total_shipments,
            "total_stages": total_stages,
            "in_transit_count": in_transit_count,
            "completed_count": completed_count,
            "stages_per_journey": round(total_stages / max(1, total_shipments))
        }
        logger.info("loaded %d shipments and %d stages", total_shipments, total_stages)

    def initialize(self) -> None:
        if self._is_initialized:
            return

        models_dir = Path(settings.models_dir)
        models = load_models(models_dir)
        if models is not None:
            self._use_models(models)
            logger.info("models loaded from %s in %.1fs", models_dir, time.monotonic() - self._started)
            return

        logger.warning("no saved models in %s, training from the database", models_dir)
        matrix = self.feature_extractor.build_dataset_matrix()
        train_df, _, _ = create_out_of_time_split(matrix, self.feature_extractor.train_cutoff_ts)
        models = train_models(train_df, self.feature_extractor, load_journeys(self.db_path))
        save_models(models, models_dir)
        self._use_models(models)
        logger.info("models trained and saved in %.1fs", time.monotonic() - self._started)

    def _use_models(self, models: TrainedModels) -> None:
        self.arrival_model, self.cascade_model = models.arrival, models.cascade
        self.scenario_effects = models.scenario
        self.explainer = StageCascadeTreeShapExplainer(self.cascade_model)
        self._load_in_memory_cache()
        self._is_initialized = True

    def _can_forecast(self) -> bool:
        """Runs one real forecast; a process that answers but cannot predict is not healthy."""
        try:
            live = next(s for s in self._shipments_list if s["status"] == "IN_TRANSIT")
            shipment, stages = self._get_raw_shipment_and_stages(live["shipment_id"])
            low, median, high = self._forecast(
                shipment, stages, resolve_inspection_stage(shipment, len(stages), None)
            ).total_delays
            return low <= median <= high
        except Exception:
            logger.exception("health forecast failed")
            return False

    def get_health_telemetry(self) -> Dict[str, Any]:
        if not self._counts:
            self._load_in_memory_cache()

        brier_score = forecast_error_hours = None
        alert_levels, route_error_hours = [], {}
        model_horizon_mae = {}
        metrics_file = Path(settings.benchmark_metrics_path)
        if metrics_file.exists():
            try:
                with open(metrics_file, "r") as f:
                    metrics_data = json.load(f)
                brier_score = metrics_data.get("overall_late_risk", {}).get("brier_score")
                forecast_error_hours = metrics_data.get("against_plan", {}).get("served_mae")
                alert_levels = metrics_data.get("alert_levels", [])
                by_route = metrics_data.get("segments", {}).get("route_history", {})
                route_error_hours = {kind: block["mae"] for kind, block in by_route.items()}
                horizons = metrics_data.get("horizons", {})
                for h_key, h_val in horizons.items():
                    c_mae = h_val.get("served_forecast", {}).get("mae")
                    if c_mae is not None:
                        model_horizon_mae[h_key] = c_mae
            except Exception:
                pass

        return {
            "status": "ONLINE" if self._can_forecast() else "DEGRADED",
            "version": os.environ.get("RENDER_GIT_COMMIT", "")[:7] or None,
            "uptime_seconds": round(time.monotonic() - self._started),
            "engine": "TripArrivalLightGBM+StageCascade",
            "replay_ts": to_iso8601(self._replay_ts),
            "total_shipments": self._counts.get("total_shipments", 0),
            "total_stages": self._counts.get("total_stages", 0),
            "stages_per_journey": self._counts.get("stages_per_journey", 0),
            "in_transit_count": self._counts.get("in_transit_count", 0),
            "completed_count": self._counts.get("completed_count", 0),
            "brier_score": brier_score,
            "forecast_error_hours": forecast_error_hours,
            "model_horizon_mae": model_horizon_mae,
            "alert_levels": alert_levels,
            "route_error_hours": route_error_hours,
        }

    def get_hub_locations(self) -> List[Dict[str, Any]]:
        return self._hub_locations

    def get_shipments(
        self,
        status: Optional[str] = None,
        risk_tier: Optional[str] = None,
        carrier_id: Optional[str] = None,
        limit: int = 300
    ) -> List[Dict[str, Any]]:
        if not self._shipments_list:
            self._load_in_memory_cache()

        results = []
        for s in self._shipments_list:
            if status and s["status"] != status:
                continue
            if risk_tier and s["risk_tier"] != risk_tier:
                continue
            if carrier_id and s["carrier_id"] != carrier_id:
                continue
            results.append(s)
            if len(results) >= limit:
                break
        return results

    def _get_raw_shipment_and_stages(self, shipment_id: str) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
        if not self._shipments_by_id:
            self._load_in_memory_cache()

        shipment = self._shipments_by_id.get(shipment_id)
        if not shipment:
            return None
        stages = self._stages_by_shipment.get(shipment_id, [])
        return {**dict(shipment), **self._feature_inputs_by_id.get(shipment_id, {})}, [dict(s) for s in stages]

    def _stage_details(
        self, shipment_id: str, stages: List[Dict[str, Any]], predicted: List[Dict[str, Any]],
        inspection_stage: int, id_tag: str
    ) -> List[Dict[str, Any]]:
        """Observed stages up to the horizon followed by the predicted ones, ready to serve."""
        def common(row: Dict[str, Any], start: Any, end: Any) -> Dict[str, Any]:
            planned = stages[int(row["stage_sequence"]) - 1]
            return {
                "stage_sequence": int(row["stage_sequence"]),
                "stage_name": str(row["stage_name"]),
                "stage_type": str(row["stage_type"]),
                "from_node": str(row["from_node"]),
                "to_node": str(row["to_node"]),
                "from_name": self._hub_name(row["from_node"]),
                "to_name": self._hub_name(row["to_node"]),
                "scheduled_start_ts": to_iso8601(planned["scheduled_start_ts"]),
                "scheduled_end_ts": to_iso8601(planned["scheduled_end_ts"]),
                "actual_start_ts": to_iso8601(start),
                "actual_end_ts": to_iso8601(end),
                **{
                    key: round(float(row[key]), 2) for key in (
                        "scheduled_duration_hours", "actual_duration_hours", "duration_residual_hours",
                        "accumulated_delay_hours", "delay_velocity_hours", "alpha_k",
                    )
                },
            }

        details = [
            {
                **common(st, st["actual_start_ts"], st["actual_end_ts"]),
                "stage_id": str(st["stage_id"]),
                "is_imputed_flag": bool(st["is_imputed_flag"]),
                "status": "CURRENT" if st["stage_sequence"] == inspection_stage else "COMPLETED",
            }
            for st in stages[:inspection_stage]
        ]
        details += [
            {
                **common(st, st["projected_start_ts"], st["projected_end_ts"]),
                "stage_id": f"{shipment_id}_{id_tag}_STAGE_{st['stage_sequence']}",
                "is_imputed_flag": False,
                "status": "PREDICTED",
                **{
                    key: round(float(st[key]), 2)
                    for key in ("predicted_residual_p10", "predicted_residual_p50", "predicted_residual_p90")
                },
            }
            for st in predicted
        ]
        return details

    def get_shipment_cascade(self, shipment_id: str, inspection_stage: Optional[int] = None) -> Optional[Dict[str, Any]]:
        raw_data = self._get_raw_shipment_and_stages(shipment_id)
        if not raw_data:
            return None
        shipment, stages = raw_data

        inspection_stage = resolve_inspection_stage(shipment, len(stages), inspection_stage)

        forecast = self._forecast(shipment, stages, inspection_stage)
        stage_details = self._stage_details(shipment_id, stages, forecast.stages, inspection_stage, "PRED")
        p10_ts, final_end_ts, p90_ts = forecast.arrival_times()
        p10_total_delay, p50_total_delay, p90_total_delay = forecast.total_delays
        breach_prob, tier = forecast.risk

        arrived = shipment["status"] == "COMPLETED"
        summary = {
            "shipment_id": str(shipment["shipment_id"]),
            "carrier_id": str(shipment["carrier_id"]),
            "route_id": str(shipment["route_id"]),
            "origin_node": str(shipment["origin_node"]),
            "destination_node": str(shipment["destination_node"]),
            "origin_name": self._hub_name(shipment["origin_node"]),
            "destination_name": self._hub_name(shipment["destination_node"]),
            "status": str(shipment["status"]),
            "scheduled_departure_ts": to_iso8601(shipment["scheduled_departure_ts"]),
            "scheduled_arrival_ts": to_iso8601(shipment["scheduled_arrival_ts"]),
            "total_scheduled_duration_hours": round(float(shipment["total_scheduled_duration_hours"]), 2),
            "total_actual_duration_hours": round(float(shipment["total_actual_duration_hours"]), 2) if arrived else None,
            "total_delay_hours": round(float(shipment["total_delay_hours"]) if arrived else p50_total_delay, 2),
            "sla_target_hours": round(float(shipment["sla_target_hours"]), 2),
            "sla_breached": bool(shipment["sla_breached"]) if arrived else None,
            "risk_tier": tier,
            "current_stage_sequence": int(shipment.get("current_stage_sequence", inspection_stage)),
            "total_stages": len(stages)
        }

        # Monotonicity check
        for i in range(1, len(stage_details)):
            prev_e = to_datetime(stage_details[i-1]["actual_end_ts"])
            curr_s = to_datetime(stage_details[i]["actual_start_ts"])
            assert curr_s >= prev_e, f"Monotonicity violated between stage {i} and {i+1}"

        return {
            "shipment": summary,
            "inspection_stage": inspection_stage,
            "total_stages": len(stages),
            "route_trips_seen": self.feature_extractor.route_trip_count(shipment["route_id"]),
            "current_stage_elapsed_hours": round(forecast.elapsed_hours, 2),
            "stages": stage_details,
            "p10_eta_ts": to_iso8601(p10_ts),
            "p50_eta_ts": to_iso8601(final_end_ts),
            "p90_eta_ts": to_iso8601(p90_ts),
            "p10_total_delay_hours": round(p10_total_delay, 2),
            "p50_total_delay_hours": round(p50_total_delay, 2),
            "p90_total_delay_hours": round(p90_total_delay, 2),
            "sla_breach_probability": breach_prob,
            "risk_tier": tier
        }

    def _persist_simulation_log(
        self, shipment_id, inspection_stage, simulated_shap,
        p10_ts, p50_ts, p90_ts, p10_delay, p50_delay, p90_delay, breach_prob
    ) -> None:
        pred_id = f"SIM_{shipment_id}_{inspection_stage}_{int(datetime.datetime.now().timestamp() * 1000)}"
        shap = simulated_shap or {}
        try:
            with self._db_lock:
                write_conn = get_db_connection(self.db_path, read_only=False)
                try:
                    write_conn.execute("""
                    INSERT INTO eta_predictions (
                        prediction_id, shipment_id, inspection_stage, model_type,
                        predicted_at_ts, p10_eta_ts, p50_eta_ts, p90_eta_ts,
                        p10_delay_hours, p50_delay_hours, p90_delay_hours,
                        sla_breach_probability, shap_upstream_hours, shap_congestion_hours,
                        shap_cutoff_hours, shap_resistance_hours
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """, [
                        pred_id, shipment_id, inspection_stage, "SIMULATION_COUNTERFACTUAL",
                        datetime.datetime.now(), p10_ts, p50_ts, p90_ts,
                        round(p10_delay, 2), round(p50_delay, 2), round(p90_delay, 2),
                        breach_prob,
                        shap.get("upstream_inherited_delay_hours", 0.0),
                        shap.get("hub_congestion_hours", 0.0),
                        shap.get("schedule_cutoff_hours", 0.0),
                        shap.get("route_resistance_hours", 0.0)
                    ])
                finally:
                    write_conn.close()
        except Exception as exc:
            logger.warning("simulation audit log write failed for %s: %s", shipment_id, exc)

    def simulate_counterfactual(
        self,
        shipment_id: str,
        congestion_mult: float = 1.0,
        dwell_offset_hrs: float = 0.0,
        speed_mult: float = 1.0,
        inspection_stage: Optional[int] = None,
        target_stage_seq: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        raw_data = self._get_raw_shipment_and_stages(shipment_id)
        if not raw_data:
            return None
        shipment, stages = raw_data

        inspection_stage = resolve_inspection_stage(shipment, len(stages), inspection_stage)

        baseline_cascade = self.get_shipment_cascade(shipment_id, inspection_stage=inspection_stage)
        if not baseline_cascade:
            return None

        base = self._forecast(shipment, stages, inspection_stage)
        sim_rollout = apply_scenario(
            base.stages, self.scenario_effects, base.elapsed_hours,
            congestion_mult=congestion_mult, dwell_offset_hrs=dwell_offset_hrs, speed_mult=speed_mult,
        )
        change = float(sim_rollout[-1]["accumulated_delay_hours"]) - float(base.stages[-1]["accumulated_delay_hours"])

        # Risk uses the baseline error distribution moved by the median change. Widening it under
        # stress would lower the risk of trips whose median is already past the allowance.
        shifted = base.arrival.shifted(change)
        sim_breach_prob, sim_risk_tier = late_risk(shifted.probability_above(base.allowance - base.known_delay))
        band = lambda rows: sum(r["predicted_residual_p90"] - r["predicted_residual_p10"] for r in rows)  # noqa: E731
        stretch = band(sim_rollout) / band(base.stages) if band(base.stages) > 0.05 else 1.0
        sim_p50_total_delay = base.known_delay + shifted.median
        # The truck still cannot arrive before every remaining stage has run at its minimum.
        earliest = base.known_delay + sum(stage_floors(base.stages, base.elapsed_hours))
        sim_p10_total_delay = max(
            min(earliest, sim_p50_total_delay), sim_p50_total_delay - stretch * (shifted.median - shifted.p10)
        )
        sim_p90_total_delay = sim_p50_total_delay + stretch * (shifted.p90 - shifted.median)
        sim_final_end = to_datetime(sim_rollout[-1]["projected_end_ts"])
        sim_p10_ts = sim_final_end + datetime.timedelta(hours=sim_p10_total_delay - sim_p50_total_delay)
        sim_p90_ts = sim_final_end + datetime.timedelta(hours=sim_p90_total_delay - sim_p50_total_delay)
        sim_stages = self._stage_details(shipment_id, stages, sim_rollout, inspection_stage, "SIM")

        base_prob = float(baseline_cascade["sla_breach_probability"])
        delta_delay = round(change, 2)
        delta_breach = round(sim_breach_prob - base_prob, 3)

        # Explain the exact row the rollout scored, so the attribution always sums to the stage card.
        target_shap_seq = target_stage_seq or min(inspection_stage + 1, len(stages))
        target_shap_seq = max(1, min(len(stages), target_shap_seq))
        if target_shap_seq <= inspection_stage:
            simulated_shap = self.explain_stage_prediction(shipment_id, target_shap_seq, inspection_stage)
        else:
            idx = target_shap_seq - inspection_stage - 1
            simulated_shap = self._explain_predicted_stage(shipment_id, sim_rollout[idx], base.adjustments[idx])

        # Audit logging mutates the shipped DuckDB file, so it is opt-in. Read paths stay
        # side-effect free by default (tests and read-only deployments rely on this).
        if os.environ.get("PERSIST_SIMULATION_LOG") == "1":
            self._persist_simulation_log(
                shipment_id, inspection_stage, simulated_shap,
                sim_p10_ts, sim_final_end, sim_p90_ts,
                sim_p10_total_delay, sim_p50_total_delay, sim_p90_total_delay, sim_breach_prob
            )

        return {
            "shipment_id": shipment_id,
            "inspection_stage": inspection_stage,
            "baseline_p50_eta_ts": baseline_cascade["p50_eta_ts"],
            "baseline_p50_delay_hours": baseline_cascade["p50_total_delay_hours"],
            "baseline_sla_breach_probability": baseline_cascade["sla_breach_probability"],
            "baseline_breach_probability": baseline_cascade["sla_breach_probability"],
            "simulated_p50_delay_hours": round(sim_p50_total_delay, 2),
            "simulated_sla_breach_probability": sim_breach_prob,
            "simulated_breach_probability": sim_breach_prob,
            "simulated_risk_tier": sim_risk_tier,
            "delta_delay_hours": delta_delay,
            "delta_breach_probability": delta_breach,
            "simulated_p10_eta_ts": to_iso8601(sim_p10_ts),
            "simulated_p50_eta_ts": to_iso8601(sim_final_end),
            "simulated_p90_eta_ts": to_iso8601(sim_p90_ts),
            "simulated_stages": sim_stages,
            "simulated_shap_explanation": simulated_shap,
            "effects": asdict(self.scenario_effects),
        }

    def _explain_predicted_stage(
        self, shipment_id: str, stage: Dict[str, Any], adjustment: float
    ) -> Dict[str, Any]:
        """
        Model attribution, the trip-level adjustment, and whatever the sliders (speed, dwell offset,
        duration floor) added on top. The parts sum to the stage card.
        """
        seq = int(stage["stage_sequence"])
        raw = self.explainer.explain_stage_prediction(seq, stage["model_input"])
        buckets = dict(raw["bucketed_attributions"])
        predicted = round(float(stage["duration_residual_hours"]), 3)
        slider_bucket = "hub_congestion_hours" if stage["stage_type"] == "DWELL" else "route_resistance_hours"
        slider_effect = predicted - raw["predicted_residual_hours"] - adjustment
        buckets[slider_bucket] = round(buckets[slider_bucket] + slider_effect, 3)
        return {
            **self._explanation(shipment_id, seq, raw),
            **buckets,
            "predicted_residual_hours": predicted,
            "trip_adjustment_hours": round(adjustment, 3),
        }

    @staticmethod
    def _explanation(shipment_id: str, stage_seq: int, raw: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "shipment_id": shipment_id,
            "stage_sequence": stage_seq,
            "base_value_hours": raw["base_value_hours"],
            "predicted_residual_hours": raw["predicted_residual_hours"],
            **raw["bucketed_attributions"],
            "top_features": [
                {"feature_name": name, "shap_value_hours": round(float(val), 3)} for name, val in raw["top_features"]
            ],
        }

    def explain_stage_prediction(
        self,
        shipment_id: str,
        stage_seq: int,
        inspection_stage: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        raw_data = self._get_raw_shipment_and_stages(shipment_id)
        if not raw_data:
            return None
        shipment, stages = raw_data

        max_stage = len(stages)
        stage_seq = max(1, min(max_stage, int(stage_seq)))
        if inspection_stage is not None or shipment["status"] == "IN_TRANSIT":
            inspection_stage = resolve_inspection_stage(shipment, max_stage, inspection_stage)

        target_stage = next((s for s in stages if s["stage_sequence"] == stage_seq), None)
        if not target_stage:
            return None

        if inspection_stage is not None and stage_seq > inspection_stage:
            forecast = self._forecast(shipment, stages, inspection_stage)
            idx = stage_seq - inspection_stage - 1
            return self._explain_predicted_stage(shipment_id, forecast.stages[idx], forecast.adjustments[idx])

        completed = stages[:stage_seq - 1]
        feat = self.feature_extractor.extract_features_for_stage(
            shipment=shipment,
            completed_stages=completed,
            target_stage_seq=stage_seq,
            projected_start_ts=to_datetime(completed[-1]["actual_end_ts"] if completed else target_stage["scheduled_start_ts"]),
            target_stage_sched_duration=float(target_stage["scheduled_duration_hours"]),
            stage_type=target_stage["stage_type"],
            target_nodes=(target_stage["from_node"], target_stage["to_node"])
        )
        raw = self.explainer.explain_stage_prediction(
            stage_seq, np.array([[feat[col] for col in FEATURE_COLUMNS]])
        )
        return {
            **self._explanation(shipment_id, stage_seq, raw),
            "realized_residual_hours": round(float(target_stage["duration_residual_hours"]), 2),
        }
