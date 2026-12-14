"""
CascadeETA ML Service & In-Memory Inference/Simulation Engine.
Provides sub-second querying, stage-cascade dynamic rollout, counterfactual simulations,
and TreeSHAP feature attribution calculations.
Ensures thread-safe read-only DuckDB access and persisted model loading (<100ms).
Authored and engineered by Manish Kumar Desireddi.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import datetime
import json
import math
import os
import threading
import joblib
import numpy as np
import polars as pl

from src.config import settings
from src.data.schema import get_db_connection
from src.data.features import FeatureExtractor
from src.models.cascade import ChainedStageCascadeRegressor, FEATURE_COLUMNS
from src.models.classifier import CalibratedSLABreachClassifier
from src.models.explainer import StageCascadeTreeShapExplainer
from src.models.split import create_out_of_time_split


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


def to_iso8601(val: Any) -> str:
    if val is None:
        return ""
    dt = to_datetime(val)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


FEATURE_SHIPMENT_KEYS = (
    "total_scheduled_duration_hours", "sla_target_hours",
    "scheduled_arrival_ts", "scheduled_departure_ts",
)


class CascadeETAMLService:
    _instance = None
    _lock = threading.Lock()
    _tail_calibrator = None

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or Path(settings.database_path)
        self.feature_extractor = FeatureExtractor(db_path=self.db_path)
        self.cascade_model: Optional[ChainedStageCascadeRegressor] = None
        self.classifier: Optional[CalibratedSLABreachClassifier] = None
        self.explainer: Optional[StageCascadeTreeShapExplainer] = None
        self._is_initialized = False
        self._feature_inputs_by_id: Dict[str, Dict[str, Any]] = {}
        self._db_lock = threading.Lock()
        
        # High-performance in-memory cache for sub-10ms API responses
        self._shipments_by_id: Dict[str, Dict[str, Any]] = {}
        self._shipments_list: List[Dict[str, Any]] = []
        self._stages_by_shipment: Dict[str, List[Dict[str, Any]]] = {}
        self._counts: Dict[str, Any] = {}

    @classmethod
    def get_instance(cls, db_path: Optional[Path] = None) -> "CascadeETAMLService":
        with cls._lock:
            if cls._instance is None:
                cls._instance = CascadeETAMLService(db_path=db_path)
                cls._instance.initialize()
            return cls._instance

    @staticmethod
    def _compute_breach_prob_and_tier(
        p10_total_delay: float,
        p50_total_delay: float,
        p90_total_delay: float,
        sla_allowance: float,
        clf_prob: float = 0.0
    ) -> Tuple[float, str]:
        spread = max(0.40, (p90_total_delay - p10_total_delay) / 2.563)
        z_sla = (sla_allowance - p50_total_delay) / spread
        tail_prob = float(0.5 * (1.0 - math.erf(z_sla / math.sqrt(2.0))))
        # One model per process: the OOF-fitted Platt tail replaces the Gaussian when available.
        if CascadeETAMLService._tail_calibrator is not None:
            calibrated = CascadeETAMLService._tail_calibrator(z_sla)
            if calibrated is not None:
                tail_prob = calibrated

        if p50_total_delay <= 0.05:
            if p90_total_delay < sla_allowance:
                breach_prob = 0.0 if p50_total_delay <= -0.05 else min(0.04, 0.15 * clf_prob + 0.85 * tail_prob)
            else:
                breach_prob = min(0.08, 0.15 * clf_prob + 0.85 * tail_prob)
            tier = "NO RISK" if breach_prob < 0.10 else "LOW"
        else:
            breach_prob = 0.15 * clf_prob + 0.85 * tail_prob
            if breach_prob >= 0.60 or p50_total_delay > sla_allowance:
                tier = "CRITICAL"
            elif breach_prob >= 0.25 or p50_total_delay > (sla_allowance * 0.65):
                tier = "ELEVATED"
            elif p50_total_delay > 0.05:
                tier = "LOW"
            else:
                tier = "NO RISK"

        breach_prob = round(max(0.0, min(0.99, breach_prob)), 3)
        return breach_prob, tier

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
                ORDER BY s.scheduled_departure_ts DESC
                """
                ship_rows = conn.execute(query).df().to_dict(orient="records")
                stages_rows = conn.execute(
                    "SELECT * FROM shipment_stages ORDER BY shipment_id, stage_sequence"
                ).df().to_dict(orient="records")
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
            sla_allowance = max(0.5, float(r["sla_target_hours"]) - float(r["total_scheduled_duration_hours"]))
            
            # For IN_TRANSIT journeys, project total delay and risk tier evaluated at current_stage_sequence
            if r["status"] == "IN_TRANSIT" and self.cascade_model is not None and self.feature_extractor is not None:
                stages = self._stages_by_shipment.get(s_id, [])
                insp_stage = min(current_stage_seq, max(1, len(stages) - 1))
                completed = stages[:insp_stage]
                stage_schedules = {int(st["stage_sequence"]): float(st["scheduled_duration_hours"]) for st in stages}
                rollout = self.cascade_model.rollout_cascade(
                    feature_extractor=self.feature_extractor,
                    shipment=r,
                    completed_stages=completed,
                    inspection_stage=insp_stage,
                    stage_schedules=stage_schedules,
                    stages_meta=stages
                )
                if rollout:
                    delay = round(float(rollout[-1]["accumulated_delay_hours"]), 2)
                    p10_off, p90_off = self.cascade_model.total_interval_offsets(rollout, insp_stage)
                    p10_delay = delay + p10_off
                    p90_delay = delay + p90_off
                else:
                    delay = round(float(r["total_delay_hours"]), 2)
                    p10_delay = delay
                    p90_delay = delay

                clf_prob = 0.0
                if self.classifier is not None and self.feature_extractor is not None:
                    clf_stage_seq = insp_stage + 1 if insp_stage < len(stages) else len(stages)
                    target_sched_dur = float(stages[clf_stage_seq - 1]["scheduled_duration_hours"])
                    latest_feat = self.feature_extractor.extract_features_for_stage(
                        shipment=r,
                        completed_stages=completed,
                        target_stage_seq=clf_stage_seq,
                        projected_start_ts=to_datetime(completed[-1]["actual_end_ts"]) if completed else datetime.datetime.now(),
                        target_stage_sched_duration=target_sched_dur,
                        stage_type=stages[clf_stage_seq - 1].get("stage_type")
                    )
                    X_clf = np.array([[latest_feat[col] for col in FEATURE_COLUMNS]])
                    clf_prob = float(self.classifier.predict_proba(X_clf)[0])

                _, tier = self._compute_breach_prob_and_tier(p10_delay, delay, p90_delay, sla_allowance, clf_prob)
            else:
                delay = round(float(r["total_delay_hours"]), 2)
                _, tier = self._compute_breach_prob_and_tier(delay, delay, delay, sla_allowance, 1.0 if r["sla_breached"] else 0.0)
                if r["status"] == "COMPLETED" and not r["sla_breached"] and delay <= 0.05:
                    tier = "NO RISK"

            item = {
                "shipment_id": s_id,
                "carrier_id": str(r["carrier_id"]),
                "route_id": str(r["route_id"]),
                "origin_node": str(r["origin_node"]),
                "destination_node": str(r["destination_node"]),
                "status": str(r["status"]),
                "scheduled_departure_ts": to_iso8601(r["scheduled_departure_ts"]),
                "scheduled_arrival_ts": to_iso8601(r["scheduled_arrival_ts"]),
                "total_scheduled_duration_hours": round(float(r["total_scheduled_duration_hours"]), 2),
                "total_actual_duration_hours": round(float(r["total_actual_duration_hours"]), 2),
                "total_delay_hours": delay,
                "sla_target_hours": round(float(r["sla_target_hours"]), 2),
                "sla_breached": bool(r["sla_breached"]),
                "risk_tier": tier,
                "current_stage_sequence": current_stage_seq,
                "total_stages": max_stage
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
        print(f"Loaded {total_shipments} shipments and {total_stages} stages into fast in-memory cache.")

    def initialize(self) -> None:
        if self._is_initialized:
            return

        models_dir = Path(settings.models_dir)
        cascade_path = models_dir / "cascade_model.joblib"
        classifier_path = models_dir / "classifier.joblib"
        explainer_path = models_dir / "explainer.joblib"

        if cascade_path.exists() and classifier_path.exists():
            print(f"Loading pre-trained CascadeETA ML artifacts from {models_dir}...")
            self.cascade_model = joblib.load(cascade_path)
            CascadeETAMLService._tail_calibrator = getattr(self.cascade_model, "calibrated_tail", None)
            self.classifier = joblib.load(classifier_path)
            if explainer_path.exists():
                try:
                    self.explainer = joblib.load(explainer_path)
                except Exception:
                    self.explainer = StageCascadeTreeShapExplainer(self.cascade_model)
            else:
                self.explainer = StageCascadeTreeShapExplainer(self.cascade_model)
            self._load_in_memory_cache()
            self._is_initialized = True
            print("Pre-trained CascadeETA ML artifacts and in-memory cache loaded in <100ms.")
            return

        print("No serialized model artifacts found. Training models in-memory and persisting to disk...")
        full_df = self.feature_extractor.build_dataset_matrix()
        train_df, _, _ = create_out_of_time_split(full_df, train_ratio=0.80)

        # Train cascade dynamically
        self.cascade_model = ChainedStageCascadeRegressor()
        self.cascade_model.fit(train_df)

        # Train classifier
        self.classifier = CalibratedSLABreachClassifier()
        self.classifier.fit(train_df)

        # Train explainer
        self.explainer = StageCascadeTreeShapExplainer(self.cascade_model)

        # Persist to disk
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.cascade_model, cascade_path)
        joblib.dump(self.classifier, classifier_path)
        try:
            joblib.dump(self.explainer, explainer_path)
        except Exception:
            pass

        self._load_in_memory_cache()
        self._is_initialized = True
        print("CascadeETA ML Service initialization complete and artifacts persisted.")

    def get_health_telemetry(self) -> Dict[str, Any]:
        if not self._counts:
            self._load_in_memory_cache()

        brier_score = None
        model_horizon_mae = {}
        metrics_file = Path(settings.benchmark_metrics_path)
        if metrics_file.exists():
            try:
                with open(metrics_file, "r") as f:
                    metrics_data = json.load(f)
                brier_score = metrics_data.get("overall_sla_breach_classifier", {}).get("brier_score")
                horizons = metrics_data.get("horizons", {})
                for h_key, h_val in horizons.items():
                    c_mae = h_val.get("chained_stage_cascade", {}).get("mae")
                    if c_mae is not None:
                        model_horizon_mae[h_key] = c_mae
            except Exception:
                pass

        return {
            "status": "ONLINE",
            "engine": "ChainedStageCascadeLightGBM",
            "total_shipments": self._counts.get("total_shipments", 0),
            "total_stages": self._counts.get("total_stages", 0),
            "stages_per_journey": self._counts.get("stages_per_journey", 0),
            "in_transit_count": self._counts.get("in_transit_count", 0),
            "completed_count": self._counts.get("completed_count", 0),
            "brier_score": brier_score,
            "model_horizon_mae": model_horizon_mae
        }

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

    def get_shipment_cascade(self, shipment_id: str, inspection_stage: Optional[int] = None) -> Optional[Dict[str, Any]]:
        raw_data = self._get_raw_shipment_and_stages(shipment_id)
        if not raw_data:
            return None
        shipment, stages = raw_data

        max_horizon = max(1, len(stages) - 1)
        if inspection_stage is None:
            inspection_stage = min(int(shipment.get("current_stage_sequence", 2)), max_horizon)
        else:
            inspection_stage = max(1, min(max_horizon, int(inspection_stage)))

        completed_stages = stages[:inspection_stage]
        stage_schedules = {int(st["stage_sequence"]): float(st["scheduled_duration_hours"]) for st in stages}

        # Rollout cascade for downstream stages using unified stages_meta
        rollout = self.cascade_model.rollout_cascade(
            feature_extractor=self.feature_extractor,
            shipment=shipment,
            completed_stages=completed_stages,
            inspection_stage=inspection_stage,
            stage_schedules=stage_schedules,
            stages_meta=stages,
            congestion_mult=1.0,
            dwell_offset_hrs=0.0,
            speed_mult=1.0
        )

        # Merge completed actual stages with predicted stages
        stage_details = []
        for s in completed_stages:
            stage_details.append({
                "stage_id": str(s["stage_id"]),
                "stage_sequence": int(s["stage_sequence"]),
                "stage_name": str(s["stage_name"]),
                "stage_type": str(s["stage_type"]),
                "from_node": str(s["from_node"]),
                "to_node": str(s["to_node"]),
                "scheduled_start_ts": to_iso8601(s["scheduled_start_ts"]),
                "scheduled_end_ts": to_iso8601(s["scheduled_end_ts"]),
                "actual_start_ts": to_iso8601(s["actual_start_ts"]),
                "actual_end_ts": to_iso8601(s["actual_end_ts"]),
                "scheduled_duration_hours": round(float(s["scheduled_duration_hours"]), 2),
                "actual_duration_hours": round(float(s["actual_duration_hours"]), 2),
                "duration_residual_hours": round(float(s["duration_residual_hours"]), 2),
                "accumulated_delay_hours": round(float(s["accumulated_delay_hours"]), 2),
                "delay_velocity_hours": round(float(s["delay_velocity_hours"]), 2),
                "alpha_k": round(float(s["alpha_k"]), 2),
                "is_imputed_flag": bool(s["is_imputed_flag"]),
                "status": "CURRENT" if s["stage_sequence"] == inspection_stage else "COMPLETED",
                "predicted_residual_p10": None,
                "predicted_residual_p50": None,
                "predicted_residual_p90": None
            })

        for r_s in rollout:
            k_seq = int(r_s["stage_sequence"])
            orig_stage = next((st for st in stages if int(st["stage_sequence"]) == k_seq), None)
            orig_sched_start = orig_stage["scheduled_start_ts"] if orig_stage else r_s["projected_start_ts"]
            orig_sched_end = orig_stage["scheduled_end_ts"] if orig_stage else r_s["projected_end_ts"]

            stage_details.append({
                "stage_id": f"{shipment_id}_PRED_STAGE_{r_s['stage_sequence']}",
                "stage_sequence": k_seq,
                "stage_name": str(r_s["stage_name"]),
                "stage_type": str(r_s["stage_type"]),
                "from_node": str(r_s["from_node"]),
                "to_node": str(r_s["to_node"]),
                "scheduled_start_ts": to_iso8601(orig_sched_start),
                "scheduled_end_ts": to_iso8601(orig_sched_end),
                "actual_start_ts": to_iso8601(r_s["projected_start_ts"]),
                "actual_end_ts": to_iso8601(r_s["projected_end_ts"]),
                "scheduled_duration_hours": round(float(r_s["scheduled_duration_hours"]), 2),
                "actual_duration_hours": round(float(r_s["actual_duration_hours"]), 2),
                "duration_residual_hours": round(float(r_s["duration_residual_hours"]), 2),
                "accumulated_delay_hours": round(float(r_s["accumulated_delay_hours"]), 2),
                "delay_velocity_hours": round(float(r_s["delay_velocity_hours"]), 2),
                "alpha_k": round(float(r_s["alpha_k"]), 2),
                "is_imputed_flag": False,
                "status": "PREDICTED",
                "predicted_residual_p10": round(float(r_s["predicted_residual_p10"]), 2),
                "predicted_residual_p50": round(float(r_s["predicted_residual_p50"]), 2),
                "predicted_residual_p90": round(float(r_s["predicted_residual_p90"]), 2)
            })

        # Calculate final ETA quantiles and accumulated delay distributions
        last_pred = rollout[-1] if rollout else None
        if last_pred:
            final_end_ts = to_datetime(last_pred["projected_end_ts"])
            p50_total_delay = float(last_pred["accumulated_delay_hours"])
            p10_offset, p90_offset = self.cascade_model.total_interval_offsets(rollout, inspection_stage)
            p10_ts = final_end_ts + datetime.timedelta(hours=p10_offset)
            p90_ts = final_end_ts + datetime.timedelta(hours=p90_offset)
            p10_total_delay = p50_total_delay + p10_offset
            p90_total_delay = p50_total_delay + p90_offset
        else:
            final_end_ts = to_datetime(shipment["actual_arrival_ts"])
            p10_ts = final_end_ts - datetime.timedelta(hours=0.5)
            p90_ts = final_end_ts + datetime.timedelta(hours=1.0)
            p50_total_delay = float(shipment["total_delay_hours"])
            p10_total_delay = p50_total_delay - 0.5
            p90_total_delay = p50_total_delay + 1.0

        # Predict SLA breach probability via calibrated classifier at inspection horizon
        clf_stage_seq = inspection_stage + 1 if inspection_stage < len(stages) else len(stages)
        target_sched_dur = float(stages[clf_stage_seq - 1]["scheduled_duration_hours"])
        latest_feat = self.feature_extractor.extract_features_for_stage(
            shipment=shipment,
            completed_stages=completed_stages,
            target_stage_seq=clf_stage_seq,
            projected_start_ts=to_datetime(completed_stages[-1]["actual_end_ts"]) if completed_stages else datetime.datetime.now(),
            target_stage_sched_duration=target_sched_dur,
            stage_type=stages[clf_stage_seq - 1].get("stage_type")
        )
        X_clf = np.array([[latest_feat[col] for col in FEATURE_COLUMNS]])
        clf_prob = float(self.classifier.predict_proba(X_clf)[0])

        sla_allowance = max(0.5, float(shipment["sla_target_hours"]) - float(shipment["total_scheduled_duration_hours"]))
        breach_prob, tier = self._compute_breach_prob_and_tier(
            p10_total_delay, p50_total_delay, p90_total_delay, sla_allowance, clf_prob
        )

        summary = {
            "shipment_id": str(shipment["shipment_id"]),
            "carrier_id": str(shipment["carrier_id"]),
            "route_id": str(shipment["route_id"]),
            "origin_node": str(shipment["origin_node"]),
            "destination_node": str(shipment["destination_node"]),
            "status": str(shipment["status"]),
            "scheduled_departure_ts": to_iso8601(shipment["scheduled_departure_ts"]),
            "scheduled_arrival_ts": to_iso8601(shipment["scheduled_arrival_ts"]),
            "total_scheduled_duration_hours": round(float(shipment["total_scheduled_duration_hours"]), 2),
            "total_actual_duration_hours": round(float(shipment["total_actual_duration_hours"]), 2),
            "total_delay_hours": round(float(shipment["total_delay_hours"]), 2),
            "sla_target_hours": round(float(shipment["sla_target_hours"]), 2),
            "sla_breached": bool(shipment["sla_breached"]),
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
                        shap.get("customs_cutoff_hours", 0.0),
                        shap.get("route_resistance_hours", 0.0)
                    ])
                finally:
                    write_conn.close()
        except Exception as exc:
            print(f"WARN: simulation audit log write failed for {shipment_id}: {exc}")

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

        max_horizon = max(1, len(stages) - 1)
        if inspection_stage is None:
            inspection_stage = min(int(shipment.get("current_stage_sequence", 2)), max_horizon)
        else:
            inspection_stage = max(1, min(max_horizon, int(inspection_stage)))

        baseline_cascade = self.get_shipment_cascade(shipment_id, inspection_stage=inspection_stage)
        if not baseline_cascade:
            return None

        completed_stages = stages[:inspection_stage]
        stage_schedules = {int(st["stage_sequence"]): float(st["scheduled_duration_hours"]) for st in stages}

        sim_rollout = self.cascade_model.rollout_cascade(
            feature_extractor=self.feature_extractor,
            shipment=shipment,
            completed_stages=completed_stages,
            inspection_stage=inspection_stage,
            stage_schedules=stage_schedules,
            stages_meta=stages,
            congestion_mult=congestion_mult,
            dwell_offset_hrs=dwell_offset_hrs,
            speed_mult=speed_mult
        )

        sim_stages = []
        for s in completed_stages:
            sim_stages.append({
                "stage_id": str(s["stage_id"]),
                "stage_sequence": int(s["stage_sequence"]),
                "stage_name": str(s["stage_name"]),
                "stage_type": str(s["stage_type"]),
                "from_node": str(s["from_node"]),
                "to_node": str(s["to_node"]),
                "scheduled_start_ts": to_iso8601(s["scheduled_start_ts"]),
                "scheduled_end_ts": to_iso8601(s["scheduled_end_ts"]),
                "actual_start_ts": to_iso8601(s["actual_start_ts"]),
                "actual_end_ts": to_iso8601(s["actual_end_ts"]),
                "scheduled_duration_hours": round(float(s["scheduled_duration_hours"]), 2),
                "actual_duration_hours": round(float(s["actual_duration_hours"]), 2),
                "duration_residual_hours": round(float(s["duration_residual_hours"]), 2),
                "accumulated_delay_hours": round(float(s["accumulated_delay_hours"]), 2),
                "delay_velocity_hours": round(float(s["delay_velocity_hours"]), 2),
                "alpha_k": round(float(s["alpha_k"]), 2),
                "is_imputed_flag": bool(s["is_imputed_flag"]),
                "status": "CURRENT" if s["stage_sequence"] == inspection_stage else "COMPLETED",
                "predicted_residual_p10": None,
                "predicted_residual_p50": None,
                "predicted_residual_p90": None
            })

        for r_s in sim_rollout:
            k_seq = int(r_s["stage_sequence"])
            orig_stage = next((st for st in stages if int(st["stage_sequence"]) == k_seq), None)
            orig_sched_start = orig_stage["scheduled_start_ts"] if orig_stage else r_s["projected_start_ts"]
            orig_sched_end = orig_stage["scheduled_end_ts"] if orig_stage else r_s["projected_end_ts"]

            sim_stages.append({
                "stage_id": str(r_s.get("stage_id", f"{shipment_id}_SIM_STAGE_{r_s['stage_sequence']}")),
                "stage_sequence": k_seq,
                "stage_name": str(r_s["stage_name"]),
                "stage_type": str(r_s["stage_type"]),
                "from_node": str(r_s["from_node"]),
                "to_node": str(r_s["to_node"]),
                "scheduled_start_ts": to_iso8601(orig_sched_start),
                "scheduled_end_ts": to_iso8601(orig_sched_end),
                "actual_start_ts": to_iso8601(r_s["projected_start_ts"]),
                "actual_end_ts": to_iso8601(r_s["projected_end_ts"]),
                "scheduled_duration_hours": round(float(r_s["scheduled_duration_hours"]), 2),
                "actual_duration_hours": round(float(r_s["actual_duration_hours"]), 2),
                "duration_residual_hours": round(float(r_s["duration_residual_hours"]), 2),
                "accumulated_delay_hours": round(float(r_s["accumulated_delay_hours"]), 2),
                "delay_velocity_hours": round(float(r_s["delay_velocity_hours"]), 2),
                "alpha_k": round(float(r_s["alpha_k"]), 2),
                "is_imputed_flag": False,
                "status": "PREDICTED",
                "predicted_residual_p10": round(float(r_s["predicted_residual_p10"]), 2),
                "predicted_residual_p50": round(float(r_s["predicted_residual_p50"]), 2),
                "predicted_residual_p90": round(float(r_s["predicted_residual_p90"]), 2)
            })

        last_sim = sim_rollout[-1] if sim_rollout else None
        if last_sim:
            sim_final_end = to_datetime(last_sim["projected_end_ts"])
            sim_p50_total_delay = float(last_sim["accumulated_delay_hours"])
            sim_p10_offset, sim_p90_offset = self.cascade_model.total_interval_offsets(sim_rollout, inspection_stage)
            sim_p10_ts = sim_final_end + datetime.timedelta(hours=sim_p10_offset)
            sim_p90_ts = sim_final_end + datetime.timedelta(hours=sim_p90_offset)
            sim_p10_total_delay = sim_p50_total_delay + sim_p10_offset
            sim_p90_total_delay = sim_p50_total_delay + sim_p90_offset
        else:
            sim_final_end = to_datetime(shipment["actual_arrival_ts"])
            sim_p10_ts = sim_final_end
            sim_p90_ts = sim_final_end
            sim_p50_total_delay = float(shipment["total_delay_hours"])
            sim_p10_total_delay = sim_p50_total_delay
            sim_p90_total_delay = sim_p50_total_delay

        # Dynamic classifier evaluation for simulated condition
        eval_stage_seq = inspection_stage + 1 if inspection_stage < len(stages) else len(stages)
        eval_sched_dur = float(stages[eval_stage_seq - 1]["scheduled_duration_hours"])
        eval_stage_type = str(stages[eval_stage_seq - 1].get("stage_type", "TRANSIT")).upper()
        sim_eval_start_ts = to_datetime(completed_stages[-1]["actual_end_ts"]) if completed_stages else to_datetime(shipment["scheduled_departure_ts"])

        sim_clf_feat = self.feature_extractor.extract_features_for_stage(
            shipment=shipment,
            completed_stages=completed_stages,
            target_stage_seq=eval_stage_seq,
            projected_start_ts=sim_eval_start_ts,
            target_stage_sched_duration=eval_sched_dur,
            stage_type=eval_stage_type
        )
        if abs(congestion_mult - 1.0) > 1e-4:
            sim_clf_feat["node_arrival_density_24h"] *= congestion_mult
            sim_clf_feat["queue_utilization_ratio"] = min(0.95, sim_clf_feat["queue_utilization_ratio"] * congestion_mult)
            sim_clf_feat["congestion_x_baseline_dwell"] = sim_clf_feat["node_arrival_density_24h"] * eval_sched_dur

        if eval_stage_type == "TRANSIT" and abs(speed_mult - 1.0) > 1e-4:
            sim_clf_feat["corridor_detour_index"] = max(0.5, sim_clf_feat["corridor_detour_index"] * (1.0 / max(0.25, speed_mult)))
            sim_clf_feat["delay_velocity"] = sim_clf_feat["delay_velocity"] / max(0.25, speed_mult)

        if eval_stage_type == "DWELL" and abs(dwell_offset_hrs) > 1e-4:
            sim_clf_feat["upstream_dwell_zscore"] += dwell_offset_hrs / max(0.5, eval_sched_dur)
            sim_clf_feat["congestion_x_baseline_dwell"] = sim_clf_feat["node_arrival_density_24h"] * max(0.5, eval_sched_dur + dwell_offset_hrs)
            sim_clf_feat["hours_until_next_cutoff"] = max(0.0, sim_clf_feat["hours_until_next_cutoff"] - max(0.0, dwell_offset_hrs))

        sla_allowance = max(0.5, float(shipment["sla_target_hours"]) - float(shipment["total_scheduled_duration_hours"]))

        if abs(speed_mult - 1.0) > 1e-4 or abs(dwell_offset_hrs) > 1e-4 or abs(congestion_mult - 1.0) > 1e-4:
            slack_adj = sim_p50_total_delay / max(1.0, float(shipment.get("total_scheduled_duration_hours", 20.0)))
            sim_clf_feat["remaining_schedule_slack_ratio"] = max(-1.0, min(1.0, sim_clf_feat["remaining_schedule_slack_ratio"] - slack_adj))
            sim_clf_feat["delay_to_sla_ratio"] = float(sim_p50_total_delay / max(0.5, sla_allowance))

        X_sim_clf = np.array([[sim_clf_feat[col] for col in FEATURE_COLUMNS]])
        sim_clf_prob = float(self.classifier.predict_proba(X_sim_clf)[0])

        is_neutral = abs(congestion_mult - 1.0) < 1e-4 and abs(dwell_offset_hrs) < 1e-4 and abs(speed_mult - 1.0) < 1e-4

        if is_neutral:
            sim_breach_prob = baseline_cascade["sla_breach_probability"]
            sim_risk_tier = baseline_cascade.get("risk_tier", "LOW")
            sim_p50_total_delay = baseline_cascade["p50_total_delay_hours"]
            delta_delay = 0.0
            delta_breach = 0.0
        else:
            sim_breach_prob, sim_risk_tier = self._compute_breach_prob_and_tier(
                sim_p10_total_delay, sim_p50_total_delay, sim_p90_total_delay, sla_allowance, sim_clf_prob
            )
            delta_delay = round(sim_p50_total_delay - baseline_cascade["p50_total_delay_hours"], 2)
            delta_breach = round(sim_breach_prob - baseline_cascade["sla_breach_probability"], 3)

        # Compute simulated TreeSHAP explanation for active inspection stage / target stage
        simulated_shap = None
        target_shap_seq = target_stage_seq or (inspection_stage + 1 if inspection_stage < len(stages) else len(stages))
        shap_completed = [s for s in sim_stages if s["stage_sequence"] < target_shap_seq]
        shap_target_stage = next((s for s in sim_stages if s["stage_sequence"] == target_shap_seq), None)
        if shap_target_stage:
            shap_proj_start = to_datetime(shap_completed[-1]["actual_end_ts"]) if shap_completed else to_datetime(shap_target_stage["scheduled_start_ts"])
            target_stage_type = str(shap_target_stage.get("stage_type", "TRANSIT")).upper()
            target_sched_dur = float(shap_target_stage["scheduled_duration_hours"])

            shap_feat = self.feature_extractor.extract_features_for_stage(
                shipment=shipment,
                completed_stages=shap_completed,
                target_stage_seq=target_shap_seq,
                projected_start_ts=shap_proj_start,
                target_stage_sched_duration=target_sched_dur,
                stage_type=target_stage_type
            )
            if abs(congestion_mult - 1.0) > 1e-4:
                shap_feat["node_arrival_density_24h"] *= congestion_mult
                shap_feat["queue_utilization_ratio"] = min(0.95, shap_feat["queue_utilization_ratio"] * congestion_mult)
                shap_feat["congestion_x_baseline_dwell"] = shap_feat["node_arrival_density_24h"] * target_sched_dur

            if target_stage_type == "TRANSIT" and abs(speed_mult - 1.0) > 1e-4:
                shap_feat["corridor_detour_index"] = max(0.5, shap_feat["corridor_detour_index"] * (1.0 / max(0.25, speed_mult)))
                shap_feat["delay_velocity"] = shap_feat["delay_velocity"] / max(0.25, speed_mult)

            if target_stage_type == "DWELL" and abs(dwell_offset_hrs) > 1e-4:
                shap_feat["upstream_dwell_zscore"] += dwell_offset_hrs / max(0.5, target_sched_dur)
                shap_feat["congestion_x_baseline_dwell"] = shap_feat["node_arrival_density_24h"] * max(0.5, target_sched_dur + dwell_offset_hrs)
                shap_feat["hours_until_next_cutoff"] = max(0.0, shap_feat["hours_until_next_cutoff"] - max(0.0, dwell_offset_hrs))

            if abs(speed_mult - 1.0) > 1e-4 or abs(dwell_offset_hrs) > 1e-4:
                slack_adj = sim_p50_total_delay / max(1.0, float(shipment.get("total_scheduled_duration_hours", 20.0)))
                shap_feat["remaining_schedule_slack_ratio"] = max(-1.0, min(1.0, shap_feat["remaining_schedule_slack_ratio"] - slack_adj))

            X_shap = np.array([[shap_feat[col] for col in FEATURE_COLUMNS]])
            try:
                raw_exp = self.explainer.explain_stage_prediction(target_shap_seq, X_shap)
                
                # Direct physical kinematic overlay to match sim_stages card residual shock
                phys_overlay = 0.0
                if target_stage_type == "TRANSIT" and abs(speed_mult - 1.0) > 1e-4:
                    base_res = raw_exp["predicted_residual_hours"]
                    phys_overlay = ((base_res + target_sched_dur) / max(0.1, speed_mult) - target_sched_dur) - base_res
                elif target_stage_type == "DWELL" and abs(dwell_offset_hrs) > 1e-4:
                    phys_overlay = dwell_offset_hrs

                pred_res_total = round(raw_exp["predicted_residual_hours"] + phys_overlay, 3)
                hub_cong = raw_exp["bucketed_attributions"]["hub_congestion_hours"]
                route_res = raw_exp["bucketed_attributions"]["route_resistance_hours"]
                if target_stage_type == "DWELL" and abs(dwell_offset_hrs) > 1e-4:
                    hub_cong = round(hub_cong + phys_overlay, 3)
                elif target_stage_type == "TRANSIT" and abs(speed_mult - 1.0) > 1e-4:
                    route_res = round(route_res + phys_overlay, 3)

                top_feats = [
                    {"feature_name": name, "shap_value_hours": round(float(val), 3)}
                    for name, val in raw_exp["top_features"]
                ]
                simulated_shap = {
                    "shipment_id": shipment_id,
                    "stage_sequence": target_shap_seq,
                    "base_value_hours": raw_exp["base_value_hours"],
                    "predicted_residual_hours": pred_res_total,
                    "upstream_inherited_delay_hours": raw_exp["bucketed_attributions"]["upstream_inherited_delay_hours"],
                    "hub_congestion_hours": hub_cong,
                    "customs_cutoff_hours": raw_exp["bucketed_attributions"]["customs_cutoff_hours"],
                    "route_resistance_hours": route_res,
                    "top_features": top_feats
                }
            except Exception as e:
                print(f"Notice: Simulated TreeSHAP calculation bypassed: {e}")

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
            "simulated_shap_explanation": simulated_shap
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
        if inspection_stage is not None:
            inspection_stage = max(1, min(max(1, max_stage - 1), int(inspection_stage)))

        target_stage = next((s for s in stages if s["stage_sequence"] == stage_seq), None)
        if not target_stage:
            return None

        if inspection_stage is not None and stage_seq > inspection_stage:
            completed_stages = stages[:inspection_stage]
            stage_schedules = {int(st["stage_sequence"]): float(st["scheduled_duration_hours"]) for st in stages}
            rollout = self.cascade_model.rollout_cascade(
                feature_extractor=self.feature_extractor,
                shipment=shipment,
                completed_stages=completed_stages,
                inspection_stage=inspection_stage,
                stage_schedules=stage_schedules,
                stages_meta=stages,
                congestion_mult=1.0,
                dwell_offset_hrs=0.0,
                speed_mult=1.0
            )
            rollout_completed = [s for s in stages[:inspection_stage]]
            for r_s in rollout:
                if r_s["stage_sequence"] < stage_seq:
                    rollout_completed.append({
                        "stage_id": f"{shipment_id}_PRED_{r_s['stage_sequence']}",
                        "stage_sequence": r_s["stage_sequence"],
                        "actual_start_ts": r_s["projected_start_ts"],
                        "actual_end_ts": r_s["projected_end_ts"],
                        "scheduled_duration_hours": r_s["scheduled_duration_hours"],
                        "actual_duration_hours": r_s["actual_duration_hours"],
                        "duration_residual_hours": r_s["duration_residual_hours"],
                        "accumulated_delay_hours": r_s["accumulated_delay_hours"],
                        "delay_velocity_hours": r_s["delay_velocity_hours"],
                        "alpha_k": r_s["alpha_k"],
                        "from_node": r_s["from_node"],
                        "to_node": r_s["to_node"],
                        "stage_type": r_s["stage_type"]
                    })
            proj_start = to_datetime(rollout_completed[-1]["actual_end_ts"]) if rollout_completed else to_datetime(target_stage["scheduled_start_ts"])
            feat = self.feature_extractor.extract_features_for_stage(
                shipment=shipment,
                completed_stages=rollout_completed,
                target_stage_seq=stage_seq,
                projected_start_ts=proj_start,
                target_stage_sched_duration=float(target_stage["scheduled_duration_hours"]),
                stage_type=target_stage.get("stage_type")
            )
        else:
            completed = [s for s in stages if s["stage_sequence"] < stage_seq]
            proj_start = to_datetime(completed[-1]["actual_end_ts"]) if completed else to_datetime(target_stage["scheduled_start_ts"])
            feat = self.feature_extractor.extract_features_for_stage(
                shipment=shipment,
                completed_stages=completed,
                target_stage_seq=stage_seq,
                projected_start_ts=proj_start,
                target_stage_sched_duration=float(target_stage["scheduled_duration_hours"]),
                stage_type=target_stage.get("stage_type")
            )

        X = np.array([[feat[col] for col in FEATURE_COLUMNS]])
        raw_explanation = self.explainer.explain_stage_prediction(stage_seq, X)

        top_feats = [
            {"feature_name": name, "shap_value_hours": round(float(val), 3)}
            for name, val in raw_explanation["top_features"]
        ]

        is_completed = (
            stage_seq <= inspection_stage
            if inspection_stage is not None
            else (target_stage.get("actual_end_ts") is not None)
        )
        realized_residual = (
            round(float(target_stage["duration_residual_hours"]), 2)
            if is_completed and target_stage.get("duration_residual_hours") is not None
            else None
        )

        return {
            "shipment_id": shipment_id,
            "stage_sequence": stage_seq,
            "base_value_hours": raw_explanation["base_value_hours"],
            "predicted_residual_hours": raw_explanation["predicted_residual_hours"],
            "realized_residual_hours": realized_residual,
            "upstream_inherited_delay_hours": raw_explanation["bucketed_attributions"]["upstream_inherited_delay_hours"],
            "hub_congestion_hours": raw_explanation["bucketed_attributions"]["hub_congestion_hours"],
            "customs_cutoff_hours": raw_explanation["bucketed_attributions"]["customs_cutoff_hours"],
            "route_resistance_hours": raw_explanation["bucketed_attributions"]["route_resistance_hours"],
            "top_features": top_feats
        }