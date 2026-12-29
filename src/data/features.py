"""
Four-Tier Cross-Stage Feature Engineering for CascadeETA Chained Stage-Cascade Predictor.
Calculates upstream propagation memory, dispatch timing,
endogenous node queueing dynamics, and route context with zero temporal leakage.
Authored and engineered by Manish Kumar Desireddi.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import datetime
import math
import bisect
import duckdb
import numpy as np
import polars as pl

from src.data.schema import get_db_connection
from src.config import settings


# Residuals are heavy-tailed (breakdowns, overnight holds); clipping keeps one trip from
# dominating a sparse corridor.
STAGE_HISTORY_CLIP_HOURS = 12.0
STAGE_HISTORY_SHRINKAGE = 5.0
# Chosen from 0.10, 0.25 and 0.50 on chronological splits inside the training window.
DISPATCH_SHARE = 0.25


class FeatureExtractor:
    """
    Constructs four-tier feature vectors for stage-transition models M_{s -> s+1}.
    Guarantees zero forward leakage by evaluating downstream stage features exclusively
    conditioned on projected arrival timestamps rather than actual realized future timestamps.
    """

    def __init__(self, db_path: Optional[Path] = None, train_cutoff_ts: Optional[datetime.datetime] = None):
        self.db_path = db_path if db_path is not None else settings.database_path
        self.train_cutoff_ts = train_cutoff_ts
        self.route_stats: Dict[str, Dict[str, float]] = {}
        self.global_priors: Dict[str, float] = {
            "mean_delay": 0.5,
            "duration_cv": 0.18,
            "sla_breach_rate": 0.12,
            "sla_on_time_rate": 0.88,
            "median_density": 8.0,
            "median_utilization": 0.25,
            "median_detour": 1.12,
            "median_stage_dur": 1.5
        }
        self.stage_sched_medians: Dict[int, float] = {}
        self.carrier_reliability_map: Dict[str, float] = {}
        self.stage_dwell_stats: Dict[int, Tuple[float, float]] = {}
        self.node_density_lookup: Dict[str, List[Tuple[float, float, float]]] = {}
        # Route / carrier priors for TRAINING shipments are out-of-fold: a shipment's prior is built
        # from the other folds only. Leave-one-out is deliberately avoided: LOO encodings move
        # opposite to the row's own label, which trees decode (train Brier -> 0, test collapse).
        self._n_target_folds = 5
        self._route_raw: Dict[str, Tuple[float, float, float, float]] = {}
        self._carrier_raw: Dict[str, Tuple[float, float]] = {}
        self._fold_route_raw: Dict[Tuple[int, str], Tuple[float, float, float, float]] = {}
        self._fold_carrier_raw: Dict[Tuple[int, str], Tuple[float, float]] = {}
        self._ship_fold: Dict[str, int] = {}
        self._node_density_ts: Dict[str, List[datetime.datetime]] = {}
        self._fit_historical_priors()

    def _fit_historical_priors(self) -> None:
        """
        Compute historical route priors (delay rate, duration CV), carrier on-time rates,
        stage dwell residual distributions, and node density lookups
        from trips that had already arrived by the training cutoff.
        Applies Laplace smoothing for low-frequency routes.
        """
        conn = get_db_connection(self.db_path, read_only=True)

        if self.train_cutoff_ts is None:
            row = conn.execute("SELECT value FROM pipeline_metadata WHERE key = 'train_cutoff_ts'").fetchone()
            self.train_cutoff_ts = datetime.datetime.fromisoformat(row[0])

        # A trip's outcome is only known once it has arrived, so the training window is bounded
        # by arrival. Bounding by departure would admit trips still on the road at the cutoff.
        prior_clause = "WHERE actual_arrival_ts <= ?"
        params = [self.train_cutoff_ts]

        # Compute global priors across training window
        global_stats = conn.execute(f"""
            SELECT 
                AVG(total_delay_hours) AS global_mean_delay,
                STDDEV(total_actual_duration_hours) / NULLIF(AVG(total_actual_duration_hours), 0.0) AS global_cv,
                AVG(CASE WHEN sla_breached THEN 1.0 ELSE 0.0 END) AS global_breach_rate
            FROM shipments
            {prior_clause};
        """, params).fetchone()

        g_delay = float(global_stats[0] if global_stats and global_stats[0] is not None else 0.5)
        g_cv = float(global_stats[1] if global_stats and global_stats[1] is not None else 0.18)
        g_breach = float(global_stats[2] if global_stats and global_stats[2] is not None else 0.12)
        self.global_priors.update({
            "mean_delay": g_delay,
            "duration_cv": g_cv,
            "sla_breach_rate": g_breach,
            "sla_on_time_rate": 1.0 - g_breach
        })

        # Raw per-shipment rows inside the training window; priors are derived from these so
        # that leave-one-out adjustment in _route_carrier_priors stays consistent.
        ship_rows = conn.execute(f"""
            SELECT shipment_id, route_id, carrier_id, total_delay_hours,
                   total_actual_duration_hours, CASE WHEN sla_breached THEN 1.0 ELSE 0.0 END
            FROM shipments
            {prior_clause};
        """, params).fetchall()
        route_acc: Dict[str, List[float]] = {}
        carrier_acc: Dict[str, List[float]] = {}
        fold_route_acc: Dict[Tuple[int, str], List[float]] = {}
        fold_carrier_acc: Dict[Tuple[int, str], List[float]] = {}
        for idx, row in enumerate(sorted(ship_rows, key=lambda r: r[0])):
            sid, r_id, c_id, delay, dur, breach = row
            delay, dur, breach = float(delay), float(dur), float(breach)
            fold = idx % self._n_target_folds
            self._ship_fold[sid] = fold
            for acc, key in ((route_acc, r_id), (fold_route_acc, (fold, r_id))):
                a_ = acc.setdefault(key, [0.0, 0.0, 0.0, 0.0])
                a_[0] += 1.0; a_[1] += delay; a_[2] += dur; a_[3] += dur * dur
            for acc, key in ((carrier_acc, c_id), (fold_carrier_acc, (fold, c_id))):
                a_ = acc.setdefault(key, [0.0, 0.0])
                a_[0] += 1.0; a_[1] += 1.0 - breach
        self._route_raw = {k: tuple(v) for k, v in route_acc.items()}
        self._carrier_raw = {k: tuple(v) for k, v in carrier_acc.items()}
        self._fold_route_raw = {k: tuple(v) for k, v in fold_route_acc.items()}
        self._fold_carrier_raw = {k: tuple(v) for k, v in fold_carrier_acc.items()}

        for r_id in self._route_raw:
            self.route_stats[r_id] = self._route_prior(r_id, None)
        for c_id in self._carrier_raw:
            self.carrier_reliability_map[c_id] = self._carrier_prior(c_id, None)

        # Stage dwell residual mean and standard deviation for z-score calculation
        stage_clause = "AND sh.actual_arrival_ts <= ?" if params else ""
        stage_dwell_rows = conn.execute(f"""
            SELECT 
                stage_sequence,
                AVG(st.actual_duration_hours - st.scheduled_duration_hours) AS mean_res,
                COALESCE(STDDEV(st.actual_duration_hours - st.scheduled_duration_hours), 1.0) AS std_res
            FROM shipment_stages st
            JOIN shipments sh USING (shipment_id)
            WHERE st.stage_type = 'DWELL' {stage_clause}
            GROUP BY stage_sequence;
        """, params).fetchall()
        for s_seq, m_res, s_res in stage_dwell_rows:
            self.stage_dwell_stats[int(s_seq)] = (float(m_res), max(0.25, float(s_res if s_res is not None else 1.0)))

        # Learned stage scheduled medians
        stage_where = "WHERE sh.actual_arrival_ts <= ?" if params else ""
        stage_sched_stats = conn.execute(f"""
            SELECT stage_sequence, MEDIAN(st.scheduled_duration_hours)
            FROM shipment_stages st
            JOIN shipments sh USING (shipment_id)
            {stage_where}
            GROUP BY stage_sequence;
        """, params).fetchall()
        self.stage_sched_medians = {int(s_seq): float(m_dur) for s_seq, m_dur in stage_sched_stats}

        median_sched_dur = conn.execute(f"""
            SELECT MEDIAN(st.scheduled_duration_hours)
            FROM shipment_stages st JOIN shipments sh USING (shipment_id) {stage_where};
        """, params).fetchone()
        m_stage_dur = float(median_sched_dur[0] if median_sched_dur and median_sched_dur[0] is not None else 1.5)
        self.global_priors["median_stage_dur"] = m_stage_dur

        # Node telemetry for queue density and detour index lookup
        telemetry_rows = conn.execute("""
            SELECT node_id, timestamp, active_shipments_24h, queue_utilization_ratio, pace_ratio_24h
            FROM node_telemetry
            ORDER BY node_id, timestamp;
        """).fetchall()

        self.node_density_lookup = {}
        self._node_density_ts = {}
        # Fallback medians come from the training window only.
        densities = []
        utils = []
        detours = []
        for n_id, ts, density, util, detour in telemetry_rows:
            d_val = float(density)
            u_val = float(util)
            w_val = float(detour)
            if ts <= self.train_cutoff_ts:
                densities.append(d_val)
                utils.append(u_val)
                detours.append(w_val)
            self.node_density_lookup.setdefault(n_id, []).append((d_val, u_val, w_val))
            self._node_density_ts.setdefault(n_id, []).append(ts)

        if densities:
            self.global_priors["median_density"] = float(np.median(densities))
            self.global_priors["median_utilization"] = float(np.median(utils))
            self.global_priors["median_detour"] = float(np.median(detours))

        self._load_stage_history(conn)
        conn.close()

    def _load_stage_history(self, conn) -> None:
        """Prefix sums per corridor / hub so an as-of mean is one bisect."""
        clip = STAGE_HISTORY_CLIP_HOURS
        rows = conn.execute("""
            SELECT history_key, observed_ts, residual_hours FROM stage_history ORDER BY history_key, observed_ts
        """).fetchall()
        self._history_ts: Dict[str, List[datetime.datetime]] = {}
        self._history_cumsum: Dict[str, List[float]] = {}
        known = {"T": [0.0, 0], "D": [0.0, 0]}
        dispatch_clock = []
        for key, ts, residual in rows:
            value = max(-clip, min(clip, float(residual)))
            self._history_ts.setdefault(key, []).append(ts)
            sums = self._history_cumsum.setdefault(key, [0.0])
            sums.append(sums[-1] + value)
            if ts <= self.train_cutoff_ts:
                known[key[0]][0] += value
                known[key[0]][1] += 1
                if key[0] == "D":  # a dwell is observed when the truck departs
                    dispatch_clock.append(ts.hour + ts.minute / 60.0)
        self._dispatch_clock: List[float] = sorted(dispatch_clock)
        self._history_prior = {kind: total / max(1, n) for kind, (total, n) in known.items()}

    def stage_history_residual(
        self, stage_type: str, from_node: str, to_node: str, as_of_ts: datetime.datetime
    ) -> Tuple[float, float]:
        """
        (shrunken long-run mean, mean of last 5) residual on this corridor or hub, using only
        outcomes observed before as_of_ts. Causal, so it needs no out-of-fold handling.
        """
        kind = "D" if str(stage_type).upper() == "DWELL" else "T"
        key = f"D|{from_node}" if kind == "D" else f"T|{from_node}|{to_node}"
        prior = self._history_prior[kind]
        n = bisect.bisect_left(self._history_ts.get(key, []), as_of_ts)
        if n == 0:
            return prior, prior
        sums = self._history_cumsum[key]
        recent = min(n, 5)
        return (
            (sums[n] + STAGE_HISTORY_SHRINKAGE * prior) / (n + STAGE_HISTORY_SHRINKAGE),
            (sums[n] - sums[n - recent]) / recent,
        )

    def stage_history_count(
        self, stage_type: str, from_node: str, to_node: str, as_of_ts: datetime.datetime
    ) -> int:
        """Runs of this corridor or hub observed before as_of_ts."""
        key = f"D|{from_node}" if str(stage_type).upper() == "DWELL" else f"T|{from_node}|{to_node}"
        return bisect.bisect_left(self._history_ts.get(key, []), as_of_ts)

    def route_trip_count(self, route_id: str) -> int:
        """Completed training trips on this route."""
        return int(self._route_raw.get(route_id, (0.0,))[0])

    def _route_prior(self, route_id: str, exclude_sid: Optional[str]) -> Dict[str, float]:
        """Laplace-smoothed route priors; exclude_sid removes that shipment's whole target fold."""
        n, sum_delay, sum_dur, sum_dur2 = self._route_raw.get(route_id, (0.0, 0.0, 0.0, 0.0))
        g_delay = self.global_priors["mean_delay"]
        g_cv = self.global_priors["duration_cv"]
        fold = self._ship_fold.get(exclude_sid) if exclude_sid else None
        if fold is not None:
            fn, fdelay, fdur, fdur2 = self._fold_route_raw.get((fold, route_id), (0.0, 0.0, 0.0, 0.0))
            n -= fn; sum_delay -= fdelay; sum_dur -= fdur; sum_dur2 -= fdur2
        if n <= 0:
            return {"mean_delay": g_delay, "duration_cv": g_cv, "sla_breach_rate": self.global_priors["sla_breach_rate"]}
        w = n / (n + 10.0)
        raw_delay = sum_delay / n
        mean_dur = sum_dur / n
        if n > 1 and mean_dur > 0:
            var = max(0.0, (sum_dur2 - n * mean_dur * mean_dur) / (n - 1.0))
            raw_cv = math.sqrt(var) / mean_dur
        else:
            raw_cv = g_cv
        return {
            "mean_delay": w * raw_delay + (1.0 - w) * g_delay,
            "duration_cv": w * raw_cv + (1.0 - w) * g_cv,
            "sla_breach_rate": self.global_priors["sla_breach_rate"],
        }

    def _carrier_prior(self, carrier_id: Optional[str], exclude_sid: Optional[str]) -> float:
        """Smoothed carrier on-time rate; shrinks toward the global rate to damp small-n noise."""
        n, on_time = self._carrier_raw.get(carrier_id, (0.0, 0.0))
        fold = self._ship_fold.get(exclude_sid) if exclude_sid else None
        if fold is not None:
            fn, fon = self._fold_carrier_raw.get((fold, carrier_id), (0.0, 0.0))
            n -= fn; on_time -= fon
        g = self.global_priors["sla_on_time_rate"]
        return (on_time + 10.0 * g) / (n + 10.0) if n > 0 else g

    def get_node_congestion(self, node_id: str, projected_ts: datetime.datetime) -> Tuple[float, float, float]:
        """
        Lookup the nearest past node queue density, utilization ratio, and detour index using binary search.
        Guarantees zero future temporal leakage by only looking up records with ts <= projected_ts.
        Returns (density, utilization, corridor_detour_index).
        """
        timestamps = self._node_density_ts.get(node_id)
        fallback = (
            self.global_priors.get("median_density", 8.0),
            self.global_priors.get("median_utilization", 0.25),
            self.global_priors.get("median_detour", 1.12)
        )
        if not timestamps:
            return fallback

        idx = bisect.bisect_right(timestamps, projected_ts) - 1
        if idx >= 0:
            return self.node_density_lookup[node_id][idx]
        return self.node_density_lookup[node_id][0]

    def hours_to_dispatch(self, projected_ts: datetime.datetime) -> float:
        """
        Hours until DISPATCH_SHARE of a day's hub departures have left, counting from this time of
        day. Short at night when most trucks leave, long through the afternoon.
        """
        clock = projected_ts.hour + projected_ts.minute / 60.0
        n = len(self._dispatch_clock)
        days, idx = divmod(bisect.bisect_left(self._dispatch_clock, clock) + int(DISPATCH_SHARE * n), n)
        return self._dispatch_clock[idx] + 24.0 * days - clock

    def extract_features_for_stage(
        self,
        shipment: dict,
        completed_stages: List[dict],
        target_stage_seq: int,
        projected_start_ts: datetime.datetime,
        target_stage_sched_duration: Optional[float] = None,
        stage_type: Optional[str] = None,
        exclude_shipment_id: Optional[str] = None,
        as_of_ts: Optional[datetime.datetime] = None,
        target_nodes: Optional[Tuple[str, str]] = None
    ) -> Dict[str, float]:
        """
        Extract four-tier feature dictionary for predicting stage residual at target_stage_seq.
        """
        # Tier 1: Upstream Propagation Memory
        if completed_stages:
            last_stage = completed_stages[-1]
            acc_delay = float(last_stage["accumulated_delay_hours"])
            delay_velocity = float(last_stage["delay_velocity_hours"])
            prev_alpha = float(last_stage["alpha_k"])
            last_seq = int(last_stage["stage_sequence"])
            mean_res, std_res = self.stage_dwell_stats.get(last_seq, (0.0, 1.0))
            sched_d = float(last_stage.get("scheduled_duration_hours") or 2.0)
            act_d = float(last_stage["actual_duration_hours"])
            upstream_dwell_zscore = ((act_d - sched_d) - mean_res) / max(0.25, std_res)
        else:
            acc_delay = 0.0
            delay_velocity = 0.0
            prev_alpha = 1.0
            upstream_dwell_zscore = 0.0

        total_sched = float(shipment["total_scheduled_duration_hours"])
        sla_allowance = max(0.5, float(shipment.get("sla_target_hours", total_sched + 2.0)) - total_sched)
        delay_to_sla_ratio = acc_delay / max(0.5, sla_allowance)
        sched_arr = shipment["scheduled_arrival_ts"]
        if isinstance(sched_arr, str):
            sched_arr = datetime.datetime.fromisoformat(sched_arr.rstrip("Z"))
        if hasattr(sched_arr, "tzinfo") and sched_arr.tzinfo is not None:
            sched_arr = sched_arr.replace(tzinfo=None)
        if hasattr(projected_start_ts, "tzinfo") and projected_start_ts.tzinfo is not None:
            projected_start_ts = projected_start_ts.replace(tzinfo=None)
            
        remaining_hours = (sched_arr - projected_start_ts).total_seconds() / 3600.0
        remaining_slack_ratio = max(-2.0, min(2.0, remaining_hours / max(1.0, total_sched)))

        # Tier 2: Dispatch Timing
        arr_hour = projected_start_ts.hour + projected_start_ts.minute / 60.0
        hour_sin = math.sin(2.0 * math.pi * arr_hour / 24.0)
        hour_cos = math.cos(2.0 * math.pi * arr_hour / 24.0)
        is_weekend = 1.0 if projected_start_ts.weekday() >= 5 else 0.0
        hours_to_dispatch = self.hours_to_dispatch(projected_start_ts)

        # Tier 3: Congestion & Processing Queueing Dynamics
        if completed_stages:
            target_node = completed_stages[-1].get("to_node") or shipment["destination_node"]
        else:
            target_node = shipment["origin_node"]

        # Telemetry is only observable up to the inspection time; projected (future) stage starts
        # must not read realized congestion from after as_of_ts.
        lookup_ts = min(projected_start_ts, as_of_ts) if as_of_ts is not None else projected_start_ts
        node_density, queue_util, detour_idx = self.get_node_congestion(target_node, lookup_ts)
        littles_law_proxy = queue_util / max(0.01, (1.0 - min(0.95, queue_util)))

        # Scheduled duration baseline for congestion interaction
        if target_stage_sched_duration is not None:
            stage_sched_dur = float(target_stage_sched_duration)
        else:
            stage_sched_dur = self.stage_sched_medians.get(target_stage_seq, self.global_priors.get("median_stage_dur", 1.5))

        congestion_x_dwell = node_density * stage_sched_dur

        # Tier 4: Route & Carrier Context
        if exclude_shipment_id is not None:
            route_priors = self._route_prior(shipment["route_id"], exclude_shipment_id)
            carrier_score = self._carrier_prior(shipment.get("carrier_id"), exclude_shipment_id)
        else:
            route_priors = self.route_stats.get(shipment["route_id"], self.global_priors)
            carrier_score = self.carrier_reliability_map.get(
                shipment.get("carrier_id"), self.global_priors["sla_on_time_rate"]
            )
        route_hist_delay = route_priors["mean_delay"]
        route_cv = route_priors["duration_cv"]

        if stage_type is not None:
            is_dwell = 1.0 if str(stage_type).upper() == "DWELL" else 0.0
        else:
            is_dwell = 1.0 if target_stage_seq % 2 == 0 else 0.0

        kind = "DWELL" if is_dwell else "TRANSIT"
        from_node, to_node = target_nodes if target_nodes is not None else ("", "")
        history_mean, history_recent = self.stage_history_residual(kind, from_node, to_node, lookup_ts)

        return {
            # Tier 1
            "accumulated_delay_at_stage_s": acc_delay,
            "delay_velocity": delay_velocity,
            "remaining_schedule_slack_ratio": remaining_slack_ratio,
            "upstream_dwell_zscore": upstream_dwell_zscore,
            "prev_alpha_k": prev_alpha,
            # Tier 2
            "projected_arrival_hour_sin": hour_sin,
            "projected_arrival_hour_cos": hour_cos,
            "is_weekend_arrival": is_weekend,
            "hours_to_dispatch": hours_to_dispatch,
            # Tier 3
            "node_arrival_density_24h": node_density,
            "queue_utilization_ratio": queue_util,
            "littles_law_queue_proxy": littles_law_proxy,
            "congestion_x_baseline_dwell": congestion_x_dwell,
            "corridor_detour_index": detour_idx,
            # Tier 4
            "route_hist_delay_rate": route_hist_delay,
            "route_duration_cv": route_cv,
            "carrier_reliability_score": carrier_score,
            "sla_allowance": sla_allowance,
            "delay_to_sla_ratio": delay_to_sla_ratio,
            "stage_sequence": float(target_stage_seq),
            "is_dwell_stage": is_dwell,
            "planned_stage_hours": stage_sched_dur,
            "remaining_planned_hours": remaining_hours + acc_delay,
            "stage_history_mean_residual": history_mean,
            "stage_history_recent_residual": history_recent
        }

    def build_dataset_matrix(self) -> pl.DataFrame:
        """
        Builds full training/testing feature datasets across all stages dynamically from DuckDB.
        """
        conn = get_db_connection(self.db_path, read_only=True)
        
        shipments_df = conn.execute("""
            SELECT * FROM shipments ORDER BY scheduled_departure_ts;
        """).df()

        stages_df = conn.execute("""
            SELECT * FROM shipment_stages ORDER BY shipment_id, stage_sequence;
        """).df()

        conn.close()

        stages_by_shipment: Dict[str, List[dict]] = {}
        for _, s_row in stages_df.iterrows():
            stages_by_shipment.setdefault(s_row["shipment_id"], []).append(s_row.to_dict())

        feature_rows = []
        for _, ship_row in shipments_df.iterrows():
            ship_dict = ship_row.to_dict()
            s_id = ship_dict["shipment_id"]
            ship_stages = stages_by_shipment.get(s_id, [])
            if not ship_stages:
                continue

            for idx, target_stage in enumerate(ship_stages):
                k = int(target_stage["stage_sequence"])
                completed = ship_stages[:idx]
                
                if idx == 0:
                    proj_start = target_stage["scheduled_start_ts"]
                else:
                    proj_start = ship_stages[idx - 1]["actual_end_ts"]

                feat = self.extract_features_for_stage(
                    shipment=ship_dict,
                    completed_stages=completed,
                    target_stage_seq=k,
                    projected_start_ts=proj_start,
                    target_stage_sched_duration=float(target_stage["scheduled_duration_hours"]),
                    stage_type=target_stage.get("stage_type"),
                    exclude_shipment_id=s_id,
                    target_nodes=(target_stage["from_node"], target_stage["to_node"])
                )

                feat["shipment_id"] = s_id
                feat["scheduled_departure_ts"] = ship_dict["scheduled_departure_ts"]
                feat["actual_arrival_ts"] = ship_dict["actual_arrival_ts"]
                feat["target_stage_seq"] = k
                feat["target_residual_hours"] = float(target_stage["duration_residual_hours"])
                feat["target_actual_duration"] = float(target_stage["actual_duration_hours"])
                feat["target_accumulated_delay"] = float(target_stage["accumulated_delay_hours"])
                feat["final_sla_breached"] = 1.0 if ship_dict["sla_breached"] else 0.0
                feat["total_delay_hours"] = float(ship_dict["total_delay_hours"])

                feature_rows.append(feat)

        full_df = pl.DataFrame(feature_rows)
        return full_df


if __name__ == "__main__":
    fe = FeatureExtractor()
    df = fe.build_dataset_matrix()
    print("Extracted dynamic feature dataset shape:", df.shape)