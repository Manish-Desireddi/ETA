"""
Scan-level data pipeline for CascadeETA.

Every leg in the Delhivery feed carries enough scan data to recover both endpoints of the
truck movement: `cutoff_timestamp + actual_time` resolves to the same arrival minute on every
row of a leg, and the earliest cutoff scan is the departure. Transit time and hub dwell are
therefore both observed; nothing is imputed.

The feed has no published schedule and no contractual SLA. The plan is a typical duration and
the lateness threshold is a historical percentile; neither uses anything a dispatcher would not
have known when the trip left.
Authored and engineered by Manish Kumar Desireddi.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse
import datetime
import os

import numpy as np
import polars as pl

from src.config import settings
from src.data.schema import get_db_connection, init_database

LEG_KEY = ["trip_uuid", "source_center", "destination_center", "od_start_time"]
# Written by src/data/locate_hubs.py; hubs it could not place are absent.
HUB_LOCATIONS_CSV = settings.raw_csv_path.parents[1] / "hub_locations.csv"
OSRM_BAND_EDGES_MIN = (30.0, 120.0, 480.0)
LATE_PERCENTILE = 80.0
MIN_BAND_LEGS = 50
MIN_PLAN_HOURS = 0.05
# On a short trip the percentage alone would call a truck late after a few minutes.
MIN_LATE_HOURS = 0.5


@dataclass
class DurationPlan:
    """Fallback durations and lateness threshold, fitted on completed training journeys."""
    pace: Dict[Tuple[str, int], float] = field(default_factory=dict)
    pace_by_type: Dict[str, float] = field(default_factory=dict)
    dwell_hours: Dict[str, float] = field(default_factory=dict)
    late_ratio: float = 0.0


def _osrm_band() -> pl.Expr:
    osrm = pl.col("osrm_min")
    lo, mid, hi = OSRM_BAND_EDGES_MIN
    return pl.when(osrm < lo).then(0).when(osrm < mid).then(1).when(osrm < hi).then(2).otherwise(3)


def load_legs(csv_path: Path) -> pl.DataFrame:
    """One row per truck movement with observed departure and arrival scans."""
    ts_cols = ("od_start_time", "cutoff_timestamp")
    rows = (
        pl.scan_csv(str(csv_path))
        .select(LEG_KEY + ["route_type", "route_schedule_uuid", "cutoff_timestamp", "actual_time", "osrm_time"])
        .with_columns([pl.col(c).str.slice(0, 19).str.to_datetime("%Y-%m-%d %H:%M:%S") for c in ts_cols])
    )
    legs = (
        rows.group_by(LEG_KEY)
        .agg(
            pl.col("route_type").first(),
            pl.col("route_schedule_uuid").first(),
            pl.col("cutoff_timestamp").min().alias("dep_ts"),
            pl.col("actual_time").max().alias("transit_min"),
            pl.col("osrm_time").max().alias("osrm_min"),
        )
        .with_columns((pl.col("dep_ts") + pl.duration(minutes=pl.col("transit_min"))).alias("arr_ts"))
        .sort(["trip_uuid", "dep_ts"])
        .collect()
    )
    legs = legs.with_columns(
        pl.col("source_center").shift(-1).over("trip_uuid").alias("next_source"),
        pl.col("dep_ts").shift(-1).over("trip_uuid").alias("next_dep_ts"),
        _osrm_band().alias("band"),
    )
    connected = pl.col("next_source") == pl.col("destination_center")
    return legs.with_columns(
        (pl.col("transit_min") / 60.0).alias("transit_h"),
        pl.when(connected)
        .then((pl.col("next_dep_ts") - pl.col("arr_ts")).dt.total_seconds() / 3600.0)
        .alias("dwell_h"),
        (connected | pl.col("next_source").is_null()).alias("is_connected"),
    )


def load_hubs(csv_path: Path) -> pl.DataFrame:
    """Facility names exactly as published in the feed; a few facilities have none."""
    frames = [
        pl.scan_csv(str(csv_path)).select(pl.col(code).alias("node_id"), pl.col(name).alias("hub_name"))
        for code, name in (("source_center", "source_name"), ("destination_center", "destination_name"))
    ]
    return (
        pl.concat(frames)
        .with_columns(pl.when(pl.col("hub_name") == "nan").then(None).otherwise(pl.col("hub_name")).alias("hub_name"))
        .group_by("node_id")
        .agg(pl.col("hub_name").drop_nulls().first())
        .sort("node_id")
        .collect()
    )


def fit_plan(legs: pl.DataFrame, cutoff_ts: datetime.datetime) -> DurationPlan:
    """Fallbacks for sparse legs and hubs: median pace over OSRM by vehicle type and distance, median dwell."""
    done = legs.filter(pl.col("arr_ts") <= cutoff_ts).with_columns(
        (pl.col("transit_min") / pl.col("osrm_min")).alias("pace")
    )
    plan = DurationPlan()
    for route_type, pace in done.group_by("route_type").agg(pl.col("pace").median()).iter_rows():
        plan.pace_by_type[route_type] = float(pace)
    for route_type, band, pace, n in (
        done.group_by(["route_type", "band"]).agg(pl.col("pace").median(), pl.len()).iter_rows()
    ):
        if n >= MIN_BAND_LEGS:
            plan.pace[(route_type, band)] = float(pace)
    dwell = legs.filter(pl.col("dwell_h").is_not_null() & (pl.col("next_dep_ts") <= cutoff_ts))
    for route_type, hours in dwell.group_by("route_type").agg(pl.col("dwell_h").median()).iter_rows():
        plan.dwell_hours[route_type] = float(hours)
    return plan


def typical_hours(
    keys: List, observed: np.ndarray, hours: np.ndarray, asked: np.ndarray, fallback: np.ndarray
) -> np.ndarray:
    """
    Per row, the median of same-key durations observed by the time that row's trip departed, with
    the fallback counted as one more observation. Some legs routinely include an overnight hold, so
    even one or two earlier runs say more than the road estimate; the extra vote damps a lone
    freak run. A trip never contributes to its own plan, so training and test rows carry the same
    amount of information.
    """
    groups: Dict[object, List[int]] = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    out = np.array(fallback, dtype=float)
    for members in groups.values():
        idx = np.array(members)
        known = idx[~np.isnan(hours[idx])]
        known = known[np.argsort(observed[known], kind="stable")]
        seen = np.searchsorted(observed[known], asked[idx], side="right")
        durations = hours[known]
        for i, n in zip(idx, seen):
            if n:
                out[i] = np.median(np.append(durations[:n], out[i]))
    return out


def apply_plan(legs: pl.DataFrame, plan: DurationPlan) -> pl.DataFrame:
    """Typical duration of every leg and hub stop as known when its trip departed."""
    asked = legs.select(pl.col("dep_ts").min().over("trip_uuid")).to_series().to_numpy()
    by_pace, by_type = [], []
    for route_type, band, osrm_min in legs.select("route_type", "band", "osrm_min").iter_rows():
        by_pace.append(osrm_min / 60.0 * plan.pace.get((route_type, band), plan.pace_by_type[route_type]))
        by_type.append(plan.dwell_hours[route_type])
    transit = typical_hours(
        list(legs.select("source_center", "destination_center").iter_rows()),
        legs["arr_ts"].to_numpy(), legs["transit_h"].to_numpy(), asked, np.array(by_pace),
    )
    dwell = typical_hours(
        legs["destination_center"].to_list(),
        legs["next_dep_ts"].to_numpy(), legs["dwell_h"].fill_null(float("nan")).to_numpy(), asked, np.array(by_type),
    )
    return legs.with_columns(
        pl.Series("plan_transit_h", np.maximum(MIN_PLAN_HOURS, transit)),
        pl.Series("plan_dwell_h", np.maximum(MIN_PLAN_HOURS, dwell)),
    )


def propagation_alpha(seq: int, residual: float, cum_delay: float, prev_cum_delay: float) -> float:
    """Share of upstream delay carried through a stage; the origin stage has none to carry."""
    if seq == 1:
        return 1.0
    if cum_delay <= 0.05 or residual <= -0.05:
        return min(0.95, max(0.10, 1.0 + residual / max(1.0, abs(prev_cum_delay))))
    if cum_delay > 0.10 and residual > 0.05 and prev_cum_delay > 0.05:
        return max(1.0, min(4.0, cum_delay / max(0.5, prev_cum_delay)))
    return 1.0


def select_journeys(legs: pl.DataFrame, min_legs: int, max_journeys: int) -> List[List[dict]]:
    """Trips with enough legs and an unbroken scan chain, oldest first."""
    eligible = (
        legs.group_by("trip_uuid")
        .agg(pl.len().alias("n"), pl.col("is_connected").all().alias("ok"), pl.col("dep_ts").min().alias("start"))
        .filter((pl.col("n") >= min_legs) & pl.col("ok"))
        .sort(["start", "trip_uuid"])
    )
    if max_journeys > 0:
        eligible = eligible.head(max_journeys)
    order = eligible["trip_uuid"].to_list()
    by_trip: Dict[str, List[dict]] = {t: [] for t in order}
    for row in legs.filter(pl.col("trip_uuid").is_in(order)).sort(["trip_uuid", "dep_ts"]).iter_rows(named=True):
        by_trip[row["trip_uuid"]].append(row)
    return [by_trip[t] for t in order]


def _stage_specs(trip: List[dict]) -> List[dict]:
    """Alternating TRANSIT / DWELL stages (K = 2M - 1) from departure scan to final arrival scan."""
    n_legs = len(trip)
    specs = []
    for m, leg in enumerate(trip):
        name = (
            "First-leg transit" if m == 0
            else "Final-leg transit" if m == n_legs - 1
            else f"Linehaul transit (leg {m + 1})"
        )
        specs.append({
            "stage_name": name, "stage_type": "TRANSIT",
            "from_node": leg["source_center"], "to_node": leg["destination_center"],
            "start": leg["dep_ts"], "end": leg["arr_ts"],
            "actual": leg["transit_h"], "plan": leg["plan_transit_h"],
        })
        if m < n_legs - 1:
            specs.append({
                "stage_name": f"Hub dwell (stop {m + 1})", "stage_type": "DWELL",
                "from_node": leg["destination_center"], "to_node": leg["destination_center"],
                "start": leg["arr_ts"], "end": trip[m + 1]["dep_ts"],
                "actual": leg["dwell_h"], "plan": leg["plan_dwell_h"],
            })
    return specs


def build_tables(
    journeys: List[List[dict]], plan: DurationPlan, cutoff_ts: datetime.datetime
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    all_specs = [_stage_specs(trip) for trip in journeys]
    ratios = []
    for specs in all_specs:
        planned = sum(s["plan"] for s in specs)
        if specs[-1]["end"] <= cutoff_ts:
            ratios.append((sum(s["actual"] for s in specs) - planned) / planned)
    plan.late_ratio = max(0.0, float(np.percentile(ratios, LATE_PERCENTILE)))

    shipments, stages = [], []
    for trip, specs in zip(journeys, all_specs):
        trip_id = trip[0]["trip_uuid"]
        plan_clock = specs[0]["start"]
        cum = 0.0
        for seq, spec in enumerate(specs, start=1):
            residual = spec["actual"] - spec["plan"]
            prev, cum = cum, cum + residual
            plan_end = plan_clock + datetime.timedelta(hours=spec["plan"])
            stages.append({
                "stage_id": f"{trip_id}_STAGE_{seq}", "shipment_id": trip_id, "stage_sequence": seq,
                "stage_name": spec["stage_name"], "stage_type": spec["stage_type"],
                "from_node": spec["from_node"], "to_node": spec["to_node"],
                "scheduled_start_ts": plan_clock, "scheduled_end_ts": plan_end,
                "actual_start_ts": spec["start"], "actual_end_ts": spec["end"],
                "scheduled_duration_hours": spec["plan"], "actual_duration_hours": spec["actual"],
                "duration_residual_hours": residual, "accumulated_delay_hours": cum,
                "delay_velocity_hours": residual,
                "alpha_k": propagation_alpha(seq, residual, cum, prev), "is_imputed_flag": False,
            })
            plan_clock = plan_end
        planned = sum(s["plan"] for s in specs)
        actual = sum(s["actual"] for s in specs)
        target = planned + max(MIN_LATE_HOURS, planned * plan.late_ratio)
        shipments.append({
            "shipment_id": trip_id, "carrier_id": f"DELHIVERY_{trip[0]['route_type'].upper()}",
            "route_id": trip[0]["route_schedule_uuid"],
            "origin_node": specs[0]["from_node"], "destination_node": specs[-1]["to_node"],
            "scheduled_departure_ts": specs[0]["start"], "scheduled_arrival_ts": plan_clock,
            "sla_target_hours": target,
            "actual_departure_ts": specs[0]["start"], "actual_arrival_ts": specs[-1]["end"],
            "total_scheduled_duration_hours": planned, "total_actual_duration_hours": actual,
            "total_delay_hours": actual - planned, "sla_breached": actual > target,
            "total_stages": len(specs),
        })
    return pl.DataFrame(shipments), pl.DataFrame(stages)


def assign_replay_status(
    shipments: pl.DataFrame, stages: pl.DataFrame, cutoff_ts: datetime.datetime
) -> Tuple[pl.DataFrame, datetime.datetime]:
    """
    Freeze the feed at one instant after the training window and derive each status from it.
    The instant with the most trucks on the road is used so the replay has a full board. Trips
    without a completed stage by then are PENDING: there is no scan to forecast from yet.
    """
    first_end = stages.filter(pl.col("stage_sequence") == 1).select("shipment_id", pl.col("actual_end_ts").alias("first"))
    live = shipments.join(first_end, on="shipment_id").filter(pl.col("scheduled_departure_ts") > cutoff_ts)
    starts = np.sort(live["first"].to_numpy())
    ends = np.sort(live["actual_arrival_ts"].to_numpy())
    active = np.searchsorted(starts, starts, side="right") - np.searchsorted(ends, starts, side="right")
    clock = starts[int(np.argmax(active))].astype("datetime64[us]").item()

    done = (
        stages.filter(pl.col("actual_end_ts") <= clock)
        .group_by("shipment_id").agg(pl.len().cast(pl.Int64).alias("current_stage_sequence"))
    )
    shipments = shipments.join(done, on="shipment_id", how="left").with_columns(
        pl.col("current_stage_sequence").fill_null(0)
    ).with_columns(
        pl.when(pl.col("actual_arrival_ts") <= clock).then(pl.lit("COMPLETED"))
        .when(pl.col("current_stage_sequence") > 0).then(pl.lit("IN_TRANSIT"))
        .otherwise(pl.lit("PENDING")).alias("status")
    )
    return shipments.sort(["scheduled_departure_ts", "shipment_id"]), clock


def build_node_telemetry(legs: pl.DataFrame, nodes: List[str], cutoff_ts: datetime.datetime) -> pl.DataFrame:
    """Trailing-24h hub load from every truck in the feed, not only the modelled journeys."""
    window = np.timedelta64(24, "h")
    cutoff = np.datetime64(cutoff_ts)
    wanted = legs.filter(pl.col("destination_center").is_in(nodes)).with_columns(
        (pl.col("transit_h") / pl.col("plan_transit_h")).alias("pace")
    )
    frames = []
    for (node,), grp in wanted.group_by(["destination_center"]):
        grp = grp.sort("arr_ts")
        arr = grp["arr_ts"].to_numpy()
        pace = np.concatenate([[0.0], np.cumsum(grp["pace"].to_numpy())])
        dw = grp.filter(pl.col("dwell_h").is_not_null()).sort("next_dep_ts")
        dep = dw["next_dep_ts"].to_numpy()
        dwell = np.concatenate([[0.0], np.cumsum(dw["dwell_h"].to_numpy())])

        events = np.unique(np.concatenate([arr, dep]))
        hi, lo = np.searchsorted(arr, events, "right"), np.searchsorted(arr, events - window, "right")
        dhi, dlo = np.searchsorted(dep, events, "right"), np.searchsorted(dep, events - window, "right")
        count, n_dep = hi - lo, dhi - dlo
        in_train = events <= cutoff
        busy = float(np.percentile(count[in_train], 95)) if in_train.any() else float(count.max())
        frames.append(pl.DataFrame({
            "node_id": [node] * len(events),
            "timestamp": events,
            "active_shipments_24h": count,
            "avg_dwell_hours_24h": (dwell[dhi] - dwell[dlo]) / np.maximum(n_dep, 1),
            "queue_utilization_ratio": np.minimum(0.95, count / max(1.0, busy)),
            "pace_ratio_24h": np.where(count > 0, (pace[hi] - pace[lo]) / np.maximum(count, 1), 1.0),
        }))
    out = pl.concat(frames).sort(["node_id", "timestamp"])
    return out.with_columns(
        (pl.col("node_id") + "_" + pl.col("timestamp").dt.strftime("%Y%m%d%H%M%S%f")).alias("record_id")
    )


def build_stage_history(legs: pl.DataFrame) -> pl.DataFrame:
    """Realized residual per corridor / hub stamped with the time it became known."""
    transit = legs.select(
        ("T|" + pl.col("source_center") + "|" + pl.col("destination_center")).alias("history_key"),
        pl.col("arr_ts").alias("observed_ts"),
        (pl.col("transit_h") - pl.col("plan_transit_h")).alias("residual_hours"),
    )
    dwell = legs.filter(pl.col("dwell_h").is_not_null()).select(
        ("D|" + pl.col("destination_center")).alias("history_key"),
        pl.col("next_dep_ts").alias("observed_ts"),
        (pl.col("dwell_h") - pl.col("plan_dwell_h")).alias("residual_hours"),
    )
    return pl.concat([transit, dwell]).sort(["history_key", "observed_ts"])


def _insert(conn, table: str, frame: pl.DataFrame) -> None:
    arrow = frame.to_arrow()  # noqa: F841 - resolved by DuckDB's replacement scan
    cols = ", ".join(frame.columns)
    conn.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM arrow")


def run_pipeline(
    csv_path: Optional[Path] = None,
    db_path: Optional[Path] = None,
    target_journeys: Optional[int] = None,
    train_quantile: float = 0.80,
) -> None:
    csv_path = Path(csv_path or settings.raw_csv_path)
    db_path = Path(db_path or settings.database_path)
    max_journeys = settings.cascade_target_journeys if target_journeys is None else target_journeys

    legs = load_legs(csv_path)
    journeys = select_journeys(legs, settings.min_journey_legs, max_journeys)
    departures = pl.Series([trip[0]["dep_ts"] for trip in journeys])
    cutoff_ts = departures.quantile(train_quantile, interpolation="lower")

    plan = fit_plan(legs, cutoff_ts)
    legs = apply_plan(legs, plan)
    journeys = select_journeys(legs, settings.min_journey_legs, max_journeys)
    shipments, stages = build_tables(journeys, plan, cutoff_ts)
    shipments, replay_ts = assign_replay_status(shipments, stages, cutoff_ts)
    nodes = pl.concat([stages["from_node"], stages["to_node"]]).unique().to_list()

    # Build beside the live file and swap, so a failed run never leaves a half-written database.
    staging = db_path.with_suffix(".building")
    staging.unlink(missing_ok=True)
    init_database(staging)
    conn = get_db_connection(staging, read_only=False)
    try:
        _insert(conn, "shipments", shipments.drop("total_stages"))
        _insert(conn, "shipment_stages", stages)
        _insert(conn, "node_telemetry", build_node_telemetry(legs, nodes, cutoff_ts))
        _insert(conn, "stage_history", build_stage_history(legs))
        hubs = load_hubs(csv_path).filter(pl.col("node_id").is_in(nodes))
        _insert(conn, "hubs", hubs.join(pl.read_csv(HUB_LOCATIONS_CSV), on="node_id", how="left"))
        conn.executemany("INSERT INTO pipeline_metadata VALUES (?, ?)", [
            ("train_cutoff_ts", cutoff_ts.isoformat()),
            ("replay_ts", replay_ts.isoformat()),
            ("late_ratio", repr(plan.late_ratio)),
        ])
        counts = conn.execute("SELECT status, COUNT(*) FROM shipments GROUP BY 1 ORDER BY 1").fetchall()
    finally:
        conn.close()
    os.replace(staging, db_path)
    print(
        f"Built {len(shipments)} journeys / {len(stages)} stages from {len(legs)} legs; "
        f"train cutoff {cutoff_ts}, replay clock {replay_ts}, status {dict(counts)}, "
        f"late threshold +{plan.late_ratio:.0%} over plan."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CascadeETA data pipeline")
    parser.add_argument("--target-journeys", type=int, default=None, help="Cap on journeys; 0 keeps all")
    parser.add_argument("--csv-path", type=Path, default=None)
    parser.add_argument("--db-path", type=Path, default=None)
    args = parser.parse_args()
    run_pipeline(csv_path=args.csv_path, db_path=args.db_path, target_journeys=args.target_journeys)
