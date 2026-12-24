"""
DuckDB Database Schema and Storage Initialization for CascadeETA System.
Defines relational and time-series tables for shipments, stages, node telemetry, and predictions.
Authored and engineered by Manish Kumar Desireddi.
"""

from pathlib import Path
import duckdb
from typing import Optional
from src.config import settings

DEFAULT_DB_PATH = settings.database_path


def get_db_connection(db_path: Optional[Path | str] = None, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Connect to or create DuckDB database file with optional read_only mode."""
    target_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not read_only:
        target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(target_path), read_only=read_only)
    return conn


def init_database(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Initialize relational and time-series tables with proper indexes."""
    conn = get_db_connection(db_path)

    # 1. Shipments Table
    conn.execute("""
    CREATE TABLE IF NOT EXISTS shipments (
        shipment_id VARCHAR PRIMARY KEY,
        carrier_id VARCHAR NOT NULL,
        route_id VARCHAR NOT NULL,
        origin_node VARCHAR NOT NULL,
        destination_node VARCHAR NOT NULL,
        scheduled_departure_ts TIMESTAMP NOT NULL,
        scheduled_arrival_ts TIMESTAMP NOT NULL,
        sla_target_hours DOUBLE NOT NULL,
        actual_departure_ts TIMESTAMP NOT NULL,
        actual_arrival_ts TIMESTAMP NOT NULL,
        total_scheduled_duration_hours DOUBLE NOT NULL,
        total_actual_duration_hours DOUBLE NOT NULL,
        total_delay_hours DOUBLE NOT NULL,
        status VARCHAR NOT NULL, -- 'PENDING', 'IN_TRANSIT', 'COMPLETED' as of the replay clock
        sla_breached BOOLEAN NOT NULL DEFAULT FALSE,
        current_stage_sequence INTEGER NOT NULL DEFAULT 5,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 2. Shipment Stages Table (Alternating Transit Edges and Dwell Nodes)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS shipment_stages (
        stage_id VARCHAR PRIMARY KEY,
        shipment_id VARCHAR NOT NULL,
        stage_sequence INTEGER NOT NULL,
        stage_name VARCHAR NOT NULL,
        stage_type VARCHAR NOT NULL, -- 'TRANSIT' or 'DWELL'
        from_node VARCHAR NOT NULL,
        to_node VARCHAR NOT NULL,
        scheduled_start_ts TIMESTAMP NOT NULL,
        scheduled_end_ts TIMESTAMP NOT NULL,
        actual_start_ts TIMESTAMP NOT NULL,
        actual_end_ts TIMESTAMP NOT NULL,
        scheduled_duration_hours DOUBLE NOT NULL,
        actual_duration_hours DOUBLE NOT NULL,
        duration_residual_hours DOUBLE NOT NULL, -- Delta d^(k) = actual - scheduled
        accumulated_delay_hours DOUBLE NOT NULL, -- delta^(k)
        delay_velocity_hours DOUBLE NOT NULL, -- delta^(k) - delta^(k-1)
        alpha_k DOUBLE NOT NULL DEFAULT 1.0, -- Local propagation coefficient
        is_imputed_flag BOOLEAN NOT NULL DEFAULT FALSE,
        FOREIGN KEY (shipment_id) REFERENCES shipments(shipment_id)
    );
    """)

    # 3. Node Telemetry Table (Queue Density & Congestion Time-Series)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS node_telemetry (
        record_id VARCHAR PRIMARY KEY,
        node_id VARCHAR NOT NULL,
        timestamp TIMESTAMP NOT NULL,
        active_shipments_24h INTEGER NOT NULL,
        avg_dwell_hours_24h DOUBLE NOT NULL,
        queue_utilization_ratio DOUBLE NOT NULL,
        pace_ratio_24h DOUBLE NOT NULL DEFAULT 1.0
    );
    """)

    # 4. ETA Predictions Table (Quantiles, SLA Probabilities & SHAP Attributions)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS eta_predictions (
        prediction_id VARCHAR PRIMARY KEY,
        shipment_id VARCHAR NOT NULL,
        inspection_stage INTEGER NOT NULL,
        model_type VARCHAR NOT NULL, -- 'CHAINED_CASCADE', 'MONOLITHIC', 'BASELINE_HEURISTIC'
        predicted_at_ts TIMESTAMP NOT NULL,
        p10_eta_ts TIMESTAMP NOT NULL,
        p50_eta_ts TIMESTAMP NOT NULL,
        p90_eta_ts TIMESTAMP NOT NULL,
        p10_delay_hours DOUBLE NOT NULL,
        p50_delay_hours DOUBLE NOT NULL,
        p90_delay_hours DOUBLE NOT NULL,
        sla_breach_probability DOUBLE NOT NULL,
        shap_upstream_hours DOUBLE NOT NULL DEFAULT 0.0,
        shap_congestion_hours DOUBLE NOT NULL DEFAULT 0.0,
        shap_cutoff_hours DOUBLE NOT NULL DEFAULT 0.0,
        shap_resistance_hours DOUBLE NOT NULL DEFAULT 0.0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (shipment_id) REFERENCES shipments(shipment_id)
    );
    """)

    # 5. Realized residual per corridor / hub, stamped with the time it became observable
    conn.execute("""
    CREATE TABLE IF NOT EXISTS stage_history (
        history_key VARCHAR NOT NULL, -- 'T|<from>|<to>' or 'D|<hub>'
        observed_ts TIMESTAMP NOT NULL,
        residual_hours DOUBLE NOT NULL
    );
    """)

    # 6. Facility names as published in the feed
    conn.execute("""
    CREATE TABLE IF NOT EXISTS hubs (
        node_id VARCHAR PRIMARY KEY,
        hub_name VARCHAR,
        latitude DOUBLE,
        longitude DOUBLE
    );
    """)

    conn.execute("CREATE TABLE IF NOT EXISTS pipeline_metadata (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL);")

    # Create indexes for high-frequency queries
    conn.execute("CREATE INDEX IF NOT EXISTS idx_stages_shipment ON shipment_stages(shipment_id, stage_sequence);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_telemetry_node_ts ON node_telemetry(node_id, timestamp);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_predictions_shipment ON eta_predictions(shipment_id, inspection_stage);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_shipments_sched_dep ON shipments(scheduled_departure_ts);")

    conn.close()


if __name__ == "__main__":
    init_database()
    print("DuckDB database initialized successfully.")