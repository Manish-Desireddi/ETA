"""
Pydantic v2 Request & Response Schemas for CascadeETA Simulation Backend.
"""

from typing import List, Optional, Dict, Any
from pydantic import AliasChoices, BaseModel, Field


class ShipmentSummary(BaseModel):
    shipment_id: str
    carrier_id: str
    route_id: str
    origin_node: str
    destination_node: str
    origin_name: str
    destination_name: str
    status: str
    scheduled_departure_ts: str
    scheduled_arrival_ts: str
    total_scheduled_duration_hours: float
    total_actual_duration_hours: Optional[float] = Field(None, description="Null until the shipment arrives")
    total_delay_hours: float
    sla_target_hours: float
    sla_breached: Optional[bool] = Field(None, description="Null until the shipment arrives")
    risk_tier: str # 'NO RISK', 'LOW', 'ELEVATED', 'CRITICAL'
    current_stage_sequence: int
    total_stages: int = Field(default=5, description="Total stage count for this multi-leg journey")
    sla_breach_probability: Optional[float] = Field(None, description="Cohort list only; null once arrived")
    last_hub_node: Optional[str] = Field(None, description="Cohort list only; hub of the latest finished stage")
    p50_eta_ts: Optional[str] = Field(None, description="Cohort list only; null once arrived")
    stalled_hours: Optional[float] = Field(
        None, description="Hours the running stage is past its P90 duration; null when it is within range"
    )


class HubLocation(BaseModel):
    node_id: str
    name: str
    latitude: float
    longitude: float


class StageDetail(BaseModel):
    stage_id: str
    stage_sequence: int
    stage_name: str
    stage_type: str # 'TRANSIT' or 'DWELL'
    from_node: str
    to_node: str
    from_name: str
    to_name: str
    scheduled_start_ts: str
    scheduled_end_ts: str
    actual_start_ts: str
    actual_end_ts: str
    scheduled_duration_hours: float
    actual_duration_hours: float
    duration_residual_hours: float
    accumulated_delay_hours: float
    delay_velocity_hours: float
    alpha_k: float
    is_imputed_flag: bool
    status: str # 'COMPLETED', 'CURRENT', 'PREDICTED'
    predicted_residual_p10: Optional[float] = None
    predicted_residual_p50: Optional[float] = None
    predicted_residual_p90: Optional[float] = None


class StageCascadeResponse(BaseModel):
    shipment: ShipmentSummary
    stages: List[StageDetail]
    inspection_stage: int
    total_stages: Optional[int] = Field(default=5, description="Total stage count across the multi-stage journey")
    route_trips_seen: int = Field(..., description="Past trips on this route that the model learned from")
    current_stage_elapsed_hours: float = Field(
        0.0, description="Hours the first predicted stage had been running at the replay clock"
    )
    p10_eta_ts: str
    p50_eta_ts: str
    p90_eta_ts: str
    p10_total_delay_hours: float
    p50_total_delay_hours: float
    p90_total_delay_hours: float
    sla_breach_probability: float
    risk_tier: str


class CounterfactualSimulationRequest(BaseModel):
    # The second alias of each renamed field keeps callers of the first release working.
    hub_congestion_multiplier: float = Field(
        1.0, validation_alias=AliasChoices("hub_congestion_multiplier", "downstream_port_congestion_multiplier"),
        ge=0.1, le=5.0, description="Multiplier on downstream node queue density"
    )
    hub_dwell_offset_hours: float = Field(
        0.0, validation_alias=AliasChoices("hub_dwell_offset_hours", "customs_dwell_offset_hours"),
        ge=-10.0, le=48.0, description="Additive offset in hours to every remaining hub stop"
    )
    transit_speed_multiplier: float = Field(
        1.0, ge=0.2, le=2.5, description="Transit linehaul speed multiplier (higher speed decreases transit duration)"
    )
    target_stage_seq: Optional[int] = Field(
        None, ge=1, description="Target stage sequence for simulated TreeSHAP attribution"
    )


class CounterfactualSimulationResponse(BaseModel):
    shipment_id: str
    inspection_stage: Optional[int] = None
    baseline_p50_eta_ts: str
    baseline_p50_delay_hours: float
    baseline_sla_breach_probability: float
    baseline_breach_probability: Optional[float] = None
    simulated_p10_eta_ts: str
    simulated_p50_eta_ts: str
    simulated_p90_eta_ts: str
    simulated_p50_delay_hours: float
    simulated_sla_breach_probability: float
    simulated_breach_probability: Optional[float] = None
    delta_delay_hours: float
    delta_breach_probability: float
    simulated_stages: List[StageDetail]
    simulated_risk_tier: Optional[str] = "LOW"
    simulated_shap_explanation: Optional["ShapAttributionBreakdown"] = None
    effects: "ScenarioEffectsSummary"


class MeasuredEffect(BaseModel):
    hours: float
    low: float = Field(..., description="Lower end of the 95% range")
    high: float = Field(..., description="Upper end of the 95% range")
    n_stages: int


class ScenarioEffectsSummary(BaseModel):
    load_doubling: MeasuredEffect = Field(..., description="Extra dwell hours when a hub's 24 h load doubles")
    carry: Dict[str, MeasuredEffect] = Field(
        ..., description="Hours a later stage changes per hour of inherited delay, by stage type"
    )


class ShapFeatureContribution(BaseModel):
    feature_name: str
    shap_value_hours: float


class ShapAttributionBreakdown(BaseModel):
    shipment_id: str
    stage_sequence: int
    base_value_hours: float
    predicted_residual_hours: float
    realized_residual_hours: Optional[float] = None
    upstream_inherited_delay_hours: float
    hub_congestion_hours: float
    schedule_cutoff_hours: float
    route_resistance_hours: float
    trip_adjustment_hours: float = Field(
        0.0, description="Shift that makes the stage forecasts add up to the trip-level ETA"
    )
    top_features: List[ShapFeatureContribution]