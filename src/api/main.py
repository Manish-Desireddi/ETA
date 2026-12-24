"""
FastAPI Simulation & Explainability Backend for CascadeETA Multi-Stage System.
Authored and engineered by Manish Kumar Desireddi.
"""

import os

# Requests score a few rows at a time. Worker pools sized to the host's cores spend a small
# container's CPU quota on spinning, so cap them before the libraries load.
for _pool in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(_pool, "1")

from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from src.api.schemas import (
    ShipmentSummary,
    StageCascadeResponse,
    CounterfactualSimulationRequest,
    CounterfactualSimulationResponse,
    ShapAttributionBreakdown
)
from src.api.service import CascadeETAMLService
from src.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Eagerly initialize models on server startup
    print("Pre-loading CascadeETA ML Service models into memory...")
    CascadeETAMLService.get_instance()
    print("CascadeETA ML Service warm and ready for traffic.")
    yield


app = FastAPI(
    title="CascadeETA: Multi-Stage Shipment ETA & Delay Propagation API",
    description="Chained Stage-Cascade LightGBM Quantile & TreeSHAP Simulation Backend",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration to allow local Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    # HSTS is only meaningful over TLS; browsers ignore it on plain HTTP and it misleads local debugging.
    if request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https":
        response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains; preload"
    return response


@app.get("/health", tags=["System"])
@app.get("/api/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    service = CascadeETAMLService.get_instance()
    return service.get_health_telemetry()


@app.get(
    "/api/shipments",
    response_model=List[ShipmentSummary],
    tags=["Shipments"],
    summary="Query shipment cohorts with risk tier and status filters"
)
def get_shipments(
    status: Optional[str] = Query(None, description="Filter by status: IN_TRANSIT, COMPLETED"),
    risk_tier: Optional[str] = Query(None, description="Filter by risk tier: LOW, ELEVATED, CRITICAL"),
    carrier_id: Optional[str] = Query(None, description="Filter by carrier ID"),
    limit: int = Query(300, ge=1, le=1000, description="Max shipments to return")
):
    service = CascadeETAMLService.get_instance()
    shipments = service.get_shipments(status=status, risk_tier=risk_tier, carrier_id=carrier_id, limit=limit)
    return shipments


@app.get(
    "/api/shipments/{shipment_id}/cascade",
    response_model=StageCascadeResponse,
    tags=["Cascade DAG"],
    summary="Retrieve stage-by-stage DAG, timestamps, propagation multipliers alpha_k, and quantile ETA cones"
)
def get_shipment_cascade(
    shipment_id: str,
    inspection_stage: Optional[int] = Query(None, ge=1, description="Inspection stage horizon")
):
    service = CascadeETAMLService.get_instance()
    cascade = service.get_shipment_cascade(shipment_id, inspection_stage=inspection_stage)
    if not cascade:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Shipment with ID '{shipment_id}' was not found in telemetry registry."
        )
    return cascade


@app.post(
    "/api/shipments/{shipment_id}/simulate",
    response_model=CounterfactualSimulationResponse,
    tags=["Counterfactual Simulator"],
    summary="Simulate downstream perturbations (congestion, customs dwell, speed) with instant cascade re-projection"
)
def simulate_counterfactual(
    shipment_id: str,
    payload: CounterfactualSimulationRequest,
    inspection_stage: Optional[int] = Query(None, ge=1, description="Inspection stage horizon")
):
    service = CascadeETAMLService.get_instance()
    sim_result = service.simulate_counterfactual(
        shipment_id=shipment_id,
        congestion_mult=payload.downstream_port_congestion_multiplier,
        dwell_offset_hrs=payload.customs_dwell_offset_hours,
        speed_mult=payload.transit_speed_multiplier,
        inspection_stage=inspection_stage,
        target_stage_seq=payload.target_stage_seq
    )
    if not sim_result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Shipment '{shipment_id}' not found for simulation."
        )
    return sim_result


@app.get(
    "/api/shipments/{shipment_id}/explain",
    response_model=ShapAttributionBreakdown,
    tags=["Explainability"],
    summary="Retrieve TreeSHAP additive feature attributions in hours grouped into 4 operational buckets"
)
def explain_shipment(
    shipment_id: str,
    stage_sequence: int = Query(3, ge=1, description="Stage sequence to explain"),
    inspection_stage: int = Query(3, ge=1, description="Active inspection horizon stage")
):
    service = CascadeETAMLService.get_instance()
    explanation = service.explain_stage_prediction(
        shipment_id,
        stage_seq=stage_sequence,
        inspection_stage=inspection_stage
    )
    if not explanation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unable to generate SHAP explanation for shipment '{shipment_id}' at stage {stage_sequence}."
        )
    return explanation


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host=settings.backend_host, port=settings.backend_port, reload=False)