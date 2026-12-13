"""Pydantic schemas for the Edge Node 2 navigation server."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class PlanRouteRequest(BaseModel):
    map_name: str = Field(default="Town04", description="Active CARLA map name (Town04)")
    origin: List[float] = Field(
        ...,
        min_length=2,
        description="Vehicle's current standing location [x, y] or [x, y, yaw_deg]",
    )
    origin_z: Optional[float] = Field(
        default=None,
        description="Vehicle elevation in CARLA world coordinates.",
    )
    destination: Optional[List[float]] = Field(
        default=None,
        description="Optional destination [x, y, z]. If omitted, uses map default destination.",
    )
    target_speed_kmh: float = Field(default=25.0, ge=5.0, le=80.0)
    arrival_radius_m: float = Field(default=5.0, ge=1.0, le=15.0)
    wait_for_destination: bool = Field(
        default=False,
        description="If true, hold car in AWAITING_DESTINATION until user confirms an ending point.",
    )


class PlanRouteResponse(BaseModel):
    status: str
    route_id: str
    map_name: str
    origin: List[float]
    destination: List[float]
    total_distance_m: float
    waypoint_count: int
    waypoints: List[List[float]]  # [[x, y, z, yaw_deg], ...]
    maneuvers: List[str]
    algorithm: str = "Forward-Only Weighted Dijkstra"
    solver_stats: Optional[Dict[str, Any]] = None


class SetDestinationRequest(BaseModel):
    route_id: Optional[str] = Field(
        default=None,
        description="Target session route_id (if omitted, updates the latest active session).",
    )
    destination: List[float] = Field(
        ...,
        min_length=2,
        description="Tapped world coordinates [x, y, z] (automatically snapped to the selected road level).",
    )


class ObstacleRequest(BaseModel):
    obstacle_id: Optional[str] = Field(
        default=None,
        description="Optional unique obstacle identifier.",
    )
    x: float
    y: float
    radius_m: float = Field(default=10.0, gt=0.5, le=100.0)
    penalty_factor: float = Field(default=500.0, ge=1.0, le=10000.0)
    replan_active: bool = Field(
        default=True,
        description="If true, warm-start replan active sessions around the new obstacle.",
    )


class StepNavigationRequest(BaseModel):
    route_id: str
    x: float
    y: float
    z: Optional[float] = None
    yaw_deg: float
    speed_kmh: float
    delta_s: float = Field(default=0.05, gt=0.0, le=1.0)
    failsafe_blocked: bool = False


class StepNavigationResponse(BaseModel):
    route_id: str
    nav_steer: float
    throttle_hint: float
    brake_hint: float
    target_speed_kmh: float
    maneuver: str
    nav_state: str
    remaining_distance_m: float
    route_progress_pct: float
    needs_replan: bool
    new_waypoints: Optional[List[List[float]]] = None
    new_destination: Optional[List[float]] = None
