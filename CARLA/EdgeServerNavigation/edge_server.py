"""EdgeServerNavigation: Lightweight Distributed Navigation & Mission Server.

Receives the vehicle's current location and destination from EdgeNodeCar,
computes exact weighted shortest routes over reconstructed road caches, serves real-time navigation instructions (steer,
speed hints, maneuver, arrival FSM, warm-started replanning), and hosts a live
mobile/web dashboard (/dashboard) with tap-anywhere destination picking.
"""

from __future__ import annotations

import asyncio
import math
import os
import random
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from navigation.gps_tracker import GPSTracker
from navigation.offline_router import ROUTING_ALGORITHM, OfflineCacheRouter, infer_maneuver
from navigation.physarum_solver import DynamicObstacle
from navigation.route_follower import NavigationState, RouteFollower
from schemas import (
    ObstacleRequest,
    PlanRouteRequest,
    PlanRouteResponse,
    SetDestinationRequest,
    StepNavigationRequest,
    StepNavigationResponse,
)

MAX_ACTIVE_SESSIONS = 4  # Keep RAM footprint tiny on resource-constrained devices
DASHBOARD_HTML_PATH = Path(__file__).resolve().parent / "dashboard.html"


@dataclass
class NavigationSession:
    route_id: str
    map_name: str
    follower: RouteFollower
    tracker: GPSTracker
    latest_maneuver: str = "LANEFOLLOW"
    awaiting_destination: bool = False
    pending_replan_waypoints: Optional[List[List[float]]] = field(default=None)
    pending_new_destination: Optional[List[float]] = field(default=None)
    latest_solver_stats: Optional[Dict[str, Any]] = field(default=None)
    traveled_path: List[List[float]] = field(default_factory=list)
    alternate_paths: List[List[List[float]]] = field(default_factory=list)


app = FastAPI(
    title="EdgeServerNavigation - Forward-Only Navigation Server",
    version="2.0.0",
    description="Distributed Edge AI navigation server using exact weighted shortest-path routing.",
)

router = OfflineCacheRouter()
sessions: OrderedDict[str, NavigationSession] = OrderedDict()

try:
    SIM_DELAY_MS = float(os.environ.get("EDGE_SIM_DELAY_MS", "0"))
    SIM_DROP_PROBABILITY = float(os.environ.get("EDGE_SIM_DROP", "0"))
except ValueError as exc:
    raise ValueError("Edge simulation settings must be numeric") from exc

if not math.isfinite(SIM_DELAY_MS) or SIM_DELAY_MS < 0:
    raise ValueError("EDGE_SIM_DELAY_MS must be a finite non-negative number")
if (
    not math.isfinite(SIM_DROP_PROBABILITY)
    or not 0.0 <= SIM_DROP_PROBABILITY <= 1.0
):
    raise ValueError("EDGE_SIM_DROP must be a number between 0 and 1")

app.state.sim_delay_ms = SIM_DELAY_MS
app.state.sim_drop_probability = SIM_DROP_PROBABILITY


@app.middleware("http")
async def simulate_navigation_link(request, call_next):
    if request.url.path == "/navigation/step":
        if app.state.sim_delay_ms > 0:
            await asyncio.sleep(app.state.sim_delay_ms / 1000.0)
        if (
            app.state.sim_drop_probability > 0
            and random.random() < app.state.sim_drop_probability
        ):
            return JSONResponse(
                status_code=503,
                content={"detail": "Simulated navigation link drop"},
            )
    return await call_next(request)


def _serialize_waypoints(waypoints: list) -> List[List[float]]:
    return [
        [
            round(float(wp.transform.location.x), 2),
            round(float(wp.transform.location.y), 2),
            round(float(wp.transform.location.z), 2),
            round(float(wp.transform.rotation.yaw), 2),
        ]
        for wp in waypoints
    ]


def _get_target_session(route_id: Optional[str]) -> NavigationSession:
    if not sessions:
        raise HTTPException(status_code=404, detail="No active navigation session")
    if route_id is not None:
        session = sessions.get(route_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Unknown route_id: {route_id}")
        return session
    # Return most recently active session
    last_key = next(reversed(sessions))
    return sessions[last_key]


@app.get("/", response_class=HTMLResponse)
def root():
    return dashboard()


@app.get("/health")
def health():
    return {
        "status": "ONLINE",
        "service": "EdgeServerNavigation",
        "algorithm": ROUTING_ALGORITHM,
        "loaded_map": router._cached_map_key,
        "active_sessions": len(sessions),
        "active_obstacles": len(router.list_obstacles()),
    }


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    if not DASHBOARD_HTML_PATH.is_file():
        raise HTTPException(status_code=404, detail="dashboard.html not found")
    return HTMLResponse(content=DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/maps")
def list_maps():
    return {"supported_maps": router.list_supported_maps()}


@app.get("/map_roads/{map_name:path}")
def get_map_roads(map_name: str):
    try:
        return router.get_map_roads_payload(map_name)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/plan_route", response_model=PlanRouteResponse)
def plan_route(req: PlanRouteRequest):
    origin_heading = req.origin[2] if len(req.origin) > 2 else None
    dest = tuple(req.destination[:3]) if req.destination else None
    origin_z = req.origin_z

    if req.wait_for_destination and dest is None:
        # Ensure map graph is valid and cached, then hold until user picks destination
        try:
            router._load_map_graph(req.map_name)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        route_id = uuid.uuid4().hex[:12]
        follower = RouteFollower(
            target_speed_kmh=req.target_speed_kmh,
            arrival_radius_m=req.arrival_radius_m,
        )
        tracker = GPSTracker(planned_distance_m=0.0)
        tracker.update(
            current_location=(
                req.origin[0],
                req.origin[1],
                origin_z if origin_z is not None else 0.5,
            ),
            current_speed_kmh=0.0,
            heading_yaw_deg=origin_heading or 0.0,
        )
        while len(sessions) >= MAX_ACTIVE_SESSIONS:
            sessions.popitem(last=False)

        sessions[route_id] = NavigationSession(
            route_id=route_id,
            map_name=req.map_name,
            follower=follower,
            tracker=tracker,
            latest_maneuver="SELECT DEST",
            awaiting_destination=True,
        )
        return PlanRouteResponse(
            status="AWAITING_DESTINATION",
            route_id=route_id,
            map_name=req.map_name,
            origin=[float(req.origin[0]), float(req.origin[1])],
            destination=[],
            total_distance_m=0.0,
            waypoint_count=0,
            waypoints=[],
            maneuvers=[],
        )

    plan = router.plan_route(
        map_name=req.map_name,
        origin=(req.origin[0], req.origin[1]),
        destination=dest,
        origin_heading=origin_heading,
        origin_z=origin_z,
    )
    if not plan.success:
        raise HTTPException(status_code=400, detail=plan.error_message or "Route planning failed")

    route_id = uuid.uuid4().hex[:12]
    follower = RouteFollower(
        target_speed_kmh=req.target_speed_kmh,
        arrival_radius_m=req.arrival_radius_m,
    )
    follower.set_route(plan)

    tracker = GPSTracker(
        destination=plan.destination_location,
        planned_distance_m=plan.total_distance_m,
    )
    tracker.update(
        current_location=(
            req.origin[0], req.origin[1],
            origin_z if origin_z is not None else 0.5,
        ),
        current_speed_kmh=0.0,
        heading_yaw_deg=origin_heading or 0.0,
    )

    while len(sessions) >= MAX_ACTIVE_SESSIONS:
        sessions.popitem(last=False)

    sessions[route_id] = NavigationSession(
        route_id=route_id,
        map_name=req.map_name,
        follower=follower,
        tracker=tracker,
        latest_solver_stats=plan.solver_diagnostics,
        traveled_path=[[round(float(req.origin[0]), 2), round(float(req.origin[1]), 2)]],
        alternate_paths=[
            [[pt[0], pt[1]] for pt in alt] for alt in plan.alternate_polylines
        ],
    )

    return PlanRouteResponse(
        status="SUCCESS",
        route_id=route_id,
        map_name=req.map_name,
        origin=list(plan.start_location[:3]),
        destination=list(plan.destination_location[:3]),
        total_distance_m=plan.total_distance_m,
        waypoint_count=len(plan.waypoints),
        waypoints=_serialize_waypoints(plan.waypoints),
        maneuvers=[str(m) for m in plan.road_options],
        solver_stats=plan.solver_diagnostics,
    )


@app.post("/set_destination", response_model=PlanRouteResponse)
def set_destination(req: SetDestinationRequest):
    """Dynamically updates destination from tapped map coordinates (snapped to nearest road)."""
    session = _get_target_session(req.route_id)

    cur_x = session.tracker.x
    cur_y = session.tracker.y
    cur_yaw = session.tracker.heading_yaw_deg
    target_dest = tuple(float(value) for value in req.destination[:3])

    plan = router.plan_route(
        map_name=session.map_name,
        origin=(cur_x, cur_y),
        destination=target_dest,
        origin_heading=cur_yaw,
        origin_z=session.tracker.z,
    )
    if not plan.success:
        raise HTTPException(status_code=400, detail=plan.error_message or "Could not plan to selected point")

    session.awaiting_destination = False
    session.follower.set_route(plan)
    session.tracker.set_destination(plan.destination_location)
    session.tracker.set_planned_distance(plan.total_distance_m)
    session.tracker.driven_distance_m = 0.0

    serialized = _serialize_waypoints(plan.waypoints)
    session.pending_replan_waypoints = serialized
    session.pending_new_destination = list(plan.destination_location[:3])
    session.latest_maneuver = str(plan.road_options[0]) if plan.road_options else "LANEFOLLOW"
    session.latest_solver_stats = plan.solver_diagnostics
    session.traveled_path = [[round(float(cur_x), 2), round(float(cur_y), 2)]]
    session.alternate_paths = [
        [[pt[0], pt[1]] for pt in alt] for alt in plan.alternate_polylines
    ]

    return PlanRouteResponse(
        status="SUCCESS",
        route_id=session.route_id,
        map_name=session.map_name,
        origin=list(plan.start_location[:3]),
        destination=list(plan.destination_location[:3]),
        total_distance_m=plan.total_distance_m,
        waypoint_count=len(plan.waypoints),
        waypoints=serialized,
        maneuvers=[str(m) for m in plan.road_options],
        solver_stats=plan.solver_diagnostics,
    )


def _replan_active_sessions_for_obstacles() -> int:
    replanned = 0
    for session in sessions.values():
        if session.awaiting_destination or session.follower.destination is None:
            continue
        if session.follower.state == NavigationState.ARRIVED:
            continue
        plan = router.plan_route(
            map_name=session.map_name,
            origin=(session.tracker.x, session.tracker.y),
            destination=session.follower.destination,
            origin_heading=session.tracker.heading_yaw_deg,
            origin_z=session.tracker.z,
        )
        if plan.success:
            session.follower.set_route(plan)
            session.tracker.set_planned_distance(plan.total_distance_m)
            session.pending_replan_waypoints = _serialize_waypoints(plan.waypoints)
            session.pending_new_destination = list(plan.destination_location[:3])
            session.latest_solver_stats = plan.solver_diagnostics
            session.alternate_paths = [
                [[pt[0], pt[1]] for pt in alt] for alt in plan.alternate_polylines
            ]
            replanned += 1
    return replanned


@app.get("/obstacles")
def list_obstacles() -> Dict[str, Any]:
    return {"obstacles": [asdict(o) for o in router.list_obstacles()]}


@app.post("/obstacles")
def add_obstacle(req: ObstacleRequest) -> Dict[str, Any]:
    """Injects a dynamic obstacle/hazard and replans affected routes."""
    obs_id = req.obstacle_id or f"obs_{uuid.uuid4().hex[:8]}"
    obs = DynamicObstacle(
        obstacle_id=obs_id,
        x=float(req.x),
        y=float(req.y),
        radius_m=float(req.radius_m),
        penalty_factor=float(req.penalty_factor),
    )
    router.add_obstacle(obs)
    replanned = _replan_active_sessions_for_obstacles() if req.replan_active else 0
    return {
        "status": "OK",
        "obstacle": asdict(obs),
        "active_obstacles": len(router.list_obstacles()),
        "replanned_sessions": replanned,
    }


@app.delete("/obstacles")
def clear_obstacles(replan_active: bool = True) -> Dict[str, Any]:
    """Clears dynamic obstacles and replans active routes."""
    router.clear_obstacles()
    replanned = _replan_active_sessions_for_obstacles() if replan_active else 0
    return {
        "status": "OK",
        "active_obstacles": 0,
        "replanned_sessions": replanned,
    }


@app.post("/navigation/step", response_model=StepNavigationResponse)
def step_navigation(req: StepNavigationRequest):
    session = sessions.get(req.route_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Unknown route_id: {req.route_id}")

    sessions.move_to_end(req.route_id)

    if session.awaiting_destination:
        session.tracker.update(
            current_location=(
                req.x,
                req.y,
                req.z if req.z is not None else session.tracker.z,
            ),
            current_speed_kmh=req.speed_kmh,
            heading_yaw_deg=req.yaw_deg,
        )
        return StepNavigationResponse(
            route_id=req.route_id,
            nav_steer=0.0,
            throttle_hint=0.0,
            brake_hint=1.0,
            target_speed_kmh=0.0,
            maneuver="SELECT DEST",
            nav_state="AWAITING_DESTINATION",
            remaining_distance_m=0.0,
            route_progress_pct=0.0,
            needs_replan=False,
        )

    steer, throttle, brake, needs_replan = session.follower.step(
        current_x=req.x,
        current_y=req.y,
        current_yaw_deg=req.yaw_deg,
        speed_kmh=req.speed_kmh,
        delta_s=req.delta_s,
        failsafe_blocked=req.failsafe_blocked,
        current_z=req.z if req.z is not None else session.tracker.z,
    )

    new_waypoints = None
    new_destination = None

    if session.pending_replan_waypoints is not None:
        needs_replan = True
        new_waypoints = session.pending_replan_waypoints
        new_destination = session.pending_new_destination
        session.pending_replan_waypoints = None
        session.pending_new_destination = None
    elif needs_replan and session.follower.destination is not None:
        replan = router.plan_route(
            map_name=session.map_name,
            origin=(req.x, req.y),
            destination=session.follower.destination,
            origin_heading=req.yaw_deg,
            origin_z=req.z if req.z is not None else session.tracker.z,
        )
        if replan.success:
            session.follower.set_route(replan)
            session.tracker.set_planned_distance(replan.total_distance_m)
            session.latest_solver_stats = replan.solver_diagnostics
            session.alternate_paths = [
                [[pt[0], pt[1]] for pt in alt] for alt in replan.alternate_polylines
            ]
            new_waypoints = _serialize_waypoints(replan.waypoints)

    session.tracker.update(
        current_location=(
            req.x,
            req.y,
            req.z if req.z is not None else session.tracker.z,
        ),
        current_speed_kmh=req.speed_kmh,
        heading_yaw_deg=req.yaw_deg,
    )
    if not session.traveled_path or math.hypot(
        req.x - session.traveled_path[-1][0],
        req.y - session.traveled_path[-1][1],
    ) >= 0.5:
        session.traveled_path.append([round(float(req.x), 2), round(float(req.y), 2)])
        if len(session.traveled_path) > 2000:
            session.traveled_path.pop(0)

    maneuver = (
        "ARRIVED"
        if session.follower.state == NavigationState.ARRIVED
        else infer_maneuver(session.follower.waypoints, session.follower.current_index)
    )
    session.latest_maneuver = maneuver

    return StepNavigationResponse(
        route_id=req.route_id,
        nav_steer=round(steer, 4),
        throttle_hint=round(throttle, 4),
        brake_hint=round(brake, 4),
        target_speed_kmh=round(session.follower.cruise_speed_kmh, 1),
        maneuver=maneuver,
        nav_state=session.follower.state.value,
        remaining_distance_m=round(session.follower.remaining_distance_m, 2),
        route_progress_pct=round(session.tracker.route_progress_pct, 1),
        needs_replan=needs_replan,
        new_waypoints=new_waypoints,
        new_destination=new_destination,
    )


@app.get("/telemetry/latest")
def get_latest_telemetry() -> Dict:
    if not sessions:
        return {"active": False}
    last_key = next(reversed(sessions))
    session = sessions[last_key]
    data = session.tracker.get_telemetry()
    data["active"] = True
    data["route_id"] = session.route_id
    data["map_name"] = session.map_name
    data["nav_state"] = "AWAITING_DESTINATION" if session.awaiting_destination else session.follower.state.value
    data["maneuver"] = session.latest_maneuver
    data["remaining_distance_m"] = round(session.follower.remaining_distance_m, 2)
    data["destination"] = list(session.follower.destination) if session.follower.destination else None
    data["polyline_2d"] = session.follower.polyline_2d
    data["traveled_path"] = session.traveled_path
    data["alternate_paths"] = session.alternate_paths
    data["algorithm"] = ROUTING_ALGORITHM
    data["solver_stats"] = session.latest_solver_stats
    data["obstacles"] = [asdict(o) for o in router.list_obstacles()]
    return data


@app.get("/telemetry/{route_id}")
def get_telemetry(route_id: str) -> Dict:
    session = sessions.get(route_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Unknown route_id: {route_id}")
    data = session.tracker.get_telemetry()
    data["nav_state"] = session.follower.state.value
    data["maneuver"] = session.latest_maneuver
    data["remaining_distance_m"] = round(session.follower.remaining_distance_m, 2)
    return data
