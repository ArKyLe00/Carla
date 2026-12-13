"""Road Graph Router and Route Planning Adapter (forward-only weighted routing).

Computes adaptive road routes from the vehicle's current position to a selected
destination using weighted Dijkstra over directed road
topology caches, with zero dependency on CARLA's A* GlobalRoutePlanner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class RoutePlan:
    """Holds a validated road route from origin to destination."""

    success: bool
    total_distance_m: float
    waypoints: List[Any]
    road_options: List[Any]
    polyline_2d: List[Tuple[float, float]]
    start_location: Tuple[float, ...]
    destination_location: Tuple[float, ...]
    error_message: str = ""
    solver_diagnostics: Optional[Dict[str, Any]] = None


class RoadRouter:
    """Local fallback road router preserving road-cache driving direction."""

    def __init__(self, world_map: Any = None, resolution_m: float = 2.0):
        from CARLA.EdgeNodeCar.CAR.navigation.offline_router import OfflineCacheRouter

        self.world_map = world_map
        self.resolution_m = max(0.5, float(resolution_m))
        self.map_name = getattr(world_map, "name", None) or "Town04"
        self._offline_router = OfflineCacheRouter(snap_grid_m=self.resolution_m)

    @staticmethod
    def _to_xyz(location: Tuple[float, ...] | Any) -> Tuple[float, ...]:
        if isinstance(location, (tuple, list)):
            return tuple(float(value) for value in location[:3])
        values = (
            float(location.x),
            float(location.y),
            float(getattr(location, "z", 0.0)),
        )
        return values

    def plan_route(
        self,
        origin: Tuple[float, ...] | Any,
        destination: Tuple[float, ...] | Any,
        origin_heading: Optional[float] = None,
    ) -> RoutePlan:
        """Calculates a forward-only road route between origin and destination."""
        return self._offline_router.plan_route(
            map_name=self.map_name,
            origin=self._to_xyz(origin),
            destination=self._to_xyz(destination) if destination is not None else None,
            origin_heading=origin_heading,
        )

    def add_obstacle(
        self,
        obstacle_id: str,
        x: float,
        y: float,
        radius_m: float,
        penalty_factor: float = 1000.0,
    ) -> None:
        from CARLA.EdgeNodeCar.CAR.navigation.physarum_solver import DynamicObstacle

        self._offline_router.add_obstacle(
            DynamicObstacle(
                obstacle_id=obstacle_id,
                x=float(x),
                y=float(y),
                radius_m=float(radius_m),
                penalty_factor=float(penalty_factor),
            )
        )


def check_route_departure(
    current_x: float,
    current_y: float,
    route_polyline: List[Tuple[float, float]],
    current_index: int = 0,
    search_ahead: int = 25,
) -> Tuple[bool, float, int]:
    """Calculates cross-track departure from the active route segment.

    Returns:
        (is_off_route, min_distance_m, closest_waypoint_index)
    """
    if not route_polyline:
        return False, 0.0, 0

    start_idx = max(0, current_index - 3)
    end_idx = min(len(route_polyline), current_index + search_ahead)

    min_dist_sq = float("inf")
    closest_idx = current_index

    for i in range(start_idx, end_idx):
        pt = route_polyline[i]
        d_sq = (pt[0] - current_x) ** 2 + (pt[1] - current_y) ** 2
        if d_sq < min_dist_sq:
            min_dist_sq = d_sq
            closest_idx = i

    min_dist = math.sqrt(min_dist_sq)
    is_off_route = min_dist > 4.5

    return is_off_route, min_dist, closest_idx
