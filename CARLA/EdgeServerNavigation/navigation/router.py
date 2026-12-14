"""Route Plan Data Structures and Departure Detection for Edge Navigation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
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
    alternate_polylines: List[List[Tuple[float, float]]] = field(default_factory=list)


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
