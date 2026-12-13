"""Offline Road-Cache Router for Edge Node 2 (Dynamic Physarum Solver).

Builds a lightweight topological road graph from config/*_roads_cache.json on demand
(keeping only one map graph + Dynamic Physarum Solver in RAM at a time) and produces
RoutePlan objects fully compatible with RouteFollower.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from CARLA.EdgeNodeCar.CAR.navigation.physarum_solver import (
    DynamicObstacle,
    DynamicPhysarumSolver,
    PhysarumConfig,
    PhysarumDiagnostics,
)
from CARLA.EdgeNodeCar.CAR.navigation.router import RoutePlan

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@dataclass
class EdgeLocation:
    x: float
    y: float
    z: float = 0.5


@dataclass
class EdgeRotation:
    yaw: float
    pitch: float = 0.0
    roll: float = 0.0


class EdgeTransform:
    """Lightweight CARLA-compatible Transform for RouteFollower."""

    __slots__ = ("location", "rotation")

    def __init__(self, x: float, y: float, yaw: float, z: float = 0.5):
        self.location = EdgeLocation(x=x, y=y, z=z)
        self.rotation = EdgeRotation(yaw=yaw)

    def get_forward_vector(self) -> EdgeLocation:
        rad = math.radians(self.rotation.yaw)
        return EdgeLocation(x=math.cos(rad), y=math.sin(rad), z=0.0)

    def get_right_vector(self) -> EdgeLocation:
        rad = math.radians(self.rotation.yaw + 90.0)
        return EdgeLocation(x=math.cos(rad), y=math.sin(rad), z=0.0)


class EdgeWaypoint:
    """Lightweight CARLA-compatible Waypoint for RouteFollower."""

    __slots__ = ("transform",)

    def __init__(self, x: float, y: float, yaw: float, z: float = 0.5):
        self.transform = EdgeTransform(x=x, y=y, yaw=yaw, z=z)


def _snap(coord: float, grid: float = 2.0) -> float:
    return round(coord / grid) * grid


def infer_maneuver(waypoints: List[EdgeWaypoint], idx: int, lookahead_steps: int = 4) -> str:
    """Infers a high-level maneuver label at waypoint index `idx`."""
    if not waypoints or idx >= len(waypoints) - 1:
        return "ARRIVED"
    ahead_idx = min(len(waypoints) - 1, idx + lookahead_steps)
    yaw_now = waypoints[idx].transform.rotation.yaw
    yaw_ahead = waypoints[ahead_idx].transform.rotation.yaw
    diff = (yaw_ahead - yaw_now + 180.0) % 360.0 - 180.0
    if diff > 22.0:
        return "RIGHT"
    if diff < -22.0:
        return "LEFT"
    return "LANEFOLLOW"


class OfflineCacheRouter:
    """Memory-frugal Dynamic Physarum router backed by config/*_roads_cache.json.

    Keeps at most one map's NetworkX graph and DynamicPhysarumSolver in memory at a time.
    """

    def __init__(
        self,
        config_dir: Optional[Path] = None,
        snap_grid_m: float = 2.0,
        physarum_config: Optional[PhysarumConfig] = None,
    ):
        self.config_dir = Path(config_dir) if config_dir else DEFAULT_CONFIG_DIR
        self.snap_grid_m = max(0.5, float(snap_grid_m))
        self.physarum_config = physarum_config or PhysarumConfig()
        self._cached_map_key: Optional[str] = None
        self._cached_graph: Optional[nx.Graph] = None
        self._cached_solver: Optional[DynamicPhysarumSolver] = None
        self._cached_bounds: Dict[str, float] = {}
        self._pending_obstacles: Dict[str, DynamicObstacle] = {}
        self.last_diagnostics: Optional[PhysarumDiagnostics] = None

    @staticmethod
    def normalize_map_key(map_name: str) -> str:
        clean = map_name.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        key = clean.lower().replace("_opt", "")
        if key != "town04":
            raise ValueError(f"Only Town04 is supported (got '{map_name}')")
        return key

    def list_supported_maps(self) -> List[str]:
        if (self.config_dir / "town04_roads_cache.json").is_file() or (
            self.config_dir / "town04_opt_roads_cache.json"
        ).is_file():
            return ["Town04"]
        return []

    def _load_map_graph(self, map_name: str) -> Tuple[nx.Graph, Dict[str, float]]:
        key = self.normalize_map_key(map_name)
        if (
            self._cached_map_key == key
            and self._cached_graph is not None
            and self._cached_solver is not None
        ):
            return self._cached_graph, self._cached_bounds

        cache_file = self.config_dir / f"{key}_roads_cache.json"
        if not cache_file.is_file():
            cache_file = self.config_dir / f"{key}_opt_roads_cache.json"
        if not cache_file.is_file():
            raise FileNotFoundError(f"Road cache not found for map '{map_name}' in {self.config_dir}")

        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        roads = data.get("roads", [])
        if not roads or data.get("format_version") != 2:
            raise ValueError(
                f"Road cache for '{map_name}' has no elevation data; "
                "regenerate it from the live CARLA map"
            )

        graph = nx.Graph()
        cell_points: Dict[Tuple[float, float], set[Tuple[float, float, float]]] = defaultdict(set)
        grid = self.snap_grid_m
        for index, segment in enumerate(roads):
            if not isinstance(segment, (list, tuple)) or len(segment) < 2:
                raise ValueError(f"Road cache segment {index} is malformed")
            start, end = segment[0], segment[1]
            if len(start) < 3 or len(end) < 3:
                raise ValueError(
                    f"Road cache segment {index} has no elevation; "
                    "regenerate it from the live CARLA map"
                )
            a = tuple(round(float(value), 2) for value in start[:3])
            b = tuple(round(float(value), 2) for value in end[:3])
            if a == b:
                continue
            graph.add_edge(a, b, weight=math.dist(a, b))
            cell_points[(_snap(a[0], grid), _snap(a[1], grid))].add(a)
            cell_points[(_snap(b[0], grid), _snap(b[1], grid))].add(b)

        connector_edges = 0
        for points in cell_points.values():
            remaining = set(points)
            while remaining:
                seed = min(remaining)
                level_points = {
                    point for point in remaining
                    if abs(point[2] - seed[2]) <= 0.25
                }
                remaining.difference_update(level_points)
                if len(level_points) < 2:
                    continue
                anchor = min(level_points)
                for point in level_points:
                    if point == anchor or graph.has_edge(anchor, point):
                        continue
                    graph.add_edge(
                        anchor,
                        point,
                        weight=math.dist(anchor, point),
                        connector=True,
                    )
                    connector_edges += 1

        if graph.number_of_nodes() == 0:
            raise ValueError(f"Road graph for '{map_name}' is empty")
        if not nx.is_connected(graph):
            raise ValueError(
                f"Elevation-aware road graph for '{map_name}' has "
                f"{nx.number_connected_components(graph)} disconnected components"
            )
        graph.graph["connector_edges"] = connector_edges

        solver = DynamicPhysarumSolver(graph, config=self.physarum_config)
        if self._pending_obstacles:
            solver.set_obstacles(list(self._pending_obstacles.values()))

        # Evict previous map graph & solver immediately to keep RAM usage minimal
        self._cached_map_key = key
        self._cached_graph = graph
        self._cached_solver = solver
        self._cached_bounds = data.get("bounds", {})
        return self._cached_graph, self._cached_bounds

    # ------------------------------------------------------------------
    # Dynamic Obstacle API for Slime Mold Adaptation
    # ------------------------------------------------------------------
    def add_obstacle(self, obstacle: DynamicObstacle) -> None:
        self._pending_obstacles[obstacle.obstacle_id] = obstacle
        if self._cached_solver is not None:
            self._cached_solver.add_obstacle(obstacle)

    def remove_obstacle(self, obstacle_id: str) -> bool:
        removed = self._pending_obstacles.pop(obstacle_id, None) is not None
        if self._cached_solver is not None:
            self._cached_solver.remove_obstacle(obstacle_id)
        return removed

    def clear_obstacles(self) -> None:
        self._pending_obstacles.clear()
        if self._cached_solver is not None:
            self._cached_solver.clear_obstacles()

    def list_obstacles(self) -> List[DynamicObstacle]:
        return list(self._pending_obstacles.values())

    def get_map_roads_payload(self, map_name: str, max_segments: int = 3500) -> Dict[str, Any]:
        """Returns map bounds and road segments for browser/mobile canvas rendering."""
        key = self.normalize_map_key(map_name)
        cache_file = self.config_dir / f"{key}_roads_cache.json"
        if not cache_file.is_file():
            cache_file = self.config_dir / f"{key}_opt_roads_cache.json"
        if not cache_file.is_file():
            raise FileNotFoundError(f"Road cache not found for map '{map_name}' in {self.config_dir}")

        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        roads = data.get("roads", [])
        if len(roads) > max_segments:
            step = max(1, len(roads) // max_segments)
            roads = roads[::step]

        return {
            "map_name": map_name,
            "bounds": data.get("bounds", {}),
            "roads": roads,
        }

    def pick_random_destination(
        self,
        map_name: str,
        origin: Tuple[float, ...],
        min_distance_m: float = 25.0,
    ) -> Tuple[float, float, float]:
        """Picks a random reachable road node at least `min_distance_m` away from `origin`."""
        graph, _ = self._load_map_graph(map_name)
        nodes = list(graph.nodes)
        if not nodes:
            raise RuntimeError(f"Road graph for {map_name} is empty")
        start_node = self._nearest_node(nodes, origin)
        reachable = list(nx.node_connected_component(graph, start_node))
        far_nodes = [
            n for n in reachable
            if math.dist(n, start_node) >= min_distance_m
        ]
        choice = random.choice(far_nodes if far_nodes else reachable)
        return tuple(float(value) for value in choice)

    @staticmethod
    def _nearest_node(
        nodes: List[Tuple[float, float, float]],
        point: Tuple[float, ...],
        fallback_z: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        target = (
            float(point[0]),
            float(point[1]),
            float(point[2]) if len(point) > 2 else float(fallback_z or 0.0),
        )
        return min(nodes, key=lambda node: math.dist(node, target))

    def _default_destination(
        self,
        map_name: str,
        graph: nx.Graph,
        start_node: Tuple[float, float, float],
    ) -> Tuple[float, float, float]:
        key = self.normalize_map_key(map_name)
        route_file = self.config_dir / f"route_{key}.json"
        if route_file.is_file():
            with open(route_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            dest_d = data.get("destination", {})
            if "x" in dest_d and "y" in dest_d:
                cand = (float(dest_d["x"]), float(dest_d["y"]))
                if math.hypot(cand[0] - start_node[0], cand[1] - start_node[1]) >= 10.0:
                    return self._nearest_node(list(graph.nodes), cand, start_node[2])

        component = list(nx.node_connected_component(graph, start_node))
        far_node = max(
            component,
            key=lambda n: math.dist(n, start_node),
        )
        return tuple(float(value) for value in far_node)

    def plan_route(
        self,
        map_name: str,
        origin: Tuple[float, ...],
        destination: Optional[Tuple[float, ...]] = None,
        origin_heading: Optional[float] = None,
        warm_start: bool = True,
    ) -> RoutePlan:
        """Plans a road-following route using the Dynamic Physarum Solver."""
        try:
            graph, _ = self._load_map_graph(map_name)
        except Exception as exc:
            return RoutePlan(
                success=False,
                total_distance_m=0.0,
                waypoints=[],
                road_options=[],
                polyline_2d=[],
                start_location=tuple(float(value) for value in origin[:3]),
                destination_location=(0.0, 0.0, 0.0),
                error_message=str(exc),
            )

        nodes = list(graph.nodes)
        if not nodes or self._cached_solver is None:
            return RoutePlan(
                success=False,
                total_distance_m=0.0,
                waypoints=[],
                road_options=[],
                polyline_2d=[],
                start_location=tuple(float(value) for value in origin[:3]),
                destination_location=(0.0, 0.0, 0.0),
                error_message=f"Road graph for {map_name} is empty",
            )

        start_node = self._nearest_node(nodes, origin)

        if destination is None:
            dest_point = self._default_destination(map_name, graph, start_node)
        else:
            dest_point = tuple(float(value) for value in destination[:3])

        reachable = list(nx.node_connected_component(graph, start_node))
        dest_node = self._nearest_node(reachable, dest_point, start_node[2])

        result = self._cached_solver.solve(
            start_node=start_node,
            dest_node=dest_node,
            warm_start=warm_start,
        )
        self.last_diagnostics = result.diagnostics
        diag_dict = asdict(result.diagnostics)

        if not result.success:
            return RoutePlan(
                success=False,
                total_distance_m=0.0,
                waypoints=[],
                road_options=[],
                polyline_2d=[],
                start_location=start_node,
                destination_location=dest_node,
                error_message=result.error_message,
                solver_diagnostics=diag_dict,
            )

        path = result.path
        waypoints: List[EdgeWaypoint] = []
        polyline_2d: List[Tuple[float, float]] = []
        total_dist = 0.0
        default_yaw = float(origin_heading) if origin_heading is not None else 0.0

        for i, pt in enumerate(path):
            if i < len(path) - 1:
                nxt = path[i + 1]
                yaw = math.degrees(math.atan2(nxt[1] - pt[1], nxt[0] - pt[0]))
                total_dist += graph[pt][nxt]["weight"]
            elif waypoints:
                yaw = waypoints[-1].transform.rotation.yaw
            else:
                yaw = default_yaw

            waypoints.append(
                EdgeWaypoint(
                    x=float(pt[0]),
                    y=float(pt[1]),
                    yaw=round(yaw, 2),
                    z=float(pt[2]),
                )
            )
            polyline_2d.append((round(float(pt[0]), 2), round(float(pt[1]), 2)))

        road_options = [infer_maneuver(waypoints, i) for i in range(len(waypoints))]

        return RoutePlan(
            success=True,
            total_distance_m=round(total_dist, 1),
            waypoints=waypoints,
            road_options=road_options,
            polyline_2d=polyline_2d,
            start_location=tuple(round(float(value), 2) for value in start_node),
            destination_location=tuple(round(float(value), 2) for value in dest_node),
            solver_diagnostics=diag_dict,
        )
