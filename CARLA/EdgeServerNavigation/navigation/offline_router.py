"""Offline Road-Cache Router for EdgeServerNavigation (forward-only weighted routing).

Reconstructs a connected graph from config/*_roads_cache.json on demand,
preserving source coordinates and charging explicit distances for graph connectors.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from navigation.physarum_solver import DynamicObstacle
from navigation.router import RoutePlan

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
ROUTING_ALGORITHM = "Forward-Only Weighted Dijkstra"
MAX_CONNECTOR_TURN_DEG = 105.0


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


def _point_to_segment_dist_sq(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    abx = bx - ax
    aby = by - ay
    denom = abx * abx + aby * aby
    if denom <= 1e-12:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
    cx = ax + t * abx
    cy = ay + t * aby
    return (px - cx) ** 2 + (py - cy) ** 2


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
    """Exact weighted router backed by config/*_roads_cache.json.

    Keeps at most one reconstructed NetworkX road graph in RAM at a time.
    """

    def __init__(
        self,
        config_dir: Optional[Path] = None,
        snap_grid_m: float = 2.0,
    ):
        self.config_dir = Path(config_dir) if config_dir else DEFAULT_CONFIG_DIR
        self.snap_grid_m = max(0.5, float(snap_grid_m))
        self._cached_map_key: Optional[str] = None
        self._cached_graph: Optional[nx.DiGraph] = None
        self._cached_bounds: Dict[str, float] = {}
        self._pending_obstacles: Dict[str, DynamicObstacle] = {}
        self.last_diagnostics: Optional[Dict[str, Any]] = None

    def _cache_path(self, key: str) -> Path:
        cache_file = self.config_dir / f"{key}_roads_cache.json"
        if cache_file.is_file():
            return cache_file
        cache_file = self.config_dir / f"{key}_opt_roads_cache.json"
        if cache_file.is_file():
            return cache_file
        raise FileNotFoundError(f"Road cache not found for map '{key}' in {self.config_dir}")

    @staticmethod
    def _validated_bounds(bounds: Any, map_name: str) -> Dict[str, float]:
        bound_keys = ("min_x", "max_x", "min_y", "max_y")
        if not isinstance(bounds, dict) or any(name not in bounds for name in bound_keys):
            raise ValueError(f"Road cache for '{map_name}' has invalid map bounds")
        try:
            parsed = {name: float(bounds[name]) for name in bound_keys}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Road cache for '{map_name}' has invalid map bounds") from exc
        if not all(math.isfinite(value) for value in parsed.values()):
            raise ValueError(f"Road cache for '{map_name}' has non-finite map bounds")
        if parsed["min_x"] >= parsed["max_x"] or parsed["min_y"] >= parsed["max_y"]:
            raise ValueError(f"Road cache for '{map_name}' has inverted map bounds")
        return parsed

    @staticmethod
    def normalize_map_key(map_name: str) -> str:
        clean = map_name.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        key = clean.lower()
        if key == "town04_opt":
            key = "town04"
        if key not in {
            "town01",
            "town01_opt",
            "town02",
            "town02_opt",
            "town04",
        }:
            raise ValueError(
                "Supported maps are Town01, Town01_Opt, Town02, Town02_Opt, "
                f"and Town04 (got '{map_name}')"
            )
        return key

    def list_supported_maps(self) -> List[str]:
        candidates = (
            ("Town01", "town01"),
            ("Town01_Opt", "town01_opt"),
            ("Town02", "town02"),
            ("Town02_Opt", "town02_opt"),
            ("Town04", "town04"),
        )
        return [
            name for name, key in candidates
            if (
                (self.config_dir / f"{key}_roads_cache.json").is_file()
                or (
                    key == "town04"
                    and (self.config_dir / "town04_opt_roads_cache.json").is_file()
                )
            )
        ]

    def _load_map_graph(self, map_name: str) -> Tuple[nx.DiGraph, Dict[str, float]]:
        key = self.normalize_map_key(map_name)
        if (
            self._cached_map_key == key
            and self._cached_graph is not None
        ):
            return self._cached_graph, self._cached_bounds

        cache_file = self._cache_path(key)
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        roads = data.get("roads")
        if not isinstance(roads, list) or not roads:
            raise ValueError(f"Road cache for '{map_name}' has no road segments")
        if data.get("roads_count") not in (None, len(roads)):
            raise ValueError(
                f"Road cache for '{map_name}' reports {data['roads_count']} segments "
                f"but contains {len(roads)}"
            )
        if data.get("format_version") != 2:
            raise ValueError(
                f"Road cache for '{map_name}' is not elevation-aware; "
                "regenerate it from the live CARLA map"
            )

        cached_map = data.get("map")
        if cached_map and self.normalize_map_key(cached_map) != key:
            raise ValueError(
                f"Road cache is for '{cached_map}', not '{map_name}'"
            )
        bounds = self._validated_bounds(data.get("bounds"), map_name)

        graph = nx.DiGraph()
        grid = self.snap_grid_m
        cell_starts: Dict[Tuple[float, float], set[Tuple[float, float, float]]] = defaultdict(set)
        cell_ends: Dict[Tuple[float, float], set[Tuple[float, float, float]]] = defaultdict(set)
        incoming_headings: Dict[Tuple[float, float, float], List[float]] = defaultdict(list)
        outgoing_headings: Dict[Tuple[float, float, float], List[float]] = defaultdict(list)
        for index, seg in enumerate(roads):
            if not isinstance(seg, (list, tuple)) or len(seg) < 2:
                raise ValueError(f"Road cache segment {index} is malformed")
            try:
                if len(seg[0]) < 3 or len(seg[1]) < 3:
                    raise ValueError(
                        f"Road cache segment {index} has no elevation; "
                        "regenerate it from the live CARLA map"
                    )
                n1 = tuple(float(value) for value in seg[0][:3])
                n2 = tuple(float(value) for value in seg[1][:3])
            except (TypeError, ValueError, IndexError) as exc:
                raise ValueError(f"Road cache segment {index} has invalid coordinates") from exc
            if not all(math.isfinite(coord) for coord in (*n1, *n2)):
                raise ValueError(f"Road cache segment {index} has non-finite coordinates")
            if n1 != n2:
                graph.add_edge(n1, n2, weight=math.dist(n1, n2))
                start_cell = (_snap(n1[0], grid), _snap(n1[1], grid))
                end_cell = (_snap(n2[0], grid), _snap(n2[1], grid))
                cell_starts[start_cell].add(n1)
                cell_ends[end_cell].add(n2)
                heading = math.atan2(n2[1] - n1[1], n2[0] - n1[0])
                outgoing_headings[n1].append(heading)
                incoming_headings[n2].append(heading)

        connector_edges = 0
        max_connector_distance = math.sqrt(2.0) * grid + 1e-6
        for cell in cell_starts.keys() | cell_ends.keys():
            remaining = cell_starts[cell] | cell_ends[cell]
            while remaining:
                seed = min(remaining)
                level_points = {
                    point for point in remaining
                    if abs(point[2] - seed[2]) <= 0.25
                }
                remaining.difference_update(level_points)
                incoming = cell_ends[cell] & level_points
                outgoing = cell_starts[cell] & level_points
                for start in sorted(incoming):
                    for end in sorted(outgoing):
                        if (
                            start == end
                            or graph.has_edge(start, end)
                            or math.dist(start, end) > max_connector_distance
                        ):
                            continue
                        turn = min(
                            abs((math.degrees(in_heading - out_heading) + 180.0) % 360.0 - 180.0)
                            for in_heading in incoming_headings[start]
                            for out_heading in outgoing_headings[end]
                        )
                        if turn > MAX_CONNECTOR_TURN_DEG:
                            continue
                        graph.add_edge(
                            start,
                            end,
                            weight=math.dist(start, end),
                            connector=True,
                        )
                        connector_edges += 1

        if graph.number_of_nodes() == 0:
            raise ValueError(f"Road graph for '{map_name}' is empty")
        component_count = nx.number_weakly_connected_components(graph)
        if component_count != 1:
            raise ValueError(
                f"Directed road graph for '{map_name}' has "
                f"{component_count} weakly connected components"
            )
        graph.graph["connector_edges"] = connector_edges

        # Evict the previous map graph immediately to keep RAM usage minimal.
        self._cached_map_key = key
        self._cached_graph = graph
        self._cached_bounds = bounds
        return self._cached_graph, self._cached_bounds

    # ------------------------------------------------------------------
    # Dynamic obstacle API
    # ------------------------------------------------------------------
    def add_obstacle(self, obstacle: DynamicObstacle) -> None:
        self._pending_obstacles[obstacle.obstacle_id] = obstacle

    def remove_obstacle(self, obstacle_id: str) -> bool:
        return self._pending_obstacles.pop(obstacle_id, None) is not None

    def clear_obstacles(self) -> None:
        self._pending_obstacles.clear()

    def list_obstacles(self) -> List[DynamicObstacle]:
        return list(self._pending_obstacles.values())

    def _edge_cost(self, a: Tuple[float, ...], b: Tuple[float, ...], edge: Dict[str, Any]) -> float:
        base_cost = float(edge["weight"])
        penalty = 1.0
        for obstacle in self._pending_obstacles.values():
            radius = max(0.5, float(obstacle.radius_m))
            if _point_to_segment_dist_sq(
                float(obstacle.x),
                float(obstacle.y),
                a[0],
                a[1],
                b[0],
                b[1],
            ) <= radius * radius:
                penalty = max(penalty, float(obstacle.penalty_factor))
        return base_cost * penalty

    def get_map_roads_payload(self, map_name: str) -> Dict[str, Any]:
        """Returns map bounds and road segments for browser/mobile canvas rendering."""
        key = self.normalize_map_key(map_name)
        cache_file = self._cache_path(key)
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        roads = data.get("roads", [])
        if data.get("format_version") != 2:
            raise ValueError(
                f"Road cache for '{map_name}' is not elevation-aware; "
                "regenerate it from the live CARLA map"
            )
        if not isinstance(roads, list) or not roads:
            raise ValueError(f"Road cache for '{map_name}' has no road segments")
        if data.get("roads_count") not in (None, len(roads)):
            raise ValueError(f"Road cache for '{map_name}' has an incorrect segment count")
        cached_map = data.get("map")
        if cached_map and self.normalize_map_key(cached_map) != key:
            raise ValueError(f"Road cache is for '{cached_map}', not '{map_name}'")

        return {
            "map_name": map_name,
            "bounds": self._validated_bounds(data.get("bounds"), map_name),
            "roads_count": len(roads),
            "format_version": 2,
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
        start_node = self._nearest_start_node(graph, origin)
        reachable = {start_node, *nx.descendants(graph, start_node)}
        far_nodes = [
            n for n in reachable
            if math.dist(n, start_node) >= min_distance_m
        ]
        choice = random.choice(far_nodes if far_nodes else list(reachable))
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

    def _nearest_start_node(
        self,
        graph: nx.DiGraph,
        point: Tuple[float, ...],
        heading_deg: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        target = (
            float(point[0]),
            float(point[1]),
            float(point[2]) if len(point) > 2 else 0.0,
        )
        candidates = [node for node in graph if graph.out_degree(node) > 0]
        if not candidates:
            raise ValueError("The road graph has no forward-driving segments")
        distances = {node: math.dist(node, target) for node in candidates}
        closest_distance = min(distances.values())
        nearby = [
            node for node in candidates
            if distances[node] <= closest_distance + max(4.0, 2.0 * self.snap_grid_m)
        ]
        if heading_deg is None:
            return min(nearby, key=lambda node: (distances[node], node))

        heading_rad = math.radians(float(heading_deg))

        def alignment_cost(
            node: Tuple[float, float, float],
        ) -> Tuple[float, float, Tuple[float, float, float]]:
            headings = [
                math.atan2(next_node[1] - node[1], next_node[0] - node[0])
                for next_node, edge in graph[node].items()
                if not edge.get("connector")
            ]
            if not headings:
                headings = [
                    math.atan2(next_node[1] - node[1], next_node[0] - node[0])
                    for next_node in graph.successors(node)
                ]
            angle = min(
                abs((math.degrees(candidate - heading_rad) + 180.0) % 360.0 - 180.0)
                for candidate in headings
            ) if headings else 0.0
            return distances[node] + 6.0 * angle / 180.0, distances[node], node

        return min(nearby, key=alignment_cost)

    def _default_destination(
        self,
        map_name: str,
        start_node: Tuple[float, float, float],
        reachable: List[Tuple[float, float, float]],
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
                    return self._nearest_node(reachable, cand, start_node[2])

        far_node = max(
            reachable,
            key=lambda n: math.dist(n, start_node),
        )
        return tuple(float(value) for value in far_node)

    def plan_route(
        self,
        map_name: str,
        origin: Tuple[float, ...],
        destination: Optional[Tuple[float, ...]] = None,
        origin_heading: Optional[float] = None,
        origin_z: Optional[float] = None,
    ) -> RoutePlan:
        """Returns the exact least-cost route through the cached road graph."""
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
        if not nodes:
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

        origin_point = (
            (float(origin[0]), float(origin[1]), float(origin_z))
            if origin_z is not None
            else tuple(float(value) for value in origin[:3])
        )
        start_node = self._nearest_start_node(graph, origin_point, origin_heading)
        reachable = [start_node, *nx.descendants(graph, start_node)]

        if destination is None:
            dest_point = self._default_destination(map_name, start_node, reachable)
        else:
            dest_point = tuple(float(value) for value in destination[:3])

        target_z = float(dest_point[2]) if len(dest_point) > 2 else start_node[2]
        destination_candidates = [
            node for node in reachable
            if abs(node[2] - target_z) <= 1.5
        ]
        if not destination_candidates:
            return RoutePlan(
                success=False,
                total_distance_m=0.0,
                waypoints=[],
                road_options=[],
                polyline_2d=[],
                start_location=start_node,
                destination_location=(0.0, 0.0, 0.0),
                error_message="No forward route reaches the selected road level",
            )
        dest_node = self._nearest_node(destination_candidates, dest_point, start_node[2])

        started = time.perf_counter()
        try:
            route_cost, path = nx.single_source_dijkstra(
                graph,
                source=start_node,
                target=dest_node,
                weight=self._edge_cost,
            )
        except nx.NetworkXNoPath:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return RoutePlan(
                success=False,
                total_distance_m=0.0,
                waypoints=[],
                road_options=[],
                polyline_2d=[],
                start_location=start_node,
                destination_location=dest_node,
                error_message="Destination is not reachable from start node",
                solver_diagnostics={
                    "algorithm": ROUTING_ALGORITHM,
                    "solve_time_ms": elapsed_ms,
                    "active_obstacles": len(self._pending_obstacles),
                    "graph_components": nx.number_weakly_connected_components(graph),
                },
            )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        alternate_polylines = self._find_alternate_polylines(
            graph, start_node, dest_node, path, route_cost
        )
        diag_dict = {
            "algorithm": ROUTING_ALGORITHM,
            "solve_time_ms": elapsed_ms,
            "path_length_m": round(
                sum(graph[a][b]["weight"] for a, b in zip(path, path[1:])),
                2,
            ),
            "routing_cost": round(route_cost, 2),
            "active_obstacles": len(self._pending_obstacles),
            "graph_nodes": graph.number_of_nodes(),
            "graph_edges": graph.number_of_edges(),
            "connector_edges": graph.graph["connector_edges"],
            "optimal": True,
        }
        self.last_diagnostics = diag_dict

        waypoint_path = [
            node
            for index, node in enumerate(path)
            if index == 0
            or not graph[path[index - 1]][node].get("connector")
            or node == dest_node
        ]
        waypoints: List[EdgeWaypoint] = []
        polyline_2d: List[Tuple[float, float]] = []
        total_dist = sum(
            math.dist(start, end)
            for start, end in zip(waypoint_path, waypoint_path[1:])
        )
        default_yaw = float(origin_heading) if origin_heading is not None else 0.0

        for i, pt in enumerate(waypoint_path):
            if i < len(waypoint_path) - 1:
                nxt = waypoint_path[i + 1]
                yaw = math.degrees(math.atan2(nxt[1] - pt[1], nxt[0] - pt[0]))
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
            alternate_polylines=alternate_polylines,
        )

    def _find_alternate_polylines(
        self,
        graph: nx.DiGraph,
        start_node: Tuple[float, float, float],
        dest_node: Tuple[float, float, float],
        primary_path: List[Tuple[float, float, float]],
        primary_cost: float,
        max_alternates: int = 3,
    ) -> List[List[Tuple[float, float]]]:
        """Compute distinct alternate road corridors by penalizing used edges (SMA-style)."""
        if len(primary_path) < 3 or primary_cost <= 0.0:
            return []
        penalized_edges: Dict[Tuple[Tuple[float, float, float], Tuple[float, float, float]], float] = {}
        seen_paths = {tuple(primary_path)}
        alternates: List[List[Tuple[float, float]]] = []

        def add_penalties(p: List[Tuple[float, float, float]]) -> None:
            for u, v in zip(p, p[1:]):
                penalized_edges[(u, v)] = penalized_edges.get((u, v), 1.0) * 2.5

        add_penalties(primary_path)

        def alt_weight(u: Tuple[float, float, float], v: Tuple[float, float, float], data: Dict[str, Any]) -> float:
            return self._edge_cost(u, v, data) * penalized_edges.get((u, v), 1.0)

        for _ in range(max_alternates):
            try:
                _alt_cost, alt_path = nx.single_source_dijkstra(
                    graph,
                    source=start_node,
                    target=dest_node,
                    weight=alt_weight,
                )
            except nx.NetworkXNoPath:
                break
            key = tuple(alt_path)
            if key in seen_paths:
                add_penalties(alt_path)
                continue
            raw_cost = sum(self._edge_cost(u, v, graph[u][v]) for u, v in zip(alt_path, alt_path[1:]))
            if raw_cost > primary_cost * 3.0:
                break
            seen_paths.add(key)
            poly = [
                (round(float(node[0]), 2), round(float(node[1]), 2))
                for idx, node in enumerate(alt_path)
                if idx == 0
                or not graph[alt_path[idx - 1]][node].get("connector")
                or node == dest_node
            ]
            if len(poly) >= 2:
                alternates.append(poly)
            add_penalties(alt_path)
        return alternates
