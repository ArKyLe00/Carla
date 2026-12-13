"""Unit tests for the Dynamic Physarum Solver (Slime Mold Algorithm)."""

import math
import json
import unittest
from collections import defaultdict

import networkx as nx

from navigation.offline_router import OfflineCacheRouter
from navigation.physarum_solver import (
    DynamicObstacle,
    DynamicPhysarumSolver,
    PhysarumConfig,
)


def _build_diamond_graph() -> nx.Graph:
    """Builds a synthetic road network with a short path (20m) and a longer detour (50m)."""
    g = nx.Graph()
    # Short top corridor: (0,0) -> (10,2) -> (20,0), total ~20.4m
    top_chain = [(0.0, 0.0), (10.0, 2.0), (20.0, 0.0)]
    for i in range(len(top_chain) - 1):
        a, b = top_chain[i], top_chain[i + 1]
        g.add_edge(a, b, weight=math.hypot(a[0] - b[0], a[1] - b[1]))

    # Longer bottom detour: (0,0) -> (0,-15) -> (20,-15) -> (20,0), total = 50.0m
    bot_chain = [(0.0, 0.0), (0.0, -15.0), (20.0, -15.0), (20.0, 0.0)]
    for i in range(len(bot_chain) - 1):
        a, b = bot_chain[i], bot_chain[i + 1]
        g.add_edge(a, b, weight=math.hypot(a[0] - b[0], a[1] - b[1]))

    return g


class TestDynamicPhysarumSolver(unittest.TestCase):
    def test_converges_to_shortest_corridor_and_detours_around_obstacle(self):
        g = _build_diamond_graph()
        solver = DynamicPhysarumSolver(g, config=PhysarumConfig(cold_iterations=40))

        res1 = solver.solve((0.0, 0.0), (20.0, 0.0), warm_start=False)
        self.assertTrue(res1.success)
        self.assertIn((10.0, 2.0), res1.path)
        self.assertLess(res1.total_distance_m, 22.0)

        # Block the short top corridor dynamically -> slime mold shifts to 50m bottom detour
        solver.add_obstacle(
            DynamicObstacle(
                obstacle_id="top_block",
                x=10.0,
                y=2.0,
                radius_m=3.0,
                penalty_factor=1000.0,
            )
        )
        res2 = solver.solve((0.0, 0.0), (20.0, 0.0), warm_start=True)
        self.assertTrue(res2.success)
        self.assertTrue(res2.diagnostics.warm_started)
        self.assertNotIn((10.0, 2.0), res2.path)
        self.assertIn((0.0, -15.0), res2.path)
        self.assertAlmostEqual(res2.total_distance_m, 50.0, places=1)

        # Clear the obstacle -> slime mold regrows the shorter top corridor
        solver.clear_obstacles()
        res3 = solver.solve((0.0, 0.0), (20.0, 0.0), warm_start=True)
        self.assertTrue(res3.success)
        self.assertIn((10.0, 2.0), res3.path)
        self.assertLess(res3.total_distance_m, 22.0)

    def test_mid_segment_degree2_splitting_and_same_node(self):
        g = _build_diamond_graph()
        # Add extra degree-2 point along bottom corridor
        g.remove_edge((0.0, -15.0), (20.0, -15.0))
        g.add_edge((0.0, -15.0), (10.0, -15.0), weight=10.0)
        g.add_edge((10.0, -15.0), (20.0, -15.0), weight=10.0)

        solver = DynamicPhysarumSolver(g)
        res_same = solver.solve((10.0, 2.0), (10.0, 2.0))
        self.assertTrue(res_same.success)
        self.assertEqual(res_same.path, [(10.0, 2.0)])
        self.assertEqual(res_same.total_distance_m, 0.0)

        res_mid = solver.solve((10.0, 2.0), (10.0, -15.0))
        self.assertTrue(res_mid.success)
        self.assertEqual(res_mid.path[0], (10.0, 2.0))
        self.assertEqual(res_mid.path[-1], (10.0, -15.0))

    def test_town04_route_uses_exact_geometry_and_shortest_path(self):
        router = OfflineCacheRouter()
        plan1 = router.plan_route("Town04", origin=(0.0, 0.0), destination=(200.0, 150.0))
        self.assertTrue(plan1.success)
        diag1 = plan1.solver_diagnostics
        self.assertIsNotNone(diag1)
        assert diag1 is not None
        self.assertEqual(diag1["algorithm"], "Forward-Only Weighted Dijkstra")
        self.assertTrue(diag1["optimal"])

        # Verify graph connectivity, source-coordinate preservation, and route optimality.
        graph, _ = router._load_map_graph("Town04")
        self.assertTrue(nx.is_weakly_connected(graph))
        with open(router.config_dir / "town04_roads_cache.json", "r", encoding="utf-8") as cache_file:
            first_segment = json.load(cache_file)["roads"][0]
        self.assertIn(tuple(first_segment[0]), graph)
        self.assertGreater(graph.graph["connector_edges"], 0)
        for start, end, edge in graph.edges(data=True):
            self.assertAlmostEqual(edge["weight"], math.dist(start, end), places=6)
            if edge.get("connector"):
                self.assertLessEqual(abs(start[2] - end[2]), 0.25)
        path_nodes = [
            (
                waypoint.transform.location.x,
                waypoint.transform.location.y,
                waypoint.transform.location.z,
            )
            for waypoint in plan1.waypoints
        ]
        self.assertTrue(all(node in graph for node in path_nodes))
        exact_len = nx.shortest_path_length(
            graph,
            source=plan1.start_location,
            target=plan1.destination_location,
            weight="weight",
        )
        self.assertAlmostEqual(diag1["path_length_m"], round(exact_len, 2), delta=0.01)
        displayed_route_length = sum(
            math.dist(start, end) for start, end in zip(path_nodes, path_nodes[1:])
        )
        self.assertAlmostEqual(plan1.total_distance_m, round(displayed_route_length, 1), delta=0.1)

        # A downstream replan remains on the same exact weighted graph.
        next_pt = plan1.polyline_2d[min(10, len(plan1.polyline_2d) - 1)]
        plan2 = router.plan_route("Town04", origin=next_pt, destination=(200.0, 150.0))
        self.assertTrue(plan2.success)
        diag2 = plan2.solver_diagnostics
        self.assertIsNotNone(diag2)
        assert diag2 is not None
        self.assertTrue(diag2["optimal"])
        self.assertLess(plan2.total_distance_m, plan1.total_distance_m)

    def test_start_snapping_prefers_vehicle_heading_and_stays_forward(self):
        router = OfflineCacheRouter()
        plan = router.plan_route(
            "Town04",
            origin=(225.25, -364.11, 0.28),
            destination=(200.0, 150.0, 0.0),
            origin_heading=-0.3,
        )

        self.assertTrue(plan.success, plan.error_message)
        graph, _ = router._load_map_graph("Town04")
        route_nodes = [
            (waypoint.transform.location.x, waypoint.transform.location.y, waypoint.transform.location.z)
            for waypoint in plan.waypoints
        ]
        self.assertTrue(all(node in graph for node in route_nodes))
        first = plan.waypoints[0].transform.rotation.yaw
        heading_delta = abs((first - (-0.3) + 180.0) % 360.0 - 180.0)
        self.assertLessEqual(heading_delta, 105.0)
        route_turns = [
            abs(
                (second.transform.rotation.yaw - first.transform.rotation.yaw + 180.0)
                % 360.0
                - 180.0
            )
            for first, second in zip(plan.waypoints, plan.waypoints[1:])
        ]
        self.assertLessEqual(max(route_turns, default=0.0), 105.0)

    def test_stacked_roads_snap_to_the_selected_elevation(self):
        router = OfflineCacheRouter()
        graph, _ = router._load_map_graph("Town04")
        cells = defaultdict(list)
        for node in graph:
            cell = (round(node[0] / 2.0) * 2.0, round(node[1] / 2.0) * 2.0)
            cells[cell].append(node)

        stacked = next(
            (a, b)
            for points in cells.values()
            for a in points
            for b in points
            if a < b and abs(a[2] - b[2]) > 3.0
        )
        lower, upper = sorted(stacked, key=lambda point: point[2])
        self.assertFalse(graph.has_edge(lower, upper))

        plan = router.plan_route(
            "Town04",
            origin=lower,
            destination=upper,
            origin_heading=0.0,
        )

        self.assertTrue(plan.success, plan.error_message)
        self.assertAlmostEqual(plan.start_location[2], lower[2], delta=0.5)
        self.assertAlmostEqual(plan.destination_location[2], upper[2], delta=0.5)
        self.assertGreater(len(plan.waypoints), 1)


if __name__ == "__main__":
    unittest.main()
