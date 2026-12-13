import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from CARLA.EdgeNodeCar.CAR.navigation.edge_client import blend_model_and_navigation_steering
from CARLA.EdgeNodeCar.CAR.navigation.offline_router import OfflineCacheRouter
from CARLA.EdgeNodeCar.CAR.navigation.physarum_solver import DynamicObstacle
from CARLA.EdgeNodeCar.CAR.navigation.router import RoadRouter
from CARLA.EdgeNodeCar.CAR.live_demo import parse_args


class TestModelNavigation(unittest.TestCase):
    def test_navigation_has_primary_steering_weight(self):
        self.assertAlmostEqual(
            blend_model_and_navigation_steering(1.0, -1.0),
            -0.5,
        )
        self.assertEqual(
            blend_model_and_navigation_steering(1.0, 1.0),
            1.0,
        )

    def test_local_router_preserves_cached_direction_from_vehicle_heading(self):
        router = RoadRouter(world_map=SimpleNamespace(name="Town04"))
        plan = router.plan_route(
            (225.25, -364.11, 0.28),
            (200.0, 150.0, 0.0),
            origin_heading=-0.3,
        )
        self.assertTrue(plan.success, plan.error_message)
        self.assertGreater(len(plan.polyline_2d), 20)
        diag = plan.solver_diagnostics
        self.assertIsNotNone(diag)
        assert diag is not None
        self.assertEqual(diag["algorithm"], "Forward-Only Weighted Dijkstra")
        graph, _ = router._offline_router._load_map_graph("Town04")
        route_nodes = [
            (
                waypoint.transform.location.x,
                waypoint.transform.location.y,
                waypoint.transform.location.z,
            )
            for waypoint in plan.waypoints
        ]
        self.assertTrue(all(node in graph for node in route_nodes))
        first_yaw = plan.waypoints[0].transform.rotation.yaw
        heading_delta = abs((first_yaw - (-0.3) + 180.0) % 360.0 - 180.0)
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

    def test_local_router_routes_between_explicit_stacked_road_levels(self):
        router = RoadRouter(world_map=SimpleNamespace(name="Town04"))
        graph, _ = router._offline_router._load_map_graph("Town04")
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

        plan = router.plan_route(lower, upper, origin_heading=0.0)

        self.assertTrue(plan.success, plan.error_message)
        self.assertAlmostEqual(plan.start_location[2], lower[2], delta=0.5)
        self.assertAlmostEqual(plan.destination_location[2], upper[2], delta=0.5)

    def test_local_router_applies_dynamic_obstacle_costs_on_forward_edges(self):
        top = [(0.0, 0.0, 0.0), (10.0, 2.0, 0.0), (20.0, 0.0, 0.0)]
        bottom = [(0.0, 0.0, 0.0), (0.0, -15.0, 0.0), (20.0, -15.0, 0.0), (20.0, 0.0, 0.0)]
        roads = [
            [start, end]
            for chain in (top, bottom)
            for start, end in zip(chain, chain[1:])
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "town04_roads_cache.json"
            cache_path.write_text(
                json.dumps({"format_version": 2, "roads": roads, "bounds": {}}),
                encoding="utf-8",
            )
            router = OfflineCacheRouter(config_dir=Path(temp_dir))
            initial = router.plan_route(
                "Town04",
                origin=(0.0, 0.0, 0.0),
                destination=(20.0, 0.0, 0.0),
                origin_heading=11.3,
            )
            self.assertTrue(initial.success, initial.error_message)
            self.assertIn((10.0, 2.0), initial.polyline_2d)

            router.add_obstacle(
                DynamicObstacle(
                    obstacle_id="top-corridor",
                    x=10.0,
                    y=2.0,
                    radius_m=3.0,
                    penalty_factor=1000.0,
                )
            )
            rerouted = router.plan_route(
                "Town04",
                origin=(0.0, 0.0, 0.0),
                destination=(20.0, 0.0, 0.0),
                origin_heading=11.3,
            )

        self.assertTrue(rerouted.success, rerouted.error_message)
        self.assertNotIn((10.0, 2.0), rerouted.polyline_2d)
        self.assertIn((0.0, -15.0), rerouted.polyline_2d)
        self.assertEqual(rerouted.solver_diagnostics["active_obstacles"], 1)

    def test_local_router_loads_generated_town01_cache(self):
        cache = {
            "map": "Town01",
            "format_version": 2,
            "roads_count": 2,
            "bounds": {"min_x": -20, "max_x": 20, "min_y": -20, "max_y": 20},
            "roads": [
                [[-10, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [10, 0, 0]],
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "town01_roads_cache.json"
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
            router = OfflineCacheRouter(config_dir=Path(temp_dir))

            graph, bounds = router._load_map_graph("Carla/Maps/Town01")

        self.assertGreater(graph.number_of_edges(), 0)
        self.assertEqual(bounds["min_x"], -20.0)
        with self.assertRaisesRegex(ValueError, "Supported maps"):
            router._load_map_graph("Town10HD_Opt")

    def test_live_demo_accepts_edge_nav_options(self):
        with patch("sys.argv", ["live_demo.py", "--start-model"]):
            args = parse_args()

        self.assertIsNone(args.edge_nav_url)
        self.assertEqual(args.edge_steer_mode, "nav_only")
        self.assertFalse(args.start_autopilot)

        with patch(
            "sys.argv",
            [
                "live_demo.py",
                "--edge-nav-url",
                "http://127.0.0.1:8000",
                "--edge-steer-mode",
                "blend",
                "--start-model",
            ],
        ):
            args = parse_args()

        self.assertEqual(args.edge_nav_url, "http://127.0.0.1:8000")
        self.assertEqual(args.edge_steer_mode, "blend")
        self.assertFalse(args.start_autopilot)


if __name__ == "__main__":
    unittest.main()
