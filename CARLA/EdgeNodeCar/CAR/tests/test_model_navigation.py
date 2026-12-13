import sys
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

from CARLA.EdgeNodeCar.CAR.navigation.edge_client import blend_model_and_navigation_steering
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

    def test_local_router_uses_dynamic_physarum_solver(self):
        router = RoadRouter(world_map=SimpleNamespace(name="Town04"))
        plan = router.plan_route((0.0, 0.0), (200.0, 150.0))
        self.assertTrue(plan.success)
        self.assertGreater(len(plan.polyline_2d), 20)
        diag = plan.solver_diagnostics
        self.assertIsNotNone(diag)
        assert diag is not None
        self.assertEqual(diag["algorithm"], "Dynamic Physarum Solver")
        print(
            f"\n[physarum] Node 1 local fallback={diag['solve_time_ms']} ms "
            f"({diag['iterations']} iters, {plan.total_distance_m} m)",
            file=sys.stderr,
            flush=True,
        )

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

    def test_live_demo_accepts_edge_nav_options(self):
        with patch("sys.argv", ["live_demo.py", "--start-model"]):
            args = parse_args()

        self.assertIsNone(args.edge_nav_url)
        self.assertFalse(args.start_autopilot)

        with patch(
            "sys.argv",
            ["live_demo.py", "--edge-nav-url", "http://127.0.0.1:8000", "--start-model"],
        ):
            args = parse_args()

        self.assertEqual(args.edge_nav_url, "http://127.0.0.1:8000")
        self.assertFalse(args.start_autopilot)


if __name__ == "__main__":
    unittest.main()
