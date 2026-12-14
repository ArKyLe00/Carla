"""Tests for EdgeServerNavigation and its offline cache router."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

from edge_server import app, router
from navigation.offline_router import OfflineCacheRouter


class TestEdgeNavigationServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_and_maps(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "ONLINE")
        self.assertEqual(body["algorithm"], "Forward-Only Weighted Dijkstra")

        maps_res = self.client.get("/maps")
        self.assertEqual(maps_res.status_code, 200)
        maps = maps_res.json()["supported_maps"]
        self.assertIn("Town04", maps)
        self.assertEqual(len(maps), len(set(maps)))

    def test_generated_optimized_map_cache_is_available_to_routes_and_dashboard(self):
        cache = {
            "map": "Town02_Opt",
            "format_version": 2,
            "roads_count": 2,
            "bounds": {"min_x": -20, "max_x": 20, "min_y": -20, "max_y": 20},
            "roads": [
                [[-10, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [10, 0, 0]],
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "town02_opt_roads_cache.json"
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
            map_router = OfflineCacheRouter(config_dir=Path(temp_dir))

            self.assertEqual(map_router.list_supported_maps(), ["Town02_Opt"])
            graph, _ = map_router._load_map_graph("Carla/Maps/Town02_Opt")
            roads = map_router.get_map_roads_payload("Town02_Opt")

        self.assertGreater(graph.number_of_edges(), 0)
        self.assertEqual(roads["map_name"], "Town02_Opt")
        self.assertEqual(roads["roads_count"], 2)

    def test_navigation_link_impairment_delays_and_drops_step_requests_only(self):
        previous_delay = app.state.sim_delay_ms
        previous_drop = app.state.sim_drop_probability
        app.state.sim_delay_ms = 10.0
        app.state.sim_drop_probability = 1.0
        try:
            with patch("edge_server.asyncio.sleep", new_callable=AsyncMock) as sleep:
                response = self.client.post("/navigation/step", json={})
            sleep.assert_awaited_once_with(0.01)
            self.assertEqual(response.status_code, 503)
            self.assertIn("Simulated navigation link drop", response.text)
            self.assertEqual(self.client.get("/health").status_code, 200)
        finally:
            app.state.sim_delay_ms = previous_delay
            app.state.sim_drop_probability = previous_drop

    def test_plan_route_from_vehicle_standing_location_default_dest(self):
        # Vehicle standing at (0.0, 0.0) in Town04, no destination specified -> uses default
        res = self.client.post(
            "/plan_route",
            json={
                "map_name": "Town04",
                "origin": [0.0, 0.0, 0.0],
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "SUCCESS")
        self.assertEqual(data["algorithm"], "Forward-Only Weighted Dijkstra")
        self.assertIsNotNone(data["solver_stats"])
        self.assertEqual(data["solver_stats"]["algorithm"], "Forward-Only Weighted Dijkstra")
        self.assertGreater(data["waypoint_count"], 20)
        self.assertGreater(data["total_distance_m"], 50.0)
        self.assertEqual(len(data["waypoints"][0]), 4)  # [x, y, z, yaw]
        self.assertEqual(len(data["maneuvers"]), data["waypoint_count"])

    def test_plan_route_custom_destination_and_step_streaming(self):
        # Vehicle standing at (-10.0, 0.0) in Town04 heading toward (200.0, 150.0)
        res = self.client.post(
            "/plan_route",
            json={
                "map_name": "Town04",
                "origin": [-10.0, 0.0, 0.0],
                "origin_z": 0.0,
                "destination": [200.0, 150.0],
            },
        )
        self.assertEqual(res.status_code, 200)
        plan = res.json()
        route_id = plan["route_id"]
        self.assertGreater(plan["waypoint_count"], 20)

        # Single-map RAM cache check: Town04 loaded in memory
        self.assertEqual(router._cached_map_key, "town04")

        # 1. Step at first waypoint
        w0 = plan["waypoints"][0]
        step1 = self.client.post(
            "/navigation/step",
            json={
                "route_id": route_id,
                "x": w0[0],
                "y": w0[1],
                "z": w0[2],
                "yaw_deg": w0[3],
                "speed_kmh": 15.0,
            },
        )
        self.assertEqual(step1.status_code, 200)
        s1 = step1.json()
        self.assertEqual(s1["nav_state"], "FOLLOWING")
        self.assertGreaterEqual(s1["nav_steer"], -1.0)
        self.assertLessEqual(s1["nav_steer"], 1.0)
        self.assertFalse(s1["needs_replan"])

        # 2. Step with obstacle failsafe active -> BLOCKED & full brake
        step_blocked = self.client.post(
            "/navigation/step",
            json={
                "route_id": route_id,
                "x": w0[0],
                "y": w0[1],
                "z": w0[2],
                "yaw_deg": w0[3],
                "speed_kmh": 10.0,
                "failsafe_blocked": True,
            },
        )
        self.assertEqual(step_blocked.status_code, 200)
        sb = step_blocked.json()
        self.assertEqual(sb["nav_state"], "BLOCKED")
        self.assertEqual(sb["throttle_hint"], 0.0)
        self.assertEqual(sb["brake_hint"], 1.0)

        # 3. Step at destination -> ARRIVED
        dest = plan["destination"]
        step_arrived = self.client.post(
            "/navigation/step",
            json={
                "route_id": route_id,
                "x": dest[0],
                "y": dest[1],
                "z": dest[2],
                "yaw_deg": 0.0,
                "speed_kmh": 0.5,
                "failsafe_blocked": False,
            },
        )
        self.assertEqual(step_arrived.status_code, 200)
        sa = step_arrived.json()
        self.assertEqual(sa["nav_state"], "ARRIVED")
        self.assertEqual(sa["maneuver"], "ARRIVED")
        self.assertEqual(sa["brake_hint"], 1.0)

        # 4. Telemetry endpoint
        tel = self.client.get(f"/telemetry/{route_id}")
        self.assertEqual(tel.status_code, 200)
        self.assertEqual(tel.json()["nav_state"], "ARRIVED")

    def test_dashboard_and_dynamic_tap_destination(self):
        dash = self.client.get("/dashboard")
        self.assertEqual(dash.status_code, 200)
        self.assertIn("Loading selected road network", dash.text)
        self.assertIn('get("map") || "Town04"', dash.text)
        self.assertIn("loadMapRoads(selectedMap)", dash.text)

        roads_res = self.client.get("/map_roads/Town04")
        self.assertEqual(roads_res.status_code, 200)
        payload = roads_res.json()
        with open(router.config_dir / "town04_roads_cache.json", "r", encoding="utf-8") as cache_file:
            cached_roads = json.load(cache_file)["roads"]
        self.assertEqual(payload["roads_count"], len(cached_roads))
        self.assertEqual(payload["format_version"], 2)
        self.assertEqual(payload["roads"], cached_roads)

        carla_path_res = self.client.get("/map_roads/Carla/Maps/Town04_Opt")
        self.assertEqual(carla_path_res.status_code, 200)
        self.assertGreater(len(carla_path_res.json()["roads"]), 100)

        # Reject non-Town04 maps
        bad_res = self.client.get("/map_roads/Town01")
        self.assertEqual(bad_res.status_code, 404)

        # Start route at (0.0, 0.0)
        plan_res = self.client.post(
            "/plan_route",
            json={"map_name": "Town04", "origin": [0.0, 0.0, 0.0]},
        )
        self.assertEqual(plan_res.status_code, 200)
        route_id = plan_res.json()["route_id"]

        # Simulate tapping an arbitrary off-road point (200.0, 150.0) -> snaps to nearest road
        set_res = self.client.post(
            "/set_destination",
            json={"route_id": route_id, "destination": [200.0, 150.0]},
        )
        self.assertEqual(set_res.status_code, 200)
        new_plan = set_res.json()
        self.assertEqual(new_plan["status"], "SUCCESS")
        self.assertGreater(new_plan["waypoint_count"], 10)

        # The next navigation step pushes updated waypoints and destination to EdgeNodeCar.
        step_res = self.client.post(
            "/navigation/step",
            json={
                "route_id": route_id,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "yaw_deg": 0.0,
                "speed_kmh": 15.0,
            },
        )
        self.assertEqual(step_res.status_code, 200)
        s = step_res.json()
        self.assertTrue(s["needs_replan"])
        self.assertIsNotNone(s["new_waypoints"])
        self.assertIsNotNone(s["new_destination"])

        latest = self.client.get("/telemetry/latest")
        self.assertEqual(latest.status_code, 200)
        self.assertTrue(latest.json()["active"])

        # Random Road Destination button must be removed from dashboard
        self.assertNotIn("Random Road Destination", dash.text)
        self.assertIn("Confirm Destination & Start Car", dash.text)
        self.assertIn("roadLevelSelect", dash.text)

    def test_fixed_start_wait_then_confirm_starts_car(self):
        # EdgeNodeCar starts at a fixed location and waits for a user destination.
        init_res = self.client.post(
            "/plan_route",
            json={"map_name": "Town04", "origin": [0.0, 0.0, 0.0], "wait_for_destination": True},
        )
        self.assertEqual(init_res.status_code, 200)
        init_data = init_res.json()
        self.assertEqual(init_data["status"], "AWAITING_DESTINATION")
        route_id = init_data["route_id"]

        # 2. While awaiting destination, car holds full brake
        wait_step = self.client.post(
            "/navigation/step",
            json={"route_id": route_id, "x": 0.0, "y": 0.0, "z": 0.0, "yaw_deg": 0.0, "speed_kmh": 0.0},
        )
        self.assertEqual(wait_step.status_code, 200)
        ws = wait_step.json()
        self.assertEqual(ws["nav_state"], "AWAITING_DESTINATION")
        self.assertEqual(ws["brake_hint"], 1.0)
        self.assertEqual(ws["throttle_hint"], 0.0)

        # 3. User selects & confirms ending point on /dashboard -> car starts
        conf = self.client.post(
            "/set_destination",
            json={"route_id": route_id, "destination": [200.0, 150.0, 0.0]},
        )
        self.assertEqual(conf.status_code, 200)
        self.assertGreater(conf.json()["waypoint_count"], 10)

        go_step = self.client.post(
            "/navigation/step",
            json={"route_id": route_id, "x": 0.0, "y": 0.0, "yaw_deg": 0.0, "speed_kmh": 0.0},
        )
        self.assertEqual(go_step.status_code, 200)
        gs = go_step.json()
        self.assertEqual(gs["nav_state"], "FOLLOWING")
        self.assertTrue(gs["needs_replan"])
        self.assertIsNotNone(gs["new_waypoints"])
        self.assertIsNotNone(gs["new_destination"])

    def test_dynamic_obstacle_rerouting_and_clearing(self):
        self.client.delete("/obstacles")
        res = self.client.post(
            "/plan_route",
            json={
                "map_name": "Town04",
                "origin": [0.0, 0.0, 0.0],
                "destination": [200.0, 150.0],
            },
        )
        self.assertEqual(res.status_code, 200)
        plan = res.json()
        route_id = plan["route_id"]
        orig_dist = plan["total_distance_m"]
        wps = plan["waypoints"]
        mid = wps[len(wps) // 2]

        # Inject a dynamic obstacle on the midpoint of the planned route
        obs_res = self.client.post(
            "/obstacles",
            json={
                "obstacle_id": "roadblock_1",
                "x": mid[0],
                "y": mid[1],
                "radius_m": 15.0,
                "penalty_factor": 1000.0,
                "replan_active": True,
            },
        )
        self.assertEqual(obs_res.status_code, 200)
        self.assertEqual(obs_res.json()["active_obstacles"], 1)
        self.assertGreaterEqual(obs_res.json()["replanned_sessions"], 1)

        # The next step pushes the weighted detour to EdgeNodeCar.
        step_res = self.client.post(
            "/navigation/step",
            json={"route_id": route_id, "x": 0.0, "y": 0.0, "yaw_deg": 0.0, "speed_kmh": 15.0},
        )
        self.assertEqual(step_res.status_code, 200)
        step_data = step_res.json()
        self.assertTrue(step_data["needs_replan"])
        self.assertIsNotNone(step_data["new_waypoints"])
        obstacle_stats = self.client.get("/telemetry/latest").json()["solver_stats"]
        self.assertEqual(obstacle_stats["active_obstacles"], 1)
        self.assertGreater(
            obstacle_stats["routing_cost"],
            obstacle_stats["path_length_m"],
        )

        # Clearing the obstacle restores the lowest-cost route.
        clr_res = self.client.delete("/obstacles")
        self.assertEqual(clr_res.status_code, 200)
        self.assertEqual(clr_res.json()["active_obstacles"], 0)
        tel = self.client.get("/telemetry/latest").json()
        self.assertEqual(tel["algorithm"], "Forward-Only Weighted Dijkstra")
        self.assertEqual(tel["obstacles"], [])
        self.assertEqual(tel["solver_stats"]["active_obstacles"], 0)
        self.assertLessEqual(tel["remaining_distance_m"], orig_dist + 25.0)


if __name__ == "__main__":
    unittest.main()
