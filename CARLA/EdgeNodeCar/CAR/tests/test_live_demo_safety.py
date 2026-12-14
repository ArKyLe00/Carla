import unittest
from types import SimpleNamespace

from CARLA.EdgeNodeCar.CAR.fused_carla_sensors import lidar_rear_clearance
from CARLA.EdgeNodeCar.CAR.live_demo import (
    StaticObstacleIndex,
    apply_lane_departure_guard,
    chase_camera_transform,
    is_fixed_obstacle,
    lane_state,
    nearest_obstacle,
    nearest_obstacle_distance,
    record_breadcrumb,
    required_braking_distance,
    reverse_recovery_clearance_issue,
    reverse_recovery_has_stalled,
    reverse_recovery_steer,
    route_clears_obstacle,
    should_apply_emergency_brake,
    should_attempt_reverse_recovery,
    should_stop_for_traffic_light,
    signed_speed_kmh,
    traffic_light_status,
)


class FakeActor:
    def __init__(self, actor_id, x, y=0.0, z=0.0, yaw=0.0, extent=(2.0, 1.0, 1.0)):
        self.id = actor_id
        self._transform = SimpleNamespace(
            location=SimpleNamespace(x=x, y=y, z=z),
            rotation=SimpleNamespace(yaw=yaw),
        )
        self.bounding_box = SimpleNamespace(
            extent=SimpleNamespace(x=extent[0], y=extent[1], z=extent[2])
        )
        self.traffic_light = None

    def get_transform(self):
        return self._transform

    def get_traffic_light(self):
        return self.traffic_light


class TestLiveDemoSafety(unittest.TestCase):
    def test_chase_camera_is_behind_and_above_vehicle_with_downward_angle(self):
        carla = SimpleNamespace(
            Location=lambda **values: SimpleNamespace(**values),
            Rotation=lambda **values: SimpleNamespace(**values),
            Transform=lambda location, rotation: SimpleNamespace(
                location=location,
                rotation=rotation,
            ),
        )

        transform = chase_camera_transform(carla)

        self.assertLess(transform.location.x, 0.0)
        self.assertGreater(transform.location.z, 0.0)
        self.assertLess(transform.rotation.pitch, 0.0)

    def test_nearest_distance_uses_bounding_box_clearance_and_skips_ego(self):
        ego = FakeActor(1, 0.0)
        close_actor = FakeActor(2, 8.5)
        distant_actor = FakeActor(3, 20.0)

        distance = nearest_obstacle_distance(
            ego, [ego, distant_actor, close_actor]
        )

        self.assertAlmostEqual(distance, 4.5)

    def test_fixed_obstacle_only_releases_failsafe_when_route_clears_it(self):
        obstacle = FakeActor(2, 5.0)
        route_through_obstacle = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)]
        route_around_obstacle = [(0.0, 0.0), (0.0, 6.0), (10.0, 6.0)]

        self.assertFalse(
            route_clears_obstacle(
                route_through_obstacle, 0.0, 0.0, obstacle
            )
        )
        self.assertTrue(
            route_clears_obstacle(
                route_around_obstacle, 0.0, 0.0, obstacle
            )
        )

    def test_nearest_obstacle_returns_actor_and_distance(self):
        ego = FakeActor(1, 0.0)
        close_actor = FakeActor(2, 8.5)
        distant_actor = FakeActor(3, 20.0)

        actor, distance = nearest_obstacle(ego, [ego, distant_actor, close_actor])

        self.assertIs(actor, close_actor)
        self.assertAlmostEqual(distance, 4.5)

    def test_reverse_clearance_checks_only_points_in_rear_vehicle_corridor(self):
        points = [
            (-4.0, 0.0, 0.0, 0.0),
            (4.0, 0.0, 0.0, 0.0),
            (-3.0, 2.0, 0.0, 0.0),
        ]

        clearance = lidar_rear_clearance(
            points,
            vehicle_half_length_m=2.0,
            vehicle_half_width_m=1.0,
        )

        self.assertAlmostEqual(clearance, 3.5)
        self.assertEqual(
            lidar_rear_clearance(
                [],
                vehicle_half_length_m=2.0,
                vehicle_half_width_m=1.0,
            ),
            12.0,
        )

    def test_reverse_obstacle_check_detects_actors_behind_vehicle(self):
        ego = FakeActor(1, 0.0)
        rear_actor = FakeActor(2, -6.0)

        actor, distance = nearest_obstacle(
            ego,
            [ego, rear_actor],
            reverse=True,
        )

        self.assertIs(actor, rear_actor)
        self.assertAlmostEqual(distance, 2.0)

    def test_reverse_steering_is_bounded_and_uses_route_lookback(self):
        steer = reverse_recovery_steer(
            10.0,
            0.0,
            0.0,
            [(9.5, 1.0), (10.0, 0.0), (20.0, 0.0)],
            route_index=1,
        )

        self.assertGreaterEqual(steer, -0.5)
        self.assertLessEqual(steer, 0.5)
        self.assertNotEqual(steer, 0.0)

    def test_breadcrumb_history_caps_at_20m_and_steers_toward_target_side(self):
        breadcrumbs = []
        for x in range(0, 30):
            record_breadcrumb(breadcrumbs, float(x), 0.0, max_history_m=20.0, min_spacing_m=0.5)
        self.assertGreater(breadcrumbs[0][0], 5.0)
        self.assertEqual(breadcrumbs[-1], (29.0, 0.0))

        # Target behind and to the right (+Y in CARLA) -> positive steer
        right_steer = reverse_recovery_steer(
            10.0, 0.0, 0.0, [], breadcrumbs=[(7.0, 1.5), (10.0, 0.0)]
        )
        # Target behind and to the left (-Y in CARLA) -> negative steer
        left_steer = reverse_recovery_steer(
            10.0, 0.0, 0.0, [], breadcrumbs=[(7.0, -1.5), (10.0, 0.0)]
        )
        self.assertGreater(right_steer, 0.0)
        self.assertLess(left_steer, 0.0)

    def test_reverse_recovery_reports_clearance_and_sensor_reasons(self):
        self.assertEqual(
            reverse_recovery_clearance_issue(None, None),
            "rear LiDAR unavailable",
        )
        self.assertEqual(
            reverse_recovery_clearance_issue(5.0, None),
            "rear clearance unavailable",
        )
        self.assertEqual(
            reverse_recovery_clearance_issue(5.0, 3.9),
            "rear clearance 3.9 m is below 4.0 m",
        )
        self.assertIsNone(reverse_recovery_clearance_issue(5.0, 4.0))

    def test_reverse_recovery_stops_when_commanded_motion_does_not_happen(self):
        self.assertFalse(reverse_recovery_has_stalled(0.9, 0.0))
        self.assertFalse(reverse_recovery_has_stalled(1.0, 0.15))
        self.assertTrue(reverse_recovery_has_stalled(1.0, 0.0))

    def test_signed_speed_reports_forward_and_reverse_motion(self):
        vehicle = SimpleNamespace(
            get_velocity=lambda: SimpleNamespace(x=-1.0, y=0.0, z=0.0),
            get_transform=lambda: SimpleNamespace(
                rotation=SimpleNamespace(yaw=0.0)
            ),
        )
        self.assertAlmostEqual(signed_speed_kmh(vehicle), -3.6)

        vehicle.get_velocity = lambda: SimpleNamespace(x=0.0, y=1.0, z=0.0)
        vehicle.get_transform = lambda: SimpleNamespace(
            rotation=SimpleNamespace(yaw=90.0)
        )
        self.assertAlmostEqual(signed_speed_kmh(vehicle), 3.6)

    def test_only_fixed_obstacles_are_added_to_route_costs(self):
        self.assertTrue(
            is_fixed_obstacle(SimpleNamespace(is_static_environment=True))
        )
        self.assertTrue(
            is_fixed_obstacle(SimpleNamespace(type_id="static.prop.streetbarrier"))
        )
        self.assertFalse(is_fixed_obstacle(SimpleNamespace(type_id="vehicle.tesla")))

    def test_safety_zone_ignores_rear_and_side_actors_and_protects_front_only(self):
        ego = FakeActor(1, 0.0)  # extent = (2.0, 1.0, 1.0)
        
        # 1. Back/rear actor directly behind vehicle (x = -6.0)
        rear_actor = FakeActor(2, -6.0)
        self.assertIsNone(nearest_obstacle_distance(ego, [ego, rear_actor]))
        
        # 2. Rear-side actor beside rear wheels (x = -1.5, y = 2.0)
        rear_side_actor = FakeActor(3, -1.5, y=2.0)
        self.assertIsNone(nearest_obstacle_distance(ego, [ego, rear_side_actor]))
        
        # 3. Front-side actors (front-right / front-left) outside vehicle width -> ignored
        front_right_actor = FakeActor(4, 1.0, y=2.5, extent=(1.0, 1.0, 1.0))
        front_left_actor = FakeActor(5, 6.0, y=-2.5, extent=(1.0, 1.0, 1.0))
        self.assertIsNone(
            nearest_obstacle_distance(ego, [ego, front_right_actor, front_left_actor])
        )

        # 4. Front actor ahead of front bumper (x = 7.0, extent = (2.0, 1.0, 1.0))
        # forward_gap = 7.0 - 2.0 (ego) - 2.0 (actor) = 3.0m
        front_actor = FakeActor(6, 7.0)
        d_front = nearest_obstacle_distance(ego, [ego, front_actor])
        self.assertIsNotNone(d_front)
        self.assertAlmostEqual(d_front, 3.0)

    def test_emergency_brake_uses_stopping_distance_and_small_release_hysteresis(self):
        self.assertAlmostEqual(required_braking_distance(0.0), 0.0)
        self.assertAlmostEqual(required_braking_distance(36.0), 20.0)
        self.assertTrue(should_apply_emergency_brake(False, 0.0))
        self.assertFalse(should_apply_emergency_brake(False, 0.01))
        self.assertTrue(should_apply_emergency_brake(True, 0.5))
        self.assertFalse(should_apply_emergency_brake(True, 0.51))
        self.assertFalse(should_apply_emergency_brake(True, None))
        self.assertTrue(
            should_apply_emergency_brake(False, 20.0, speed_kmh=36.0)
        )
        self.assertFalse(
            should_apply_emergency_brake(False, 20.01, speed_kmh=36.0)
        )
        self.assertTrue(
            should_apply_emergency_brake(True, 20.4, speed_kmh=36.0)
        )
        self.assertFalse(
            should_apply_emergency_brake(True, 20.51, speed_kmh=36.0)
        )

    def test_static_environment_index_finds_nearby_map_obstacles(self):
        bounds = SimpleNamespace(
            location=SimpleNamespace(x=10.0, y=0.0, z=1.0),
            extent=SimpleNamespace(x=0.5, y=0.2, z=1.0),
            rotation=SimpleNamespace(yaw=0.0),
        )
        guardrail = SimpleNamespace(id=12, bounding_box=bounds)
        labels = SimpleNamespace(
            **{name: name for name in StaticObstacleIndex.LABELS}
        )
        world = SimpleNamespace(
            get_environment_objects=lambda label: [guardrail] if label == "GuardRail" else []
        )

        index = StaticObstacleIndex(world, SimpleNamespace(CityObjectLabel=labels))

        self.assertEqual(index.obstacle_count, 1)
        self.assertEqual(len(index.nearby(0.0, 0.0, 15.0)), 1)
        self.assertEqual(index.nearby(100.0, 100.0, 5.0), [])

    def test_static_obstacle_braking_ignores_overhead_and_adjacent_geometry(self):
        ego = FakeActor(1, 0.0)
        overhead = FakeActor(2, 4.0, z=4.0, extent=(2.0, 1.0, 0.5))
        overhead.is_static_environment = True
        adjacent = FakeActor(3, 4.0, y=3.0, extent=(1.0, 0.2, 1.0))
        adjacent.is_static_environment = True
        frontal = FakeActor(4, 8.0, extent=(0.5, 0.5, 1.0))
        frontal.is_static_environment = True

        self.assertAlmostEqual(
            nearest_obstacle_distance(ego, [ego, overhead, adjacent, frontal]),
            5.5,
        )

    def test_static_obstacle_braking_uses_absolute_environment_extents(self):
        ego = FakeActor(1, 0.0)
        obstacle = FakeActor(2, 8.0, extent=(-2.0, -1.0, -1.0))
        obstacle.is_static_environment = True

        self.assertAlmostEqual(nearest_obstacle_distance(ego, [ego, obstacle]), 4.0)

    def test_static_obstacle_braking_ignores_roadside_and_ground_level_meshes(self):
        ego = FakeActor(1, 0.0)
        roadside = FakeActor(2, 6.0, y=1.45, extent=(0.5, 0.2, 1.0))
        roadside.is_static_environment = True
        ground_curb = FakeActor(3, 6.0, y=0.0, z=0.05, extent=(0.5, 0.5, 0.1))
        ground_curb.is_static_environment = True
        off_center_building = FakeActor(4, 6.0, y=6.0, extent=(4.0, 5.5, 3.0))
        off_center_building.is_static_environment = True
        frontal = FakeActor(5, 10.0, extent=(0.5, 0.5, 1.0))
        frontal.is_static_environment = True

        self.assertAlmostEqual(
            nearest_obstacle_distance(
                ego, [ego, roadside, ground_curb, off_center_building, frontal]
            ),
            7.5,
        )

    def test_safety_zone_ignores_adjacent_lane_vehicles(self):
        ego = FakeActor(1, 0.0)  # extent = (2.0, 1.0, 1.0)
        adjacent_lane_car = FakeActor(2, 6.0, y=3.5, extent=(2.0, 1.0, 1.0))
        self.assertIsNone(nearest_obstacle_distance(ego, [ego, adjacent_lane_car]))

    def test_traffic_light_status_is_normalized_for_hud(self):
        vehicle = FakeActor(1, 0.0)
        vehicle.traffic_light = SimpleNamespace(
            get_state=lambda: SimpleNamespace(name="Red")
        )

        self.assertEqual(traffic_light_status(vehicle), "RED")
        vehicle.traffic_light = None
        self.assertEqual(traffic_light_status(vehicle), "NONE")

    def test_lane_departure_guard_corrects_right_and_left_drift(self):
        # Within lane -> unchanged
        s_ok, t_ok = apply_lane_departure_guard(0.1, 0.5, 0.4, 2.0, True)
        self.assertAlmostEqual(s_ok, 0.1)
        self.assertAlmostEqual(t_ok, 0.5)

        # Drifted right (+1.6m) -> steers left (< 0) and caps throttle
        s_right, t_right = apply_lane_departure_guard(0.2, 0.5, 1.6, 5.0, True)
        self.assertLess(s_right, 0.0)
        self.assertAlmostEqual(t_right, 0.15)

        # Off driving lane -> steers back toward center and caps throttle
        s_off, t_off = apply_lane_departure_guard(0.0, 0.4, -1.0, -5.0, False)
        self.assertGreater(s_off, 0.0)
        self.assertAlmostEqual(t_off, 0.15)

    def test_reverse_recovery_skips_red_lights_and_stopped_vehicles(self):
        stopped_car = SimpleNamespace(type_id="vehicle.tesla.model3")
        static_prop = SimpleNamespace(type_id="static.prop.streetbarrier")

        # Stopped at red light -> do not reverse
        self.assertFalse(
            should_attempt_reverse_recovery(True, False, 3.0, False, "RED", static_prop)
        )
        # Stopped behind another vehicle in traffic -> do not reverse
        self.assertFalse(
            should_attempt_reverse_recovery(True, False, 3.0, False, "NONE", stopped_car)
        )
        # Stopped by fixed prop on green/no light -> allow reverse
        self.assertTrue(
            should_attempt_reverse_recovery(True, False, 3.0, False, "GREEN", static_prop)
        )
        # Collision recovery on green/no light -> allow reverse
        self.assertTrue(
            should_attempt_reverse_recovery(True, True, 3.0, False, "NONE", stopped_car)
        )

    def test_traffic_light_stop_applies_at_red_and_yellow_trigger_box(self):
        vehicle = FakeActor(1, 0.0)
        vehicle.is_at_traffic_light = lambda: True
        self.assertTrue(should_stop_for_traffic_light(vehicle, "RED"))
        self.assertTrue(should_stop_for_traffic_light(vehicle, "YELLOW"))
        self.assertFalse(should_stop_for_traffic_light(vehicle, "GREEN"))
        self.assertFalse(should_stop_for_traffic_light(vehicle, "NONE"))

        vehicle.is_at_traffic_light = lambda: False
        self.assertFalse(should_stop_for_traffic_light(vehicle, "RED"))


if __name__ == "__main__":
    unittest.main()
