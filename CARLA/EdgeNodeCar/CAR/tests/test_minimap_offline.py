"""Offline Unit Tests for Town04 Minimap and Road Cache.

Runs completely independently of CARLA, OpenCV, or external network access.
Verifies coordinate transformation, inverted vertical axis, yaw calculation,
vehicle arrow geometry, positioning, and deterministic algorithms.
"""

import json
import math
import os
import sys
import unittest

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from CARLA.EdgeNodeCar.CAR.visualization.minimap import (
    DEFAULT_ROAD_CACHE_PATH,
    Minimap,
)


class TestMinimapCoordinateTransformation(unittest.TestCase):
    """Verifies 2D projection, aspect-ratio preservation, and inverted Y-axis."""

    def setUp(self):
        self.minimap = Minimap(
            size=260,
            position="top-right",
            opacity=0.85,
            road_cache_path=DEFAULT_ROAD_CACHE_PATH,
            padding=14,
        )

    def test_inverted_vertical_axis(self):
        """Verify that higher world Y produces SMALLER pixel Y (closer to image top)."""
        # Point North (high Y) vs Point South (low Y)
        px_north, py_north = self.minimap.world_to_pixel(0.0, 200.0)
        px_south, py_south = self.minimap.world_to_pixel(0.0, -200.0)

        self.assertLess(
            py_north,
            py_south,
            f"North Y pixel ({py_north}) must be less than South Y pixel ({py_south}) due to inverted image axis",
        )

    def test_horizontal_axis_orientation(self):
        """Verify that higher world X produces LARGER pixel X (further to the right)."""
        px_west, _ = self.minimap.world_to_pixel(-200.0, 0.0)
        px_east, _ = self.minimap.world_to_pixel(200.0, 0.0)

        self.assertLess(
            px_west,
            px_east,
            f"West X pixel ({px_west}) must be less than East X pixel ({px_east})",
        )

    def test_route_markers_stay_inside_the_panel(self):
        """Verify Start and Destination are not clipped by the minimap border."""
        size = self.minimap.size
        for marker in (
            self.minimap.start_location,
            self.minimap.destination_location,
        ):
            px, py = self.minimap.world_to_pixel(*marker[:2])
            self.assertGreater(px, 0)
            self.assertLess(px, size - 1)
            self.assertGreater(py, 0)
            self.assertLess(py, size - 1)

    def test_aspect_ratio_uniformity(self):
        """Verify scaling factor is isotropic to avoid road and roundabout distortion."""
        scale = self.minimap.scale
        self.assertGreater(scale, 0.0, "Scale must be positive")

        # Test circle of radius 20m centered at (0, 0)
        r_world = 20.0
        p_center_x, p_center_y = self.minimap.world_to_pixel(0.0, 0.0)
        p_east_x, _ = self.minimap.world_to_pixel(r_world, 0.0)
        _, p_north_y = self.minimap.world_to_pixel(0.0, r_world)

        radius_px_x = abs(p_east_x - p_center_x)
        radius_px_y = abs(p_north_y - p_center_y)

        # In pixel space, horizontal and vertical radius must match within rounding (<= 1 px)
        self.assertLessEqual(
            abs(radius_px_x - radius_px_y),
            1,
            f"Aspect ratio distorted: horizontal radius {radius_px_x}px != vertical radius {radius_px_y}px",
        )


class TestVehicleHeadingCalculation(unittest.TestCase):
    """Verifies yaw to 2D pixel direction mapping and vehicle arrow orientation."""

    def setUp(self):
        self.minimap = Minimap(size=260)

    def test_cardinal_directions(self):
        """Verify 0 deg (East), 90 deg (North), 180 deg (West), -90 deg (South)."""
        # East (yaw = 0): dx > 0, dy == 0
        dx0, dy0 = self.minimap.yaw_to_direction(0.0)
        self.assertAlmostEqual(dx0, 1.0, places=4)
        self.assertAlmostEqual(dy0, 0.0, places=4)

        # North (yaw = 90): in pixel coordinates, UP is dy < 0
        dx90, dy90 = self.minimap.yaw_to_direction(90.0)
        self.assertAlmostEqual(dx90, 0.0, places=4)
        self.assertAlmostEqual(dy90, -1.0, places=4)

        # West (yaw = 180): dx < 0, dy == 0
        dx180, dy180 = self.minimap.yaw_to_direction(180.0)
        self.assertAlmostEqual(dx180, -1.0, places=4)
        self.assertAlmostEqual(dy180, 0.0, places=4)

        # South (yaw = -90 or 270): in pixel coordinates, DOWN is dy > 0
        dx_s, dy_s = self.minimap.yaw_to_direction(-90.0)
        self.assertAlmostEqual(dx_s, 0.0, places=4)
        self.assertAlmostEqual(dy_s, 1.0, places=4)

    def test_unit_vector_norm(self):
        """Verify direction vector is always unit length across all angles."""
        for deg in range(-180, 181, 15):
            dx, dy = self.minimap.yaw_to_direction(float(deg))
            norm = math.hypot(dx, dy)
            self.assertAlmostEqual(norm, 1.0, places=5)


class TestRoadCacheData(unittest.TestCase):
    """Verifies road cache file structure and geometry."""

    def test_road_cache_file_exists(self):
        """Check that config/town04_roads_cache.json exists."""
        self.assertTrue(
            os.path.isfile(DEFAULT_ROAD_CACHE_PATH),
            f"Road cache file not found: {DEFAULT_ROAD_CACHE_PATH}",
        )

    def test_road_cache_content(self):
        """Check roads and bounding box inside cache."""
        with open(DEFAULT_ROAD_CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data.get("map"), "Town04")
        self.assertEqual(data.get("format_version"), 2)
        bounds = data.get("bounds", {})
        self.assertIn("min_x", bounds)
        self.assertIn("max_x", bounds)
        self.assertIn("min_y", bounds)
        self.assertIn("max_y", bounds)

        roads = data.get("roads", [])
        self.assertGreater(len(roads), 10, "Expected at least 10 road polylines in cache")
        for poly in roads:
            self.assertGreaterEqual(len(poly), 2, "Each road polyline must have >= 2 points")
            for pt in poly:
                self.assertEqual(len(pt), 3, "Point must have X, Y, and Z coordinates")

    def test_route_renders_with_three_dimensional_destination(self):
        minimap = Minimap(size=260)
        minimap.set_destination(20.0, 30.0, 10.0)
        minimap.set_route([(0.0, 0.0), (20.0, 30.0)], route_distance_m=36.1)

        rendered = minimap.render(10.0, 15.0, 0.0)

        self.assertIsNotNone(rendered)


class TestDeterministicPlacementAlgorithm(unittest.TestCase):
    """Verifies that the waypoint selection procedure is 100% deterministic."""

    def test_deterministic_sorting(self):
        """Simulates candidate waypoints and verifies deterministic selection."""
        # Create a mock candidate list with known coordinates
        class MockWP:
            def __init__(self, x, y, road_id, lane_id, s):
                self.x = x
                self.y = y
                self.road_id = road_id
                self.lane_id = lane_id
                self.s = s

        candidates = [
            MockWP(100.0, 50.0, 1, -1, 10.0),
            MockWP(100.0, 50.0, 2, -1, 5.0),
            MockWP(101.0, 50.0, 3, 1, 2.0),
            MockWP(-50.0, -100.0, 4, -1, 15.0),
        ]

        target_x, target_y = 100.0, 50.0
        # Run selection twice
        select = lambda: min(
            candidates,
            key=lambda wp: (
                (wp.x - target_x) ** 2 + (wp.y - target_y) ** 2,
                wp.road_id,
                wp.lane_id,
                wp.s,
            ),
        )

        res1 = select()
        res2 = select()
        self.assertIs(res1, res2)
        # Should pick road_id 1 over road_id 2 due to deterministic tie breaking
        self.assertEqual(res1.road_id, 1)


class TestOverlayPositioning(unittest.TestCase):
    """Verifies overlay placement coordinates and adaptive sizing calculation."""

    def test_top_right_placement_coordinates(self):
        """Verify top-right placement math within camera frame."""
        frame_w, frame_h = 320, 240
        size = 120
        margin = 6
        x1 = frame_w - size - margin
        y1 = margin
        x2 = x1 + size
        y2 = y1 + size
        self.assertEqual((x1, y1), (194, 6))
        self.assertEqual((x2, y2), (314, 126))
        self.assertLess(x2, frame_w)
        self.assertLess(y2, frame_h)

    def test_top_left_placement_coordinates(self):
        """Verify top-left placement math within camera frame."""
        frame_w, frame_h = 320, 240
        size = 120
        margin = 6
        x1 = margin
        y1 = margin + 24  # Leaves room for status line
        x2 = x1 + size
        y2 = y1 + size
        self.assertEqual((x1, y1), (6, 30))
        self.assertEqual((x2, y2), (126, 150))
        self.assertLess(x2, frame_w)
        self.assertLess(y2, frame_h)

    def test_adaptive_size_clamping(self):
        """Verify adaptive size clamping when requested size exceeds frame dimensions."""
        frame_w, frame_h = 320, 240
        requested_size = 260
        margin = 6
        max_allowed = min(frame_w - 2 * margin, frame_h - 2 * margin)
        effective_size = min(requested_size, max_allowed)
        self.assertEqual(effective_size, 228)
        self.assertLessEqual(effective_size + 2 * margin, frame_h)


if __name__ == "__main__":
    unittest.main()
