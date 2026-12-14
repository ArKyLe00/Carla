import argparse
import csv
import json
import math
import os
import queue
import random
import threading
import time
import traceback
from datetime import datetime
from types import SimpleNamespace

try:
    import numpy as np
except ImportError:
    np = None

from CARLA.EdgeNodeCar.CAR.navigation.edge_client import blend_model_and_navigation_steering


CAMERA_WIDTH, CAMERA_HEIGHT = 640, 480
DISPLAY_WIDTH, DISPLAY_HEIGHT = 1280, 720
CAMERA_FOV = 90.0
CAMERA_HEIGHT_M = 2.0
CHASE_CAMERA_OFFSET_M = (-6.0, 0.0, 3.0)
CHASE_CAMERA_PITCH_DEG = -12.0
LANE_HALF_WIDTH_M = 1.8
DETECTION_CLASSES = [0, 1, 2, 3, 5, 7]
LEAD_CLASSES = {2, 3, 5, 7}
OBSTACLE_CLEARANCE_HYSTERESIS_M = 0.5
BRAKING_DECELERATION_MPS2 = 5.0
REACTION_TIME_S = 1.0
BLOCKED_RECOVERY_DELAY_S = 1.5
MAX_REVERSE_RECOVERY_M = 3.0
MAX_BREADCRUMB_DISTANCE_M = 20.0
BREADCRUMB_SPACING_M = 0.4
VEHICLE_WHEELBASE_M = 2.7
MAX_REVERSE_RECOVERY_S = 4.0
MAX_REVERSE_SPEED_KMH = 4.0
MIN_REVERSE_CLEARANCE_M = 4.0
REVERSE_STOP_CLEARANCE_M = 1.5
REVERSE_RECOVERY_THROTTLE = 0.65
REVERSE_NO_MOTION_TIMEOUT_S = 1.0
MIN_REVERSE_PROGRESS_M = 0.15


class YoloWorker:
    def __init__(self, weights, device, half):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.device = device
        self.half = half
        self.input = queue.Queue(maxsize=1)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.result = None
        self.error = None
        self.thread = threading.Thread(target=self._run, name="yolo-inference", daemon=True)
        self.thread.start()

    def submit(self, frame_number, frame):
        try:
            self.input.put_nowait((frame_number, frame.copy()))
        except queue.Full:
            try:
                self.input.get_nowait()
            except queue.Empty:
                pass
            self.input.put_nowait((frame_number, frame.copy()))

    def latest(self):
        with self.lock:
            if self.error is not None:
                raise RuntimeError("YOLO inference failed") from self.error
            return self.result

    def _run(self):
        while not self.stop_event.is_set():
            try:
                frame_number, frame = self.input.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                started = time.perf_counter()
                inference_args = {
                    "device": self.device,
                    "verbose": False,
                    "classes": DETECTION_CLASSES,
                    "imgsz": 320,
                }
                if self.half:
                    inference_args["quantize"] = 16
                result = self.model(
                    frame,
                    **inference_args,
                )[0]
                elapsed_ms = (time.perf_counter() - started) * 1000
                boxes = result.boxes.xyxy.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)
                item = (frame_number, elapsed_ms, boxes, classes)
                with self.lock:
                    self.result = item
            except Exception as exc:
                with self.lock:
                    self.error = exc
                self.stop_event.set()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=5.0)
        if self.thread.is_alive():
            print("[cleanup] YOLO worker did not stop within 5 seconds")


def parse_args():
    parser = argparse.ArgumentParser(description="Live CARLA KITTI controller / autopilot demo")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument(
        "--town",
        default="Town04",
        help=(
            "CARLA map to use: Town01, Town01_Opt, Town02, Town02_Opt, "
            "Town04, or Town04_Opt"
        ),
    )
    parser.add_argument("--weights", default=r"steer_model.pth", help="Kritty steering state-dict path")
    parser.add_argument("--norm", default=r"steer_normalisation_params.csv", help="Kritty steering normalisation parameters")
    parser.add_argument("--fusion-weights", default=None,
                        help="optional multimodal RGB/depth/semantic/LiDAR/radar checkpoint")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--yolo-weights", default="yolov8n.pt")
    parser.add_argument("--yolo-device", default=None, help="Ultralytics device, e.g. cpu or 0")
    parser.add_argument("--yolo-half", action="store_true")
    parser.add_argument("--no-yolo", action="store_true", help="disable object detection")
    parser.add_argument("--vehicles", type=int, default=20, help="number of NPC vehicles")
    parser.add_argument("--target-speed", type=float, default=25.0, help="model-mode speed in km/h")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="stop after this simulation time")
    parser.add_argument("--fixed-delta", type=float, default=0.05, help="simulation step in seconds")
    parser.add_argument("--video", default=None, help="optional output video path")
    parser.add_argument("--no-display", action="store_true", help="run without an OpenCV window")
    parser.add_argument("--start-model", dest="start_autopilot", action="store_false",
                        help="start with the KITTI controller instead of CARLA autopilot")
    parser.set_defaults(start_autopilot=True)
    parser.add_argument(
        "--minimap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable road minimap overlay and route planning (default: enabled)",
    )
    parser.add_argument("--minimap-position", choices=("top-right", "top-left"), default="top-right",
                        help="minimap overlay position on display (default: top-right)")
    parser.add_argument("--minimap-size", type=int, default=260,
                        help="minimap pixel dimensions (width and height, default: 260)")
    parser.add_argument("--minimap-opacity", type=float, default=0.85,
                        help="minimap overlay opacity between 0.0 and 1.0 (default: 0.85)")
    parser.add_argument("--refresh-map-cache", action="store_true",
                        help="force re-extracting map road topology from live CARLA world")
    parser.add_argument("--steer-bias", type=float, default=0.0,
                        help="manual steering bias offset trim to subtract from model output")
    parser.add_argument("--symmetric", action=argparse.BooleanOptionalAction, default=True,
                        help="enable anti-bias symmetric inference 0.5 * (f(x) - f(flip(x))) (default: enabled)")
    parser.add_argument("--destination", nargs=2, type=float, default=None, metavar=("X", "Y"),
                        help="optional explicit destination world coordinates X Y (default: snaps to minimap destination)")
    parser.add_argument("--edge-nav-url", default=None,
                        help="EdgeServerNavigation URL (e.g. http://192.168.1.50:8000 or http://127.0.0.1:8000)")
    parser.add_argument("--edge-steer-mode", choices=("blend", "nav_only", "model_only"), default="nav_only",
                        help="how EdgeNodeCar combines model steering with EdgeServerNavigation nav_steer (default: nav_only)")
    parser.add_argument("--edge-timeout", type=float, default=0.06,
                        help="per-tick timeout in seconds before falling back to local cached route (default: 0.06)")
    parser.add_argument("--edge-step-stride", type=int, default=1,
                        help="query EdgeServerNavigation every N ticks (default: 1 = every tick)")
    return parser.parse_args()


def safe_destroy(client, carla, actors):
    alive_actors = [actor for actor in actors if actor is not None]
    if not alive_actors:
        return
    try:
        responses = client.apply_batch(
            [carla.command.DestroyActor(actor.id) for actor in alive_actors]
        )
        if responses is not None:
            for response in responses:
                if response.error:
                    print(f"[cleanup] Actor destruction failed: {response.error}")
    except Exception as exc:
        print(f"[cleanup] Could not destroy all CARLA actors: {exc}")


def speed_kmh(vehicle):
    velocity = vehicle.get_velocity()
    return 3.6 * (velocity.x**2 + velocity.y**2 + velocity.z**2) ** 0.5


def signed_speed_kmh(vehicle):
    velocity = vehicle.get_velocity()
    yaw = math.radians(vehicle.get_transform().rotation.yaw)
    return 3.6 * (velocity.x * math.cos(yaw) + velocity.y * math.sin(yaw))


def chase_camera_transform(carla):
    return carla.Transform(
        carla.Location(
            x=CHASE_CAMERA_OFFSET_M[0],
            y=CHASE_CAMERA_OFFSET_M[1],
            z=CHASE_CAMERA_OFFSET_M[2],
        ),
        carla.Rotation(pitch=CHASE_CAMERA_PITCH_DEG),
    )


class _EnvironmentObstacle:
    def __init__(self, environment_object):
        self.id = ("environment", environment_object.id)
        self.bounding_box = environment_object.bounding_box
        self._transform = SimpleNamespace(
            location=self.bounding_box.location,
            rotation=self.bounding_box.rotation,
        )
        self.is_static_environment = True

    def get_transform(self):
        return self._transform


class StaticObstacleIndex:
    CELL_SIZE_M = 20.0
    LABELS = (
        "Buildings",
        "Fences",
        "GuardRail",
        "Poles",
        "Static",
        "TrafficSigns",
        "Walls",
    )

    def __init__(self, world, carla):
        get_objects = getattr(world, "get_environment_objects", None)
        if get_objects is None:
            raise RuntimeError(
                "This safety mode requires CARLA's environment-object API to "
                "detect fixed map obstacles."
            )

        obstacles = {}
        for label_name in self.LABELS:
            label = getattr(carla.CityObjectLabel, label_name, None)
            if label is None:
                raise RuntimeError(
                    f"CARLA does not provide the {label_name} environment-object label."
                )
            for item in get_objects(label):
                obstacles[item.id] = _EnvironmentObstacle(item)

        self.obstacle_count = len(obstacles)
        self._cells = {}
        for obstacle in obstacles.values():
            box = obstacle.bounding_box
            yaw = math.radians(obstacle.get_transform().rotation.yaw)
            half_x = (
                abs(math.cos(yaw)) * abs(box.extent.x)
                + abs(math.sin(yaw)) * abs(box.extent.y)
            )
            half_y = (
                abs(math.sin(yaw)) * abs(box.extent.x)
                + abs(math.cos(yaw)) * abs(box.extent.y)
            )
            center = box.location
            min_cell_x = math.floor((center.x - half_x) / self.CELL_SIZE_M)
            max_cell_x = math.floor((center.x + half_x) / self.CELL_SIZE_M)
            min_cell_y = math.floor((center.y - half_y) / self.CELL_SIZE_M)
            max_cell_y = math.floor((center.y + half_y) / self.CELL_SIZE_M)
            for cell_x in range(min_cell_x, max_cell_x + 1):
                for cell_y in range(min_cell_y, max_cell_y + 1):
                    self._cells.setdefault((cell_x, cell_y), []).append(obstacle)

    def nearby(self, x, y, radius_m):
        min_cell_x = math.floor((x - radius_m) / self.CELL_SIZE_M)
        max_cell_x = math.floor((x + radius_m) / self.CELL_SIZE_M)
        min_cell_y = math.floor((y - radius_m) / self.CELL_SIZE_M)
        max_cell_y = math.floor((y + radius_m) / self.CELL_SIZE_M)
        candidates = {}
        for cell_x in range(min_cell_x, max_cell_x + 1):
            for cell_y in range(min_cell_y, max_cell_y + 1):
                for obstacle in self._cells.get((cell_x, cell_y), ()):
                    candidates[obstacle.id] = obstacle
        return list(candidates.values())


def nearest_obstacle(ego, actors, reverse=False):
    ego_transform = ego.get_transform()
    ego_box = ego.bounding_box
    ego_yaw = math.radians(ego_transform.rotation.yaw)
    cos_yaw, sin_yaw = math.cos(ego_yaw), math.sin(ego_yaw)
    nearest_actor = None
    nearest = None

    for actor in actors:
        if actor.id == ego.id:
            continue
        actor_transform = actor.get_transform()
        actor_box = actor.bounding_box
        dx = actor_transform.location.x - ego_transform.location.x
        dy = actor_transform.location.y - ego_transform.location.y
        ego_box_loc_z = float(getattr(getattr(ego_box, "location", None), "z", 0.0))
        dz = actor_transform.location.z - (ego_transform.location.z + ego_box_loc_z)
        forward = (dx * cos_yaw + dy * sin_yaw) * (-1.0 if reverse else 1.0)
        lateral = -dx * sin_yaw + dy * cos_yaw

        relative_yaw = math.radians(
            actor_transform.rotation.yaw - ego_transform.rotation.yaw
        )
        cos_relative = abs(math.cos(relative_yaw))
        sin_relative = abs(math.sin(relative_yaw))
        actor_forward_extent = (
            cos_relative * abs(actor_box.extent.x)
            + sin_relative * abs(actor_box.extent.y)
        )
        actor_lateral_extent = (
            sin_relative * abs(actor_box.extent.x)
            + cos_relative * abs(actor_box.extent.y)
        )
        # Reverse checks flip longitudinal, but not lateral or vertical, coordinates.
        actor_front_x = forward + actor_forward_extent
        if actor_front_x <= 0.0:
            # The obstacle is behind the selected travel direction.
            continue
        if forward < 0.0 and actor_front_x < ego_box.extent.x:
            # The obstacle does not overlap the vehicle along the selected travel direction.
            continue

        if forward >= ego_box.extent.x + actor_forward_extent:
            forward_gap = forward - ego_box.extent.x - actor_forward_extent
        else:
            # Front-side overlap (alongside front bumper or front portion of ego)
            forward_gap = 0.0

        lateral_gap = max(
            0.0, abs(lateral) - ego_box.extent.y - actor_lateral_extent
        )
        vertical_gap = max(
            0.0, abs(dz) - abs(ego_box.extent.z) - abs(actor_box.extent.z)
        )
        if getattr(actor, "is_static_environment", False):
            actor_top_z = actor_transform.location.z + abs(actor_box.extent.z)
            oversized_off_center = (
                actor_lateral_extent > 2.0
                and abs(lateral) > ego_box.extent.y + 1.5
            )
            if (
                lateral_gap > 0.0
                or vertical_gap > 0.25
                or actor_top_z <= ego_transform.location.z + 0.20
                or oversized_off_center
            ):
                continue
        else:
            if lateral_gap > 0.0 or vertical_gap > 0.5:
                continue
        distance = math.sqrt(
            forward_gap**2 + lateral_gap**2 + vertical_gap**2
        )
        if nearest is None or distance < nearest:
            nearest = distance
            nearest_actor = actor

    return nearest_actor, nearest


def nearest_obstacle_distance(ego, actors):
    return nearest_obstacle(ego, actors)[1]


def route_clears_obstacle(route_polyline, current_x, current_y, obstacle):
    if len(route_polyline) < 2:
        return False

    center = obstacle.get_transform().location
    extent = obstacle.bounding_box.extent
    clearance_radius = (
        math.hypot(abs(extent.x), abs(extent.y))
        + LANE_HALF_WIDTH_M
        + 0.5
    )
    closest_index = min(
        range(len(route_polyline)),
        key=lambda index: (
            (route_polyline[index][0] - current_x) ** 2
            + (route_polyline[index][1] - current_y) ** 2
        ),
    )
    if closest_index >= len(route_polyline) - 1:
        return False
    remaining_distance = 0.0
    minimum_distance_sq = float("inf")
    for index in range(closest_index, len(route_polyline) - 1):
        start = route_polyline[index]
        end = route_polyline[index + 1]
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length_sq = dx * dx + dy * dy
        if length_sq <= 1e-12:
            distance_sq = (center.x - start[0]) ** 2 + (center.y - start[1]) ** 2
        else:
            fraction = max(
                0.0,
                min(
                    1.0,
                    ((center.x - start[0]) * dx + (center.y - start[1]) * dy)
                    / length_sq,
                ),
            )
            closest_x = start[0] + fraction * dx
            closest_y = start[1] + fraction * dy
            distance_sq = (center.x - closest_x) ** 2 + (center.y - closest_y) ** 2
        minimum_distance_sq = min(minimum_distance_sq, distance_sq)
        remaining_distance += math.sqrt(length_sq)
        if remaining_distance >= 15.0:
            break

    return minimum_distance_sq > clearance_radius * clearance_radius


def obstacle_avoidance_radius(obstacle):
    extent = obstacle.bounding_box.extent
    return min(
        100.0,
        max(
            2.5,
            math.hypot(abs(extent.x), abs(extent.y)) + LANE_HALF_WIDTH_M + 0.5,
        ),
    )


def is_fixed_obstacle(actor):
    return getattr(actor, "is_static_environment", False) or str(
        getattr(actor, "type_id", "")
    ).startswith("static.prop.")


def record_breadcrumb(
    breadcrumbs,
    x,
    y,
    max_history_m=MAX_BREADCRUMB_DISTANCE_M,
    min_spacing_m=BREADCRUMB_SPACING_M,
):
    point = (float(x), float(y))
    if not breadcrumbs:
        breadcrumbs.append(point)
        return
    if math.hypot(point[0] - breadcrumbs[-1][0], point[1] - breadcrumbs[-1][1]) < min_spacing_m:
        return
    breadcrumbs.append(point)
    total = 0.0
    keep_from = len(breadcrumbs) - 1
    while keep_from > 0:
        p1 = breadcrumbs[keep_from]
        p0 = breadcrumbs[keep_from - 1]
        total += math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if total >= max_history_m:
            break
        keep_from -= 1
    if keep_from > 0:
        del breadcrumbs[:keep_from]


def reverse_recovery_steer(
    current_x,
    current_y,
    current_yaw_deg,
    route_polyline,
    route_index=0,
    reverse_lookback_m=3.0,
    breadcrumbs=None,
):
    target = None
    if breadcrumbs and len(breadcrumbs) >= 2:
        index = len(breadcrumbs) - 1
        lookback = 0.0
        target = breadcrumbs[-1]
        while index > 0 and lookback < reverse_lookback_m:
            previous = breadcrumbs[index - 1]
            point = breadcrumbs[index]
            lookback += math.hypot(point[0] - previous[0], point[1] - previous[1])
            index -= 1
            target = previous
    elif route_polyline:
        index = max(0, min(int(route_index), len(route_polyline) - 1))
        target = route_polyline[index]
        lookback = 0.0
        while index > 0 and lookback < reverse_lookback_m:
            previous = route_polyline[index - 1]
            point = route_polyline[index]
            lookback += math.hypot(point[0] - previous[0], point[1] - previous[1])
            index -= 1
            target = previous

    yaw_rad = math.radians(float(current_yaw_deg))
    if target is None or math.hypot(target[0] - current_x, target[1] - current_y) < 0.5:
        target = (
            current_x - math.cos(yaw_rad) * reverse_lookback_m,
            current_y - math.sin(yaw_rad) * reverse_lookback_m,
        )

    dx = target[0] - current_x
    dy = target[1] - current_y
    # Transform target into vehicle's own frame (+X forward, +Y right in CARLA)
    # and steer toward the side the target is on using Pure Pursuit.
    dy_local = -dx * math.sin(yaw_rad) + dy * math.cos(yaw_rad)
    lookahead_sq = max(dx * dx + dy * dy, 0.25)
    curvature = (2.0 * dy_local) / lookahead_sq
    steer_rad = math.atan(VEHICLE_WHEELBASE_M * curvature)
    return max(-0.5, min(0.5, steer_rad / math.radians(35.0)))


def required_braking_distance(speed_kmh):
    speed_mps = max(0.0, float(speed_kmh)) / 3.6
    return (
        speed_mps * REACTION_TIME_S
        + speed_mps**2 / (2.0 * BRAKING_DECELERATION_MPS2)
    )


def should_apply_emergency_brake(active, obstacle_distance, speed_kmh=0.0):
    if obstacle_distance is None:
        return False
    stopping_distance = required_braking_distance(speed_kmh)
    limit = (
        stopping_distance + OBSTACLE_CLEARANCE_HYSTERESIS_M
        if active
        else stopping_distance
    )
    return obstacle_distance <= limit


def reverse_recovery_clearance_issue(
    lidar_clearance_m,
    rear_clearance_m,
    minimum_clearance_m=MIN_REVERSE_CLEARANCE_M,
):
    if lidar_clearance_m is None:
        return "rear LiDAR unavailable"
    if rear_clearance_m is None:
        return "rear clearance unavailable"
    if rear_clearance_m < minimum_clearance_m:
        return (
            f"rear clearance {rear_clearance_m:.1f} m is below "
            f"{minimum_clearance_m:.1f} m"
        )
    return None


def reverse_recovery_has_stalled(
    elapsed_s,
    distance_m,
    timeout_s=REVERSE_NO_MOTION_TIMEOUT_S,
    minimum_progress_m=MIN_REVERSE_PROGRESS_M,
):
    return elapsed_s >= timeout_s and distance_m < minimum_progress_m


def should_attempt_reverse_recovery(
    failsafe_active,
    collision_recovery_pending,
    blocked_stationary_s,
    reverse_recovery_attempted,
    traffic_light_state,
    nearest_actor,
    delay_s=BLOCKED_RECOVERY_DELAY_S,
):
    """Allow reverse recovery only for collisions or fixed obstacles, never at red lights or traffic stops."""
    if not failsafe_active or reverse_recovery_attempted:
        return False
    if blocked_stationary_s < delay_s:
        return False
    if str(traffic_light_state).upper() in ("RED", "YELLOW"):
        return False
    if collision_recovery_pending:
        return True
    if nearest_actor is not None and is_fixed_obstacle(nearest_actor):
        return True
    return False


def lane_state(world_map, vehicle, carla):
    """Return signed lateral offset (+ = right of lane centre), yaw error (deg), and on_driving flag."""
    if world_map is None:
        return 0.0, 0.0, True
    loc = vehicle.get_location()
    wp = world_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    if wp is None:
        return 0.0, 0.0, False
    under = world_map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Any)
    on_driving = under is not None and under.lane_type == carla.LaneType.Driving
    t = wp.transform
    r = t.get_right_vector()
    lateral = (loc.x - t.location.x) * r.x + (loc.y - t.location.y) * r.y
    yaw_err = (vehicle.get_transform().rotation.yaw - t.rotation.yaw + 180.0) % 360.0 - 180.0
    return float(lateral), float(yaw_err), bool(on_driving)


def apply_lane_departure_guard(
    steer,
    throttle,
    lateral_offset_m,
    yaw_err_deg,
    on_driving,
    max_lateral_m=1.2,
):
    """Steer back toward lane centre and cap throttle when drifting off the driving lane."""
    if on_driving and abs(lateral_offset_m) <= max_lateral_m:
        return float(steer), float(throttle)
    guarded_throttle = min(float(throttle), 0.15)
    guarded_steer = max(-1.0, min(1.0, -0.35 * float(lateral_offset_m) - 0.02 * float(yaw_err_deg)))
    return guarded_steer, guarded_throttle


def traffic_light_status(vehicle):
    light = vehicle.get_traffic_light()
    if light is None:
        return "NONE"
    state = light.get_state()
    return str(getattr(state, "name", state)).rsplit(".", 1)[-1].upper()


def should_stop_for_traffic_light(vehicle, traffic_light_state):
    """Stop when approaching/at a RED or YELLOW traffic light."""
    if str(traffic_light_state).upper() not in ("RED", "YELLOW"):
        return False
    at_light = getattr(vehicle, "is_at_traffic_light", None)
    if callable(at_light):
        return bool(at_light())
    return True


def find_lead(boxes, classes, width, height):
    cx, cy = width / 2.0, height / 2.0
    focal = width / (2.0 * np.tan(np.radians(CAMERA_FOV / 2.0)))
    lead = None
    for box, class_id in zip(boxes, classes):
        x1, _, x2, y2 = box
        if class_id not in LEAD_CLASSES or y2 <= cy + 3:
            continue
        distance = focal * CAMERA_HEIGHT_M / (y2 - cy)
        lateral = ((x1 + x2) / 2.0 - cx) * distance / focal
        if abs(lateral) < LANE_HALF_WIDTH_M and (lead is None or distance < lead[0]):
            lead = (distance, x1, y2, x2)
    return lead


def main():
    args = parse_args()

    try:
        import cv2
        import torch
    except ImportError as exc:
        raise RuntimeError("This demo requires OpenCV and PyTorch to be installed") from exc

    try:
        from CARLA.EdgeNodeCar.CAR.kritty_motion_controller import (
            KrittySteeringController,
            build_carla_sensor_features,
        )
        from CARLA.EdgeNodeCar.CAR.fused_control_model import (
            FusedSteeringController,
            build_runtime_state,
        )
        from CARLA.EdgeNodeCar.CAR.fused_carla_sensors import (
            FusionSensorRig,
            ReverseRecoverySensorRig,
        )
    except ImportError as exc:
        raise RuntimeError("Steering controller modules must be available in the project directory") from exc

    try:
        import carla
    except ImportError as exc:
        raise RuntimeError("CARLA Python API is unavailable; run with CARLA's Python environment") from exc

    if args.fixed_delta <= 0:
        raise ValueError("--fixed-delta must be greater than zero")
    if args.vehicles < 0:
        raise ValueError("--vehicles cannot be negative")
    if args.target_speed < 0:
        raise ValueError("--target-speed cannot be negative")
    if args.fusion_weights and not os.path.isfile(args.fusion_weights):
        raise FileNotFoundError(f"Fused controller weights not found: {args.fusion_weights}")
    if not args.fusion_weights and not os.path.isfile(args.weights):
        raise FileNotFoundError(f"KITTI controller weights not found: {args.weights}")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    fusion_model = (
        FusedSteeringController(args.fusion_weights, device)
        if args.fusion_weights else None
    )
    model = (
        None if fusion_model is not None
        else KrittySteeringController(args.weights, args.norm, device)
    )

    yolo_device = args.yolo_device or ("0" if device == "cuda" else "cpu")
    yolo = None if args.no_yolo else YoloWorker(args.yolo_weights, yolo_device, args.yolo_half)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("results", exist_ok=True)
    csv_path = os.path.join("results", f"live_{stamp}.csv")

    client = world = tm = ego = None
    original_settings = None
    static_obstacle_index = None
    reverse_sensor_rig = None
    sensors, actors = [], []
    camera_queue = queue.Queue(maxsize=1)
    writer = telemetry = None
    planned_route_distance = route_progress_m = 0.0
    navigation_steer = None
    status, error_text = "ok", ""
    sim_time_run = model_time_run = distance = model_distance_run = 0.0
    frames_run = yolo_runs_run = 0
    pipeline_sum_run = yolo_sum_run = 0.0
    previous_location = None
    steer_previous = 0.0
    state = {"auto": args.start_autopilot}
    failsafe_active = False
    collision_recovery_pending = False
    last_collision_count = 0
    blocked_stationary_s = 0.0
    reverse_recovery_active = False
    reverse_recovery_attempted = False
    reverse_start_location = None
    reverse_elapsed_s = 0.0
    reverse_start_collision_count = 0
    reverse_lidar_clearance_m = None
    reverse_sonar_clearance_m = None
    reverse_actor_clearance_m = None
    reverse_recovery_blocked = False
    reverse_recovery_reason = ""
    breadcrumbs = []
    chase_camera_queue = queue.Queue(maxsize=1)
    last_traffic_light_state = None
    safety_stop_frames = 0
    stats = {"collisions": 0, "invasions": 0, "collisions_model": 0, "invasions_model": 0}
    stats_lock = threading.Lock()
    started_at = time.perf_counter()
    yolo_frame_number = -1
    yolo_ms = 0.0
    yolo_boxes = np.empty((0, 4), dtype=np.float32)
    yolo_classes = np.empty((0,), dtype=int)

    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(30.0)
        requested_town = (args.town or "Town04").strip()
        requested_town_short = (
            requested_town.replace("\\", "/").rstrip("/").split("/")[-1].lower()
        )
        supported_towns = {
            "town01",
            "town01_opt",
            "town02",
            "town02_opt",
            "town04",
            "town04_opt",
        }
        if requested_town_short not in supported_towns:
            raise ValueError(
                "Supported maps are Town01, Town01_Opt, Town02, Town02_Opt, "
                f"Town04, and Town04_Opt (got {requested_town!r})"
            )
        world = client.get_world()
        active_map_short = world.get_map().name.replace("\\", "/").rstrip("/").split("/")[-1].lower()
        if active_map_short != requested_town_short:
            world = client.load_world(requested_town)
        static_obstacle_index = StaticObstacleIndex(world, carla)
        print(
            f"[safety] Indexed {static_obstacle_index.obstacle_count} fixed map obstacles."
        )
        spawn_points = world.get_map().get_spawn_points()
        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = args.fixed_delta
        world.apply_settings(settings)

        tm = client.get_trafficmanager(args.tm_port)
        tm.set_synchronous_mode(True)
        blueprints = world.get_blueprint_library()


        if not spawn_points:
            raise RuntimeError("The current CARLA map has no vehicle spawn points")
        # Fixed starting point (spawn index 0) for consistent mission start
        ego_spawn = spawn_points[0]
        traffic_spawn_points = spawn_points[1:]
        random.Random(2026).shuffle(traffic_spawn_points)

        ego_bp = blueprints.find("vehicle.tesla.model3")
        ego = world.try_spawn_actor(ego_bp, ego_spawn)
        if ego is None:
            raise RuntimeError("Could not spawn the ego vehicle at the selected spawn point")
        actors.append(ego)
        ego.set_autopilot(state["auto"], tm.get_port())

        vehicle_bps = [
            blueprint for blueprint in blueprints.filter("vehicle.*")
            if int(blueprint.get_attribute("number_of_wheels")) == 4
        ]
        for spawn in traffic_spawn_points[:args.vehicles]:
            npc = world.try_spawn_actor(random.choice(vehicle_bps), spawn)
            if npc is not None:
                npc.set_autopilot(True, tm.get_port())
                actors.append(npc)

        camera_bp = blueprints.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(CAMERA_WIDTH))
        camera_bp.set_attribute("image_size_y", str(CAMERA_HEIGHT))
        camera_bp.set_attribute("fov", str(CAMERA_FOV))
        camera = world.spawn_actor(
            camera_bp,
            carla.Transform(carla.Location(x=1.5, z=CAMERA_HEIGHT_M)),
            attach_to=ego,
        )
        sensors.append(camera)
        camera.listen(camera_queue.put)
        chase_camera_bp = blueprints.find("sensor.camera.rgb")
        chase_camera_bp.set_attribute("image_size_x", str(DISPLAY_WIDTH))
        chase_camera_bp.set_attribute("image_size_y", str(DISPLAY_HEIGHT))
        chase_camera_bp.set_attribute("fov", str(CAMERA_FOV))
        chase_camera = world.spawn_actor(
            chase_camera_bp,
            chase_camera_transform(carla),
            attach_to=ego,
        )
        sensors.append(chase_camera)
        chase_camera.listen(chase_camera_queue.put)
        reverse_sensor_rig = ReverseRecoverySensorRig(
            world,
            ego,
            carla,
            args.fixed_delta,
        )
        sensors.extend(reverse_sensor_rig.actors)
        fusion_rig = None
        if fusion_model is not None:
            fusion_rig = FusionSensorRig(
                world, ego, carla, args.fixed_delta,
                CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FOV,
            )
            sensors.extend(fusion_rig.actors)

        collision_bp = blueprints.find("sensor.other.collision")
        collision_sensor = world.spawn_actor(
            collision_bp, carla.Transform(), attach_to=ego
        )
        sensors.append(collision_sensor)

        lane_bp = blueprints.find("sensor.other.lane_invasion")
        lane_sensor = world.spawn_actor(lane_bp, carla.Transform(), attach_to=ego)
        sensors.append(lane_sensor)


        def record_event(_event, stat_key, model_key):
            _ = _event
            with stats_lock:
                stats[stat_key] += 1
                if not state["auto"]:
                    stats[model_key] += 1

        collision_sensor.listen(
            lambda event: record_event(event, "collisions", "collisions_model")
        )
        lane_sensor.listen(
            lambda event: record_event(event, "invasions", "invasions_model")
        )

        telemetry = open(csv_path, "w", newline="", encoding="utf-8")
        telemetry_writer = csv.writer(telemetry)
        telemetry_writer.writerow([
            "sim_time_s", "world_frame", "camera_frame", "sensor_lag_frames",
            "mode", "speed_kmh", "signed_speed_kmh", "autopilot_steer", "steer_raw",
            "navigation_steer", "steer_command", "throttle", "brake",
            "route_progress_m", "steer_ms", "yolo_ms",
            "yolo_age_frames", "pipeline_ms", "detections", "lead_distance_m",
            "collisions", "lane_invasions", "distance_m",
            "obstacle_distance_m", "failsafe_active", "traffic_light_state",
            "navigation_state", "navigation_maneuver", "edge_latency_ms",
            "edge_using_fallback", "remaining_route_m",
            "obstacle_actor_id", "obstacle_type", "failsafe_reason",
            "reverse_recovery_state", "reverse_recovery_reason",
            "blocked_stationary_s", "reverse_elapsed_s", "reverse_distance_m",
            "reverse_requested", "reverse_control_applied",
            "reverse_gear", "manual_gear_shift", "hand_brake_applied",
            "rear_lidar_clearance_m", "rear_sonar_clearance_m",
            "rear_actor_clearance_m", "rear_clearance_min_m",
            "lane_lateral_offset_m", "lane_yaw_err_deg", "on_driving_lane",
        ])
        carla_map = world.get_map()

        minimap = None
        if args.minimap:
            from CARLA.EdgeNodeCar.CAR.visualization.minimap import (
                Minimap,
                road_cache_has_elevation,
                road_cache_path_for_map,
            )

            map_name = world.get_map().name
            road_cache_path = road_cache_path_for_map(map_name)
            carla_map_arg = (
                world.get_map()
                if args.refresh_map_cache or not road_cache_has_elevation(road_cache_path)
                else None
            )
            minimap = Minimap(
                size=args.minimap_size,
                position=args.minimap_position,
                opacity=args.minimap_opacity,
                carla_map=carla_map_arg,
                road_cache_path=road_cache_path,
                map_name=map_name,
                preferred_start=(
                    ego_spawn.location.x,
                    ego_spawn.location.y,
                    ego_spawn.location.z,
                ),
                show_default_markers=not bool(args.edge_nav_url),
            )
            print(
                f"[minimap] Enabled for {map_name} "
                f"({args.minimap_position}, size={args.minimap_size}px, "
                f"opacity={args.minimap_opacity}, "
                f"start={minimap.start_location}, "
                f"destination={minimap.destination_location}, "
                f"cache={road_cache_path})"
            )

        if not args.no_display:
            cv2.namedWindow("CARLA live demo", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("CARLA live demo", DISPLAY_WIDTH, DISPLAY_HEIGHT)
        print("[ready] CARLA live demo")
        print("[keys] m: follow route / model control | a: CARLA autopilot | d: pick new destination | q / Esc: quit")

        router = None
        route_follower = None
        NavigationState = None
        route_active = False
        edge_client = None
        edge_inst = None
        submitted_static_obstacles = set()

        try:
            # Determine destination: CLI argument or minimap destination
            dest_coords = None
            if args.destination:
                dest_coords = (float(args.destination[0]), float(args.destination[1]))
                if minimap is not None:
                    minimap.set_destination(*dest_coords)
            elif minimap is not None:
                dest_coords = minimap.destination_location

            if args.edge_nav_url:
                from CARLA.EdgeNodeCar.CAR.navigation.edge_client import EdgeNavClient

                # When Edge Navigation is active, hand control to Model + Edge Nav (not CARLA autopilot)
                state["auto"] = False
                ego.set_autopilot(False, tm.get_port())

                edge_client = EdgeNavClient(
                    base_url=args.edge_nav_url,
                    step_timeout_s=args.edge_timeout,
                    step_stride=args.edge_step_stride,
                    target_speed_kmh=args.target_speed,
                    arrival_radius_m=5.0,
                )
                wait_for_ui = args.destination is None
                edge_plan = edge_client.plan_route(
                    map_name=world.get_map().name,
                    origin=(ego_spawn.location.x, ego_spawn.location.y, ego_spawn.rotation.yaw),
                    origin_z=ego_spawn.location.z,
                    destination=dest_coords if not wait_for_ui else None,
                    wait_for_destination=wait_for_ui,
                )
                if edge_plan is not None:
                    planned_route_distance = edge_plan.total_distance_m
                    if edge_plan.polyline_2d:
                        if minimap is not None:
                            minimap.set_destination(*edge_plan.destination)
                            minimap.set_route(edge_plan.polyline_2d, edge_plan.total_distance_m)
                        print(
                            f"[EdgeServerNavigation] Connected to {args.edge_nav_url} | "
                            f"route_id={edge_plan.route_id}, {len(edge_plan.polyline_2d)} waypoints, "
                            f"{edge_plan.total_distance_m:.1f} m to ({edge_plan.destination[0]:.1f}, {edge_plan.destination[1]:.1f})"
                        )
                    else:
                        print(
                            f"[EdgeServerNavigation] Connected to {args.edge_nav_url} | "
                            f"route_id={edge_plan.route_id} | Waiting for destination selection on /dashboard..."
                        )
                    route_active = True
                else:
                    print("[EdgeServerNavigation] Warning: no route returned; falling back to local router")
                    edge_client.close()
                    edge_client = None

            if edge_client is None:
                from CARLA.EdgeNodeCar.CAR.navigation.router import RoadRouter
                from CARLA.EdgeNodeCar.CAR.navigation.route_follower import RouteFollower, NavigationState

                router = RoadRouter(world.get_map(), resolution_m=2.0)
                route_follower = RouteFollower(target_speed_kmh=args.target_speed, arrival_radius_m=2.5)

                if dest_coords is not None:
                    plan = router.plan_route(
                        (
                            ego_spawn.location.x,
                            ego_spawn.location.y,
                            ego_spawn.location.z,
                        ),
                        dest_coords,
                        origin_heading=ego_spawn.rotation.yaw,
                    )
                    if plan.success:
                        planned_route_distance = plan.total_distance_m
                        route_follower.set_route(plan)
                        if minimap is not None:
                            minimap.set_route(plan.polyline_2d, plan.total_distance_m)
                        route_active = True
                        print(
                            f"[route] Planned valid road route: {len(plan.polyline_2d)} waypoints, "
                            f"{plan.total_distance_m:.1f} m to destination ({dest_coords[0]:.1f}, {dest_coords[1]:.1f})"
                        )
                    else:
                        print(f"[route] Warning: Could not plan initial route: {plan.error_message}")
        except Exception as exc:
            print(f"[route] Route navigation initialization failed: {exc}")

        while True:
            world_frame = world.tick()
            image = camera_queue.get(timeout=10.0)
            chase_image = chase_camera_queue.get(timeout=10.0)
            camera_frame = int(image.frame)
            sensor_lag = max(0, int(world_frame) - camera_frame)
            frame = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
                image.height, image.width, 4
            )[:, :, :3]
            frame = np.ascontiguousarray(frame)
            chase_frame = np.frombuffer(
                chase_image.raw_data, dtype=np.uint8
            ).reshape(chase_image.height, chase_image.width, 4)[:, :, :3]
            chase_frame = np.ascontiguousarray(chase_frame)
            if writer is None and args.video:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    args.video, cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / args.fixed_delta,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open video output: {args.video}")

            pipeline_start = time.perf_counter()
            if yolo is not None:
                yolo.submit(camera_frame, frame)
                latest = yolo.latest()
                if latest is not None:
                    yolo_frame_number, yolo_ms, yolo_boxes, yolo_classes = latest
            else:
                yolo_frame_number, yolo_ms = camera_frame, 0.0
                yolo_boxes = np.empty((0, 4), dtype=np.float32)
                yolo_classes = np.empty((0,), dtype=int)

            lane_lateral, lane_yaw_err, on_driving_lane = lane_state(carla_map, ego, carla)
            lead = find_lead(yolo_boxes, yolo_classes, frame.shape[1], frame.shape[0])
            speed = speed_kmh(ego)
            signed_speed = signed_speed_kmh(ego)
            location = ego.get_location()
            if not reverse_recovery_active and signed_speed > 0.2:
                record_breadcrumb(breadcrumbs, location.x, location.y)
            world_actors = world.get_actors()
            obstacle_actors = (
                list(world_actors.filter("vehicle.*"))
                + list(world_actors.filter("walker.pedestrian.*"))
                + list(world_actors.filter("static.prop.*"))
                + (
                    []
                    if route_active
                    else static_obstacle_index.nearby(
                        location.x,
                        location.y,
                        required_braking_distance(speed) + 10.0,
                    )
                )
            )
            with stats_lock:
                collision_count = stats["collisions"]
            collision_happened = collision_count > last_collision_count
            if collision_happened:
                collision_recovery_pending = True
                last_collision_count = collision_count
                print("[safety] Collision detected; preparing a sensor-checked recovery")
            nearest_actor, obstacle_distance = nearest_obstacle(ego, obstacle_actors)
            obstacle_actor_id = ""
            obstacle_type = ""
            obstacle_label = "unknown obstacle"
            if nearest_actor is not None:
                obstacle_actor_id = str(nearest_actor.id)
                obstacle_type = str(
                    getattr(
                        nearest_actor,
                        "type_id",
                        "static_map"
                        if getattr(nearest_actor, "is_static_environment", False)
                        else "unknown",
                    )
                )
                obstacle_label = obstacle_type.rsplit(".", 1)[-1]
            obstacle_id = (
                f"carla-static-{nearest_actor.id}"
                if nearest_actor is not None
                and is_fixed_obstacle(nearest_actor)
                else None
            )
            obstacle_route = (
                edge_client.active_plan.polyline_2d
                if edge_client is not None
                and edge_client.active_plan is not None
                else route_follower.polyline_2d
                if route_follower is not None
                else []
            )
            route_bypasses_obstacle = (
                obstacle_id in submitted_static_obstacles
                and nearest_actor is not None
                and route_clears_obstacle(
                    obstacle_route,
                    location.x,
                    location.y,
                    nearest_actor,
                )
            )
            was_failsafe_active = failsafe_active
            failsafe_active = (
                should_apply_emergency_brake(
                    failsafe_active, obstacle_distance, speed
                )
                and not route_bypasses_obstacle
            ) or collision_recovery_pending
            traffic_light_state = traffic_light_status(ego)
            if traffic_light_state != last_traffic_light_state:
                print(f"[traffic-light] {traffic_light_state}")
                last_traffic_light_state = traffic_light_state
            waiting_in_traffic = (
                not collision_recovery_pending
                and (
                    traffic_light_state in ("RED", "YELLOW")
                    or (nearest_actor is not None and not is_fixed_obstacle(nearest_actor))
                )
            )
            if (failsafe_active or collision_recovery_pending) and speed < 0.5 and not waiting_in_traffic:
                blocked_stationary_s += args.fixed_delta
            elif not reverse_recovery_active:
                blocked_stationary_s = 0.0
            if (
                not failsafe_active
                and not collision_recovery_pending
                and not reverse_recovery_active
            ):
                reverse_recovery_attempted = False
                reverse_recovery_blocked = False
                reverse_recovery_reason = ""
            if failsafe_active and not was_failsafe_active:
                if state["auto"]:
                    ego.set_autopilot(False)
                distance_text = (
                    f"{obstacle_distance:.1f} m"
                    if obstacle_distance is not None
                    else "unknown"
                )
                print(
                    f"[safety] Emergency stop: nearby actor at {distance_text}"
                )
            elif was_failsafe_active and not failsafe_active:
                if state["auto"]:
                    ego.set_autopilot(True, tm.get_port())
                print("[safety] Obstacle clear; resuming normal control")

            if (
                failsafe_active
                and obstacle_id is not None
                and obstacle_id not in submitted_static_obstacles
            ):
                obstacle_center = nearest_actor.get_transform().location
                obstacle_radius = obstacle_avoidance_radius(nearest_actor)
                if (
                    edge_client is not None
                    and edge_client.active_plan is not None
                    and edge_client.active_plan.polyline_2d
                ):
                    submitted_static_obstacles.add(obstacle_id)

                    def notify_edge_server():
                        try:
                            response = edge_client.notify_obstacle(
                                obstacle_id,
                                obstacle_center.x,
                                obstacle_center.y,
                                obstacle_radius,
                            )
                        except Exception as exc:
                            print(f"[safety] Could not submit obstacle for edge rerouting: {exc}")
                        else:
                            print(
                                "[safety] Submitted fixed obstacle to edge router "
                                f"(replanned sessions: {response.get('replanned_sessions', 0)})"
                            )

                    threading.Thread(
                        target=notify_edge_server,
                        name="edge-obstacle-replan",
                        daemon=True,
                    ).start()
                elif (
                    router is not None
                    and route_follower is not None
                    and route_follower.destination is not None
                ):
                    submitted_static_obstacles.add(obstacle_id)
                    router.add_obstacle(
                        obstacle_id,
                        obstacle_center.x,
                        obstacle_center.y,
                        obstacle_radius,
                    )
                    replan = router.plan_route(
                        (location.x, location.y, location.z),
                        route_follower.destination,
                        origin_heading=ego.get_transform().rotation.yaw,
                    )
                    if replan.success:
                        route_follower.set_route(replan)
                        planned_route_distance = replan.total_distance_m
                        if minimap is not None:
                            minimap.set_route(replan.polyline_2d, replan.total_distance_m)
                        print(
                            "[safety] Replanned around fixed obstacle: "
                            f"{replan.total_distance_m:.1f} m"
                        )
                    else:
                        print(
                            "[safety] No alternate forward route around fixed obstacle: "
                            f"{replan.error_message}"
                        )

            reverse_steer = 0.0
            reverse_lidar_clearance_m = None
            reverse_sonar_clearance_m = None
            reverse_actor_clearance_m = None
            rear_clearance_m = None
            reverse_distance_m = 0.0
            assess_reverse_safety = reverse_recovery_active or should_attempt_reverse_recovery(
                failsafe_active,
                collision_recovery_pending,
                blocked_stationary_s,
                reverse_recovery_attempted,
                traffic_light_state,
                nearest_actor,
            )
            if assess_reverse_safety:
                (
                    reverse_lidar_clearance_m,
                    reverse_sonar_clearance_m,
                ) = reverse_sensor_rig.rear_clearance(world_frame)
                _, reverse_actor_clearance_m = nearest_obstacle(
                    ego,
                    obstacle_actors,
                    reverse=True,
                )
                rear_clearances = [
                    clearance
                    for clearance in (
                        reverse_lidar_clearance_m,
                        reverse_sonar_clearance_m,
                        reverse_actor_clearance_m,
                    )
                    if clearance is not None
                ]
                rear_clearance_m = min(rear_clearances) if rear_clearances else None

                if reverse_recovery_active:
                    reverse_elapsed_s += args.fixed_delta
                    reverse_distance_m = (
                        location.distance(reverse_start_location)
                        if reverse_start_location is not None
                        else 0.0
                    )
                    rear_aeb_threshold = max(
                        REVERSE_STOP_CLEARANCE_M,
                        required_braking_distance(abs(signed_speed)) + 0.5,
                    )
                    sensor_blocked = (
                        reverse_lidar_clearance_m is None
                        or rear_clearance_m is None
                        or rear_clearance_m < rear_aeb_threshold
                    )
                    collision_during_reverse = (
                        collision_count > reverse_start_collision_count
                    )
                    reverse_stalled = reverse_recovery_has_stalled(
                        reverse_elapsed_s,
                        reverse_distance_m,
                    )
                    obstacle_cleared = (
                        not failsafe_active and not collision_recovery_pending
                    )
                    clearance_issue = reverse_recovery_clearance_issue(
                        reverse_lidar_clearance_m,
                        rear_clearance_m,
                    )
                    if sensor_blocked or collision_during_reverse or reverse_stalled:
                        reverse_recovery_active = False
                        reverse_recovery_attempted = True
                        reverse_recovery_blocked = True
                        if collision_during_reverse:
                            reverse_recovery_reason = "collision during reverse"
                        elif sensor_blocked:
                            reverse_recovery_reason = (
                                clearance_issue or "rear clearance unsafe"
                            )
                        else:
                            reverse_recovery_reason = (
                                "reverse command made only "
                                f"{reverse_distance_m:.2f} m progress in "
                                f"{reverse_elapsed_s:.1f} s"
                            )
                        print(
                            "[safety] Reverse recovery stopped: "
                            f"{reverse_recovery_reason}"
                        )
                    elif obstacle_cleared or (
                        reverse_distance_m >= MAX_REVERSE_RECOVERY_M
                        or reverse_elapsed_s >= MAX_REVERSE_RECOVERY_S
                    ):
                        reverse_recovery_active = False
                        reverse_recovery_attempted = True
                        if obstacle_cleared:
                            print(
                                "[safety] Obstacle cleared during reverse recovery; "
                                "replanning forward"
                            )
                        else:
                            print(
                                "[safety] Reverse recovery limit reached; "
                                "replanning forward"
                            )
                        try:
                            if (
                                edge_client is not None
                                and edge_client.active_plan is not None
                            ):
                                previous_plan = edge_client.active_plan
                                recovered_plan = edge_client.plan_route(
                                    map_name=previous_plan.map_name,
                                    origin=(
                                        location.x,
                                        location.y,
                                        ego.get_transform().rotation.yaw,
                                    ),
                                    destination=previous_plan.destination,
                                    origin_z=location.z,
                                )
                                if recovered_plan is None or not recovered_plan.polyline_2d:
                                    raise RuntimeError(
                                        "edge router did not return a forward route"
                                    )
                                planned_route_distance = (
                                    recovered_plan.total_distance_m
                                )
                                if minimap is not None:
                                    minimap.set_route(
                                        recovered_plan.polyline_2d,
                                        recovered_plan.total_distance_m,
                                    )
                                collision_recovery_pending = False
                                route_active = True
                                print("[safety] Replanned from the recovered position")
                            elif (
                                router is not None
                                and route_follower is not None
                                and route_follower.destination is not None
                            ):
                                recovered_plan = router.plan_route(
                                    (location.x, location.y, location.z),
                                    route_follower.destination,
                                    origin_heading=ego.get_transform().rotation.yaw,
                                )
                                if not recovered_plan.success:
                                    raise RuntimeError(recovered_plan.error_message)
                                route_follower.set_route(recovered_plan)
                                planned_route_distance = (
                                    recovered_plan.total_distance_m
                                )
                                if minimap is not None:
                                    minimap.set_route(
                                        recovered_plan.polyline_2d,
                                        recovered_plan.total_distance_m,
                                    )
                                collision_recovery_pending = False
                                route_active = True
                                print("[safety] Replanned from the recovered position")
                            else:
                                raise RuntimeError(
                                    "no active router is available for recovery"
                                )
                        except Exception as exc:
                            collision_recovery_pending = True
                            reverse_recovery_blocked = True
                            reverse_recovery_reason = f"replan failed: {exc}"
                            print(f"[safety] Recovery replan failed: {exc}")
                    else:
                        route_points = (
                            edge_client.active_plan.polyline_2d
                            if edge_client is not None
                            and edge_client.active_plan is not None
                            else route_follower.polyline_2d
                            if route_follower is not None
                            else []
                        )
                        route_index = (
                            edge_client._fallback_follower.current_index
                            if edge_client is not None
                            else route_follower.current_index
                            if route_follower is not None
                            else 0
                        )
                        reverse_steer = reverse_recovery_steer(
                            location.x,
                            location.y,
                            ego.get_transform().rotation.yaw,
                            route_points,
                            route_index,
                            breadcrumbs=breadcrumbs,
                        )
                elif not reverse_recovery_attempted:
                    clearance_issue = reverse_recovery_clearance_issue(
                        reverse_lidar_clearance_m,
                        rear_clearance_m,
                    )
                    if clearance_issue is not None:
                        reverse_recovery_attempted = True
                        reverse_recovery_blocked = True
                        reverse_recovery_reason = clearance_issue
                        print(
                            "[safety] Reverse recovery unavailable: "
                            f"{reverse_recovery_reason}"
                        )
                    else:
                        reverse_recovery_active = True
                        reverse_start_location = location
                        reverse_start_collision_count = collision_count
                        reverse_elapsed_s = 0.0
                        reverse_recovery_blocked = False
                        reverse_recovery_reason = ""
                        route_points = (
                            edge_client.active_plan.polyline_2d
                            if edge_client is not None
                            and edge_client.active_plan is not None
                            else route_follower.polyline_2d
                            if route_follower is not None
                            else []
                        )
                        route_index = (
                            edge_client._fallback_follower.current_index
                            if edge_client is not None
                            else route_follower.current_index
                            if route_follower is not None
                            else 0
                        )
                        reverse_steer = reverse_recovery_steer(
                            location.x,
                            location.y,
                            ego.get_transform().rotation.yaw,
                            route_points,
                            route_index,
                            breadcrumbs=breadcrumbs,
                        )
                        print("[safety] Starting low-speed reverse recovery")

            # traffic_light_state already updated above before reverse-recovery check

            if previous_location is not None:
                step_distance = location.distance(previous_location)
                distance += step_distance
                if not state["auto"]:
                    model_distance_run += step_distance
            previous_location = location

            steer_start = time.perf_counter()
            fusion_control = None
            if fusion_model is not None:
                fusion_inputs = fusion_rig.read(camera_frame)
                fusion_control = fusion_model.predict(
                    frame,
                    fusion_inputs["depth"],
                    fusion_inputs["semantic"],
                    fusion_inputs["lidar"],
                    fusion_inputs["radar"],
                    build_runtime_state(ego),
                )
                steer_raw = fusion_control["steer"]
            else:
                sensor_values = build_carla_sensor_features(
                    ego, yolo_boxes, yolo_classes
                )
                steer_raw, steer_deg = model.predict_steering(sensor_values)
            if args.steer_bias != 0.0:
                steer_raw -= args.steer_bias
            if device == "cuda":
                torch.cuda.synchronize()
            steer_ms = (time.perf_counter() - steer_start) * 1000
            steer_command = float(np.clip(0.75 * steer_previous + 0.25 * steer_raw, -1.0, 1.0))
            steer_previous = steer_command

            # Autonomous road route following and progress tracking (Dynamic Physarum)
            route_steer = None
            route_throttle = None
            route_brake = None
            edge_inst = None
            navigation_steer = None
            if edge_client is not None and edge_client.active_plan is not None:
                edge_inst = edge_client.step_navigation(
                    x=location.x,
                    y=location.y,
                    z=location.z,
                    yaw_deg=ego.get_transform().rotation.yaw,
                    speed_kmh=speed,
                    delta_s=args.fixed_delta,
                    failsafe_blocked=failsafe_active,
                )
                route_steer = edge_inst.nav_steer
                route_throttle = edge_inst.throttle_hint
                route_brake = edge_inst.brake_hint
                navigation_steer = route_steer
                if planned_route_distance > 0.0:
                    route_progress_m = max(0.0, planned_route_distance - edge_inst.remaining_distance_m)
                if minimap is not None:
                    if edge_inst.new_destination:
                        minimap.set_destination(*edge_inst.new_destination)
                    if edge_inst.new_polyline_2d:
                        minimap.set_route(edge_inst.new_polyline_2d, edge_inst.remaining_distance_m)
                    minimap.update_progress(
                        location.x,
                        location.y,
                        remaining_distance_m=edge_inst.remaining_distance_m,
                        status=(
                            "REVERSE RECOVERY"
                            if reverse_recovery_active
                            else "SAFETY HOLD"
                            if failsafe_active and edge_inst.nav_state == "BLOCKED"
                            else edge_inst.nav_state
                        ),
                    )
            elif route_follower is not None and NavigationState is not None and route_follower.state != NavigationState.IDLE:
                route_steer, route_throttle, route_brake, needs_replan = route_follower.step(
                    location.x,
                    location.y,
                    ego.get_transform().rotation.yaw,
                    speed,
                    delta_s=args.fixed_delta,
                    failsafe_blocked=failsafe_active,
                    current_z=location.z,
                )
                navigation_steer = route_steer
                if planned_route_distance > 0.0:
                    route_progress_m = max(0.0, planned_route_distance - route_follower.remaining_distance_m)
                if minimap is not None:
                    minimap.update_progress(
                        location.x,
                        location.y,
                        remaining_distance_m=route_follower.remaining_distance_m,
                        status=(
                            "REVERSE RECOVERY"
                            if reverse_recovery_active
                            else "SAFETY HOLD"
                            if failsafe_active
                            and route_follower.state == NavigationState.BLOCKED
                            else route_follower.state.value
                        ),
                    )
                if needs_replan and router is not None and route_follower.destination is not None:
                    replan_result = router.plan_route(
                        (location.x, location.y, location.z),
                        route_follower.destination,
                        origin_heading=ego.get_transform().rotation.yaw,
                    )
                    if replan_result.success:
                        route_follower.set_route(replan_result)
                        if minimap is not None:
                            minimap.set_route(replan_result.polyline_2d, replan_result.total_distance_m)
                        print(f"[route] Replanned route: {replan_result.total_distance_m:.1f} m remaining")

            if state["auto"]:
                control = ego.get_control()
                steer_autopilot = float(control.steer)
                throttle, brake = float(control.throttle), float(control.brake)
            else:
                steer_autopilot = None
                if route_active and route_steer is not None:
                    if edge_inst is not None:
                        if edge_inst.nav_state == "AWAITING_DESTINATION":
                            throttle, brake, steer_command = 0.0, 1.0, 0.0
                        else:
                            if args.edge_steer_mode == "blend":
                                steer_command = blend_model_and_navigation_steering(
                                    steer_command, route_steer
                                )
                            elif args.edge_steer_mode == "nav_only":
                                steer_command = route_steer
                            # "model_only": keep PilotNet steer_command untouched
                            throttle = route_throttle
                            brake = route_brake
                            if edge_inst.nav_state == "ARRIVED":
                                throttle, brake, steer_command = 0.0, 1.0, 0.0
                    else:
                        steer_command = route_steer
                        throttle = route_throttle
                        brake = route_brake
                        if route_follower is not None and NavigationState is not None and route_follower.state == NavigationState.ARRIVED:
                            throttle, brake, steer_command = 0.0, 1.0, 0.0
                else:
                    if fusion_control is not None:
                        throttle = fusion_control["throttle"]
                        brake = fusion_control["brake"]
                    else:
                        speed_error = args.target_speed - speed
                        throttle = float(np.clip(speed_error * 0.04, 0.0, 0.5))
                        brake = float(np.clip(-speed_error * 0.04, 0.0, 1.0))
            if reverse_recovery_active:
                throttle = (
                    REVERSE_RECOVERY_THROTTLE
                    if speed < MAX_REVERSE_SPEED_KMH
                    else 0.0
                )
                brake = 0.0 if speed < MAX_REVERSE_SPEED_KMH else 0.5
                ego.apply_control(carla.VehicleControl(
                    throttle=throttle,
                    steer=reverse_steer,
                    brake=brake,
                    reverse=True,
                    manual_gear_shift=True,
                    gear=-1,
                ))
            elif failsafe_active:
                safety_stop_frames += 1
                throttle, brake = 0.0, 1.0
                safety_steer = (
                    steer_autopilot
                    if steer_autopilot is not None
                    else steer_command
                )
                ego.apply_control(carla.VehicleControl(
                    throttle=0.0,
                    steer=safety_steer,
                    brake=1.0,
                ))
            elif not state["auto"]:
                arrived_lock = (
                    (edge_inst is not None and edge_inst.nav_state == "ARRIVED")
                    or (route_follower is not None and NavigationState is not None and route_follower.state == NavigationState.ARRIVED)
                )
                awaiting_dest = (
                    (edge_inst is not None and edge_inst.nav_state == "AWAITING_DESTINATION")
                    or (route_follower is not None and NavigationState is not None and route_follower.state == NavigationState.AWAITING_DESTINATION)
                )
                if not arrived_lock and not awaiting_dest:
                    steer_command, throttle = apply_lane_departure_guard(
                        steer_command,
                        throttle,
                        lane_lateral,
                        lane_yaw_err,
                        on_driving_lane,
                    )
                    if should_stop_for_traffic_light(ego, traffic_light_state):
                        throttle, brake = 0.0, 1.0
                ego.apply_control(carla.VehicleControl(
                    throttle=throttle,
                    steer=steer_command,
                    brake=brake,
                    hand_brake=arrived_lock,
                ))
                model_time_run += args.fixed_delta

            pipeline_ms = (time.perf_counter() - pipeline_start) * 1000
            sim_time_run += args.fixed_delta
            frames_run += 1
            pipeline_sum_run += pipeline_ms
            if yolo is not None and yolo_frame_number >= 0:
                yolo_runs_run += 1
                yolo_sum_run += yolo_ms
            yolo_age_frames = max(0, camera_frame - yolo_frame_number) if yolo_frame_number >= 0 else 0

            with stats_lock:
                collision_count = stats["collisions"]
                invasion_count = stats["invasions"]
            mode_name = (
                "reverse-recovery"
                if reverse_recovery_active
                else "autopilot"
                if state["auto"]
                else "model+navigation" if route_active else "model"
            )
            if failsafe_active:
                mode_name = f"failsafe+{mode_name}"
            if collision_recovery_pending:
                failsafe_reason = "collision recovery"
            elif failsafe_active and nearest_actor is not None:
                obstacle_distance_text = (
                    f"{obstacle_distance:.1f}m"
                    if obstacle_distance is not None
                    else "distance unknown"
                )
                failsafe_reason = (
                    f"{obstacle_label}#{obstacle_actor_id} {obstacle_distance_text}"
                )
            elif failsafe_active:
                failsafe_reason = "obstacle distance unavailable"
            else:
                failsafe_reason = ""
            if reverse_recovery_active:
                reverse_recovery_state = "reversing"
            elif reverse_recovery_blocked:
                reverse_recovery_state = "blocked"
            elif failsafe_active and blocked_stationary_s > 0.0:
                reverse_recovery_state = "waiting"
            else:
                reverse_recovery_state = "idle"
            if edge_inst is not None:
                navigation_state = edge_inst.nav_state
                navigation_maneuver = edge_inst.maneuver
                edge_latency_ms = edge_inst.latency_ms
                edge_using_fallback = int(edge_inst.using_fallback)
                remaining_route_m = edge_inst.remaining_distance_m
            elif route_follower is not None and NavigationState is not None:
                navigation_state = route_follower.state.value
                navigation_maneuver = ""
                edge_latency_ms = ""
                edge_using_fallback = ""
                remaining_route_m = route_follower.remaining_distance_m
            else:
                navigation_state = ""
                navigation_maneuver = ""
                edge_latency_ms = ""
                edge_using_fallback = ""
                remaining_route_m = ""
            applied_control = ego.get_control()
            reverse_control_applied = bool(applied_control.reverse)
            telemetry_writer.writerow([
                round(sim_time_run, 2),
                int(world_frame),
                int(camera_frame),
                int(sensor_lag),
                mode_name,
                round(speed, 3),
                round(signed_speed, 3),
                "" if steer_autopilot is None else round(steer_autopilot, 4),
                round(steer_raw, 4),
                "" if navigation_steer is None else round(navigation_steer, 4),
                round(steer_command, 4),
                round(throttle, 4),
                round(brake, 4),
                round(route_progress_m, 2),
                round(steer_ms, 2),
                round(yolo_ms, 2),
                int(yolo_age_frames),
                round(pipeline_ms, 2),
                len(yolo_boxes),
                "" if lead is None else round(lead[0], 2),
                collision_count,
                invasion_count,
                round(distance, 2),
                "" if obstacle_distance is None else round(obstacle_distance, 2),
                int(failsafe_active),
                traffic_light_state,
                navigation_state,
                navigation_maneuver,
                edge_latency_ms,
                edge_using_fallback,
                "" if remaining_route_m is None else round(remaining_route_m, 2),
                obstacle_actor_id,
                obstacle_type,
                failsafe_reason,
                reverse_recovery_state,
                reverse_recovery_reason,
                round(blocked_stationary_s, 2),
                round(reverse_elapsed_s, 2),
                round(reverse_distance_m, 2),
                int(reverse_recovery_active),
                int(reverse_control_applied),
                int(applied_control.gear),
                int(applied_control.manual_gear_shift),
                int(applied_control.hand_brake),
                "" if reverse_lidar_clearance_m is None else round(reverse_lidar_clearance_m, 2),
                "" if reverse_sonar_clearance_m is None else round(reverse_sonar_clearance_m, 2),
                "" if reverse_actor_clearance_m is None else round(reverse_actor_clearance_m, 2),
                "" if rear_clearance_m is None else round(rear_clearance_m, 2),
                round(lane_lateral, 3),
                round(lane_yaw_err, 2),
                int(on_driving_lane),
            ])
            if frames_run % 20 == 0:
                telemetry.flush()

            display = chase_frame.copy()
            cv2.putText(
                display,
                f"{mode_name} | {speed:.1f} km/h | steer {steer_command:+.2f} | "
                f"YOLO age {yolo_age_frames}",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
            traffic_light_color = {
                "RED": (0, 0, 255),
                "YELLOW": (0, 255, 255),
                "GREEN": (0, 255, 0),
            }.get(traffic_light_state, (200, 200, 200))
            cv2.putText(
                display,
                f"Traffic light: {traffic_light_state}",
                (8, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                traffic_light_color,
                1,
            )
            if reverse_recovery_active:
                safety_text = (
                    f"REVERSE gear {applied_control.gear} | "
                    f"throttle {throttle:.2f} | {signed_speed:+.1f} km/h"
                )
            elif reverse_recovery_blocked:
                safety_text = f"REVERSE BLOCKED | {reverse_recovery_reason}"
            elif failsafe_active and collision_recovery_pending:
                safety_text = "EMERGENCY BRAKE | collision recovery"
            elif failsafe_active and obstacle_distance is not None:
                safety_text = (
                    f"EMERGENCY BRAKE | {obstacle_label} #{obstacle_actor_id} "
                    f"{obstacle_distance:.1f} m"
                )
            elif failsafe_active:
                safety_text = f"EMERGENCY BRAKE | {failsafe_reason}"
            elif obstacle_distance is not None:
                safety_text = f"Safety clear | nearest actor {obstacle_distance:.1f} m"
            else:
                safety_text = "Safety clear | no nearby actors"
            cv2.putText(
                display,
                safety_text,
                (8, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 165, 255)
                if reverse_recovery_active
                else (0, 0, 255)
                if failsafe_active or reverse_recovery_blocked
                else (0, 220, 0),
                1,
            )
            if reverse_recovery_active:
                actor_clearance_text = (
                    f"{reverse_actor_clearance_m:.1f}"
                    if reverse_actor_clearance_m is not None
                    else "clear"
                )
                rear_frame = reverse_sensor_rig.rear_camera_frame(world_frame)
                if rear_frame is not None:
                    rear_width = min(240, display.shape[1] // 3)
                    rear_height = int(
                        rear_frame.shape[0] * rear_width / rear_frame.shape[1]
                    )
                    rear_view = cv2.resize(
                        rear_frame,
                        (rear_width, rear_height),
                    )
                    x = display.shape[1] - rear_width - 10
                    y = display.shape[0] - rear_height - 10
                    display[y:y + rear_height, x:x + rear_width] = rear_view
                    cv2.rectangle(
                        display,
                        (x, y),
                        (x + rear_width, y + rear_height),
                        (255, 255, 255),
                        1,
                    )
                    cv2.putText(
                        display,
                        "REAR CAMERA",
                        (x + 5, y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                    )
                rear_text = (
                    "Rear m: "
                    f"L {reverse_lidar_clearance_m:.1f} | "
                    f"P {reverse_sonar_clearance_m:.1f} | "
                    f"A {actor_clearance_text}"
                    if reverse_lidar_clearance_m is not None
                    and reverse_sonar_clearance_m is not None
                    else "Rear sensors unavailable"
                )
                cv2.putText(
                    display,
                    rear_text,
                    (8, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 165, 255),
                    1,
                )
            elif reverse_recovery_blocked:
                cv2.putText(
                    display,
                    f"Reverse not started: {reverse_recovery_reason}",
                    (8, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 255),
                    1,
                )
            elif failsafe_active:
                reverse_wait = max(
                    0.0, BLOCKED_RECOVERY_DELAY_S - blocked_stationary_s
                )
                cv2.putText(
                    display,
                    f"Reverse safety check in {reverse_wait:.1f}s "
                    f"(rear clearance must be >= {MIN_REVERSE_CLEARANCE_M:.0f}m)",
                    (8, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 165, 255),
                    1,
                )
            if edge_inst is not None:
                link_tag = "FALLBACK" if edge_inst.using_fallback else f"EDGE {edge_inst.latency_ms:.0f}ms"
                display_nav_state = (
                    "REVERSE RECOVERY"
                    if reverse_recovery_active
                    else "SAFETY HOLD"
                    if failsafe_active and edge_inst.nav_state == "BLOCKED"
                    else edge_inst.nav_state
                )
                nav_msg = (
                    f"{link_tag} | {display_nav_state} ({edge_inst.maneuver}) "
                    f"| Rem: {edge_inst.remaining_distance_m:.0f}m"
                )
                cv2.putText(
                    display,
                    nav_msg,
                    (8, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 165, 255) if edge_inst.using_fallback else (0, 255, 200),
                    1,
                )
            elif route_follower is not None and NavigationState is not None and route_follower.state != NavigationState.IDLE:
                display_route_state = (
                    "REVERSE RECOVERY"
                    if reverse_recovery_active
                    else "SAFETY HOLD"
                    if failsafe_active
                    and route_follower.state == NavigationState.BLOCKED
                    else route_follower.state.value
                )
                nav_msg = f"Route: {display_route_state}"
                if route_follower.remaining_distance_m is not None:
                    nav_msg += f" | Rem: {route_follower.remaining_distance_m:.0f}m"
                cv2.putText(
                    display,
                    nav_msg,
                    (8, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 235, 255),
                    1,
                )
            if minimap is not None:
                ego_tf = ego.get_transform()
                display = minimap.overlay_on_frame(
                    display,
                    vehicle_x=ego_tf.location.x,
                    vehicle_y=ego_tf.location.y,
                    vehicle_yaw=ego_tf.rotation.yaw,
                )
            if writer is not None:
                writer.write(display)
            if not args.no_display:
                cv2.imshow("CARLA live demo", display)

            key = cv2.waitKey(1) & 0xFF if not args.no_display else 255
            if key in (27, ord("q")) or (args.max_seconds and sim_time_run >= args.max_seconds):
                break
            if key == ord("d"):
                if router is not None and minimap is not None and route_follower is not None:
                    try:
                        all_road_pts = [pt for seg in minimap.roads for pt in seg]
                        new_dest = random.choice(all_road_pts)
                        minimap.set_destination(new_dest[0], new_dest[1])
                        new_plan = router.plan_route(
                            (location.x, location.y),
                            new_dest,
                            origin_heading=ego.get_transform().rotation.yaw,
                        )
                        if new_plan.success:
                            minimap.set_route(new_plan.polyline_2d, new_plan.total_distance_m)
                            route_follower.set_route(new_plan)
                            route_active = True
                            state["auto"] = False
                            ego.set_autopilot(False)
                            print(f"[destination] Selected new destination ({new_dest[0]:.1f}, {new_dest[1]:.1f}): {new_plan.total_distance_m:.1f} m")
                    except Exception as exc:
                        print(f"[destination] Could not update destination: {exc}")
            elif key == ord("m"):
                if state["auto"]:
                    ego.set_autopilot(False)
                state["auto"] = False
                if route_follower is not None and route_follower.route_plan is not None:
                    route_active = True
                    print("[mode] Route follower active towards destination")
                else:
                    route_active = False
                    print("[mode] Model driving active")
                steer_previous = 0.0
            elif key == ord("a") and not state["auto"]:
                state["auto"] = True
                route_active = False
                if failsafe_active:
                    print(
                        "[mode] CARLA autopilot will resume after the safety stop"
                    )
                else:
                    ego.apply_control(carla.VehicleControl(
                        throttle=0.0, steer=0.0, brake=0.0
                    ))
                    ego.set_autopilot(True, tm.get_port())
                    print("[mode] CARLA autopilot now has control")
            if route_active and route_follower is not None and NavigationState is not None and route_follower.state == NavigationState.ARRIVED:
                if not state["auto"]:
                    ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))

    except KeyboardInterrupt:
        status = "interrupted"
        print("\n[exit] Interrupted by user")
    except Exception as exc:
        status = "error"
        error_text = f"{type(exc).__name__}: {exc}"
        print(f"\n[error] {error_text}")
        traceback.print_exc()
    finally:
        if yolo is not None:
            yolo.stop()
        for sensor in sensors:
            try:
                sensor.stop()
            except Exception as exc:
                print(f"[cleanup] Could not stop sensor: {exc}")
        if writer is not None:
            try:
                writer.release()
            except Exception as exc:
                print(f"[cleanup] Could not release video writer: {exc}")
        if telemetry is not None:
            try:
                telemetry.flush()
                telemetry.close()
            except Exception as exc:
                print(f"[cleanup] Could not close telemetry CSV: {exc}")
        try:
            cv2.destroyAllWindows()
        except Exception as exc:
            print(f"[cleanup] Could not close OpenCV windows: {exc}")

        if client is not None:
            safe_destroy(client, carla, sensors + actors)
        if tm is not None:
            try:
                tm.set_synchronous_mode(False)
            except Exception as exc:
                print(f"[cleanup] Could not disable Traffic Manager sync: {exc}")
        if world is not None and original_settings is not None:
            try:
                world.apply_settings(original_settings)
            except Exception as exc:
                print(f"[cleanup] Could not restore CARLA settings: {exc}")

        with stats_lock:
            if edge_client is not None:
                edge_client.close()
            final_stats = dict(stats)
        summary = {
            "time": stamp,
            "status": status,
            "error": error_text,
            "weights": args.weights,
            "sim_seconds": round(sim_time_run, 2),
            "dist_m": round(distance, 2),
            "model_driving_s": round(model_time_run, 2),
            "model_driving_m": round(model_distance_run, 2),
            "collisions": final_stats["collisions"],
            "lane_invasions": final_stats["invasions"],
            "collisions_while_model_drove": final_stats["collisions_model"],
            "invasions_while_model_drove": final_stats["invasions_model"],
            "safety_stop_frames": safety_stop_frames,
            "mean_pipeline_ms": round(pipeline_sum_run / max(frames_run, 1), 2),
            "mean_yolo_ms": round(yolo_sum_run / max(yolo_runs_run, 1), 2),
            "frames": frames_run,
            "yolo_runs": yolo_runs_run,
            "planned_route_m": round(planned_route_distance, 2),
            "route_progress_m": round(route_progress_m, 2),
            "csv": csv_path,
            "video": args.video or None,
            "params": vars(args),
            "wall_seconds": round(time.perf_counter() - started_at, 2),
        }
        try:
            with open(os.path.join("results", "live_runs.jsonl"), "a", encoding="utf-8") as summary_file:
                summary_file.write(json.dumps(summary) + "\n")
            print("\n[summary]")
            print(json.dumps(summary, indent=2))
        except Exception as exc:
            print(f"[cleanup] Could not write run summary: {exc}")

    return 1 if status == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
