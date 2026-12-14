"""Collect synchronized CARLA driving data with autopilot or confirmed manual control."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import sys
import time

import cv2
import numpy as np


TRAINING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRAINING_DIR.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CARLA.EdgeNodeCar.CAR.fused_control_model import (  # noqa: E402
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    LIDAR_POINTS,
    RADAR_POINTS,
    build_runtime_state,
)
from CARLA.EdgeNodeCar.CAR.fused_carla_sensors import (  # noqa: E402
    FusionSensorRig,
    ReverseRecoverySensorRig,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--town", default="Town04")
    parser.add_argument("--spawn-index", type=int, default=0)
    parser.add_argument("--behavior", choices=("forward", "reverse"), default="forward")
    parser.add_argument(
        "--control-mode",
        choices=("autopilot", "manual"),
        default="autopilot",
        help="use CARLA Traffic Manager by default, or request confirmed manual controls",
    )
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TRAINING_DIR / "data",
        help="Dataset root containing the manifest and episode sensor files",
    )
    parser.add_argument(
        "--episode-id",
        default=None,
        help="Unique episode name; defaults to a timestamp",
    )
    parser.add_argument("--fixed-delta", type=float, default=0.05)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--max-speed-kmh", type=float, default=15.0)
    parser.add_argument("--min-rear-clearance-m", type=float, default=4.0)
    return parser.parse_args()


def confirm_manual_controls():
    print(
        "Manual control was requested. Type 'yes' to confirm that you will "
        "drive this episode."
    )
    try:
        response = input("Confirm manual control? [yes/no]: ")
    except EOFError as exc:
        raise RuntimeError(
            "Manual control requires an interactive confirmation."
        ) from exc
    if response.strip().casefold() != "yes":
        raise RuntimeError("Manual collection cancelled; no vehicle was spawned.")


def collector_chase_camera_transform(carla, direction):
    if direction not in ("forward", "reverse"):
        raise ValueError(f"Unsupported collector direction: {direction!r}")
    reverse_view = direction == "reverse"
    return carla.Transform(
        carla.Location(x=6.0 if reverse_view else -6.0, z=3.0),
        carla.Rotation(
            pitch=-12.0,
            yaw=180.0 if reverse_view else 0.0,
        ),
    )


def update_manual_controls(
    direction,
    key_char,
    steer,
    throttle,
    brake,
    requested_reverse,
):
    key = chr(key_char).lower() if 0 <= key_char < 256 else ""
    if key == "a":
        steer = max(-1.0, steer - 0.05)
    elif key == "d":
        steer = min(1.0, steer + 0.05)
    elif key == "x":
        steer = 0.0
    elif key == "w":
        if direction == "reverse":
            requested_reverse = False
        throttle = min(0.35, throttle + 0.05)
        brake = 0.0
    elif key == "s":
        if direction == "reverse":
            requested_reverse = True
            throttle = min(0.35, throttle + 0.05)
            brake = 0.0
        else:
            throttle = 0.0
            brake = min(0.75, brake + 0.1)
    elif key == "e":
        throttle = 0.0
        brake = 0.0
    elif key_char == 32:
        throttle = 0.0
        brake = 1.0
    return steer, throttle, brake, requested_reverse


def resolve_manual_gear(
    direction,
    requested_reverse,
    current_reverse,
    speed_kmh,
    reverse_safe,
):
    shift_pending = requested_reverse != current_reverse
    if not shift_pending:
        return current_reverse, False
    if speed_kmh > 0.5:
        return current_reverse, True
    if direction == "reverse" and requested_reverse and not reverse_safe:
        return current_reverse, True
    return requested_reverse, False


def push_latest(sensor_queue, measurement):
    try:
        sensor_queue.put_nowait(measurement)
    except queue.Full:
        try:
            sensor_queue.get_nowait()
        except queue.Empty:
            pass
        sensor_queue.put_nowait(measurement)


def read_rgb_frame(sensor_queue, frame_number, timeout=5.0):
    while True:
        try:
            measurement = sensor_queue.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(
                f"RGB camera timed out waiting for frame {frame_number}"
            ) from exc
        if measurement.frame == frame_number:
            return np.frombuffer(
                measurement.raw_data, dtype=np.uint8
            ).reshape(measurement.height, measurement.width, 4)[..., :3].copy()
        if measurement.frame > frame_number:
            raise RuntimeError(
                f"RGB camera frame mismatch: expected {frame_number}, "
                f"got {measurement.frame}"
            )


def read_latest_rgb_frame(sensor_queue):
    measurement = None
    while True:
        try:
            measurement = sensor_queue.get_nowait()
        except queue.Empty:
            break
    if measurement is None:
        return None
    return np.frombuffer(
        measurement.raw_data, dtype=np.uint8
    ).reshape(measurement.height, measurement.width, 4)[..., :3].copy()


def downsample_points(points, count):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"Expected Nx4 sensor points, got {points.shape}")
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) > count:
        points = points[np.linspace(0, len(points) - 1, count, dtype=np.int64)]
    return points


def lane_metadata(carla_map, location):
    waypoint = carla_map.get_waypoint(location, project_to_road=True)
    if waypoint is None:
        return {
            "on_road": False,
            "lane_offset_m": None,
            "lane_width_m": None,
            "road_id": None,
            "lane_id": None,
        }
    right = waypoint.transform.get_right_vector()
    dx = location.x - waypoint.transform.location.x
    dy = location.y - waypoint.transform.location.y
    return {
        "on_road": carla_map.get_waypoint(
            location, project_to_road=False
        ) is not None,
        "lane_offset_m": float(dx * right.x + dy * right.y),
        "lane_width_m": float(waypoint.lane_width),
        "road_id": int(waypoint.road_id),
        "lane_id": int(waypoint.lane_id),
    }


def write_sample(output_root, episode_id, frame_number, rgb, readings, state, labels):
    frame_name = f"frame_{frame_number:08d}"
    episode_root = output_root / episode_id
    relative_paths = {}
    arrays = {
        "rgb": cv2.resize(
            rgb, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA
        ),
        "depth": cv2.resize(
            readings["depth"],
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32),
        "semantic": cv2.resize(
            readings["semantic"],
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.uint8),
        "lidar": downsample_points(readings["lidar"], LIDAR_POINTS),
        "radar": downsample_points(readings["radar"], RADAR_POINTS),
    }

    for modality, data in arrays.items():
        modality_dir = episode_root / modality
        modality_dir.mkdir(parents=True, exist_ok=True)
        suffix = ".jpg" if modality == "rgb" else ".npy"
        file_path = modality_dir / f"{frame_name}{suffix}"
        if modality == "rgb":
            if not cv2.imwrite(
                str(file_path),
                data,
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            ):
                raise OSError(f"Could not write RGB sample: {file_path}")
        else:
            np.save(file_path, data)
        relative_paths[modality] = file_path.relative_to(output_root).as_posix()

    row = {
        **relative_paths,
        **state,
        **labels,
        "episode_id": episode_id,
        "frame": int(frame_number),
    }
    manifest_path = output_root / "manifest.jsonl"
    with manifest_path.open("a", encoding="utf-8") as manifest:
        manifest.write(json.dumps(row, allow_nan=False) + "\n")
        manifest.flush()
    return row


def speed_kmh(ego):
    velocity = ego.get_velocity()
    return 3.6 * math.sqrt(
        velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2
    )


def main():
    args = parse_args()
    if args.fixed_delta <= 0 or args.sample_every < 1:
        raise ValueError("--fixed-delta must be positive and --sample-every at least 1")
    if args.max_speed_kmh <= 0 or args.min_rear_clearance_m <= 0:
        raise ValueError("Speed and rear clearance limits must be positive")
    if args.behavior == "reverse" and args.control_mode == "autopilot":
        raise ValueError(
            "CARLA autopilot collection supports forward behavior only; "
            "use --control-mode manual for reverse after confirming."
        )
    if args.control_mode == "manual":
        confirm_manual_controls()

    try:
        import carla
    except ImportError as exc:
        raise RuntimeError(
            "CARLA Python API is unavailable; run with CARLA's Python environment"
        ) from exc

    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    episode_id = args.episode_id or datetime.now().strftime(
        "episode_%Y%m%d_%H%M%S_%f"
    )
    episode_root = output_root / episode_id
    if episode_root.exists():
        raise FileExistsError(f"Episode directory already exists: {episode_root}")

    client = world = ego = traffic_manager = None
    original_settings = None
    fusion_rig = reverse_rig = rgb_sensor = display_sensor = None
    rgb_queue = queue.Queue(maxsize=2)
    display_queue = queue.Queue(maxsize=2)
    completed_samples = 0
    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(15.0)
        world = client.get_world()
        active_town = world.get_map().name.replace("\\", "/").split("/")[-1].lower()
        requested_town = args.town.replace("\\", "/").split("/")[-1].lower()
        town04_maps = {"town04", "town04_opt"}
        same_map = active_town == requested_town or (
            active_town in town04_maps and requested_town in town04_maps
        )
        if not same_map:
            raise RuntimeError(
                f"CARLA is running {active_town}, but --town requested {requested_town}; "
                "start the requested map before collecting"
            )
        weather = world.get_weather()
        weather_metadata = {
            name: float(getattr(weather, name))
            for name in (
                "cloudiness",
                "precipitation",
                "precipitation_deposits",
                "wind_intensity",
                "sun_azimuth_angle",
                "sun_altitude_angle",
                "fog_density",
                "wetness",
            )
        }

        original_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = args.fixed_delta
        world.apply_settings(settings)
        if args.control_mode == "autopilot":
            traffic_manager = client.get_trafficmanager(args.tm_port)
            traffic_manager.set_synchronous_mode(True)

        spawn_points = world.get_map().get_spawn_points()
        if not spawn_points:
            raise RuntimeError("The CARLA map has no vehicle spawn points")
        if not 0 <= args.spawn_index < len(spawn_points):
            raise ValueError(
                f"--spawn-index must be in [0, {len(spawn_points) - 1}]"
            )
        ego_blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
        ego_actor = world.try_spawn_actor(
            ego_blueprint, spawn_points[args.spawn_index]
        )
        if ego_actor is None:
            raise RuntimeError(
                f"Could not spawn the vehicle at spawn index {args.spawn_index}"
            )
        if not isinstance(ego_actor, carla.Vehicle):
            ego_actor.destroy()
            raise TypeError("The selected blueprint did not spawn a CARLA vehicle")
        ego = ego_actor
        if args.control_mode == "autopilot":
            ego.set_autopilot(True, args.tm_port)

        direction = args.behavior
        fusion_rig = FusionSensorRig(
            world,
            ego,
            carla,
            args.fixed_delta,
            width=640,
            height=360,
            direction=direction,
        )
        if direction == "reverse":
            reverse_rig = ReverseRecoverySensorRig(
                world, ego, carla, args.fixed_delta
            )

        camera_blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
        for key, value in {
            "image_size_x": 640,
            "image_size_y": 360,
            "fov": 90,
            "sensor_tick": args.fixed_delta,
        }.items():
            camera_blueprint.set_attribute(key, str(value))
        camera_x = -1.5 if direction == "reverse" else 1.5
        camera_yaw = 180.0 if direction == "reverse" else 0.0
        rgb_actor = world.spawn_actor(
            camera_blueprint,
            carla.Transform(
                carla.Location(x=camera_x, z=2.0),
                carla.Rotation(yaw=camera_yaw),
            ),
            attach_to=ego,
        )
        if not isinstance(rgb_actor, carla.Sensor):
            rgb_actor.destroy()
            raise TypeError("The RGB camera blueprint did not spawn a CARLA sensor")
        rgb_sensor = rgb_actor
        rgb_sensor.listen(lambda measurement: push_latest(rgb_queue, measurement))

        if args.control_mode == "manual":
            display_blueprint = world.get_blueprint_library().find(
                "sensor.camera.rgb"
            )
            for key, value in {
                "image_size_x": 320,
                "image_size_y": 180,
                "fov": 90,
                "sensor_tick": args.fixed_delta,
            }.items():
                display_blueprint.set_attribute(key, str(value))
            display_actor = world.spawn_actor(
                display_blueprint,
                collector_chase_camera_transform(carla, direction),
                attach_to=ego,
            )
            if not isinstance(display_actor, carla.Sensor):
                display_actor.destroy()
                raise TypeError("The chase camera blueprint did not spawn a sensor")
            display_sensor = display_actor
            display_sensor.listen(
                lambda measurement: push_latest(display_queue, measurement)
            )

        print(
            f"Collecting {direction} {args.control_mode} episode {episode_id} "
            f"on {active_town}. Press Q to finish."
        )
        if args.control_mode == "manual":
            if direction == "reverse":
                print(
                    "Reverse controls: W forward, S reverse throttle, A/D steer, "
                    "X center, E release pedals, SPACE full brake. "
                    "Direction changes stop before shifting; forward "
                    "repositioning is not recorded."
                )
            else:
                print(
                    "Manual controls: W throttle, S brake, A/D steer, X center, "
                    "E release pedals, SPACE full brake."
                )
        print(
            "Reverse sessions are limited to 4 km/h and stop if rear clearance "
            "is unavailable or below the configured threshold."
        )
        cv2.namedWindow("CARLA training collector", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("CARLA training collector", 1280, 720)
        cv2.imshow(
            "CARLA training collector",
            np.zeros((720, 1280, 3), dtype=np.uint8),
        )

        steer = throttle = 0.0
        brake = 1.0 if direction == "reverse" else 0.0
        requested_reverse = direction == "reverse"
        gear_reverse = requested_reverse
        frames = 0
        for _ in range(3):
            world.tick()
        started_at = time.perf_counter()
        frame_number = world.tick()
        rgb = read_rgb_frame(rgb_queue, frame_number)
        readings = fusion_rig.read(frame_number)
        while True:
            current_speed = speed_kmh(ego)
            rear_lidar_clearance = rear_sonar_clearance = None
            rear_clearance = None
            reverse_safe = True

            if direction == "reverse":
                if reverse_rig is None:
                    raise RuntimeError("Reverse safety sensors are unavailable")
                (
                    rear_lidar_clearance,
                    rear_sonar_clearance,
                ) = reverse_rig.rear_clearance(frame_number)
                available_clearances = [
                    value for value in (
                        rear_lidar_clearance,
                        rear_sonar_clearance,
                    ) if value is not None
                ]
                rear_clearance = min(available_clearances, default=None)
                reverse_safe = (
                    rear_lidar_clearance is not None
                    and rear_clearance is not None
                    and rear_clearance >= args.min_rear_clearance_m
                )

            if args.control_mode == "autopilot":
                if traffic_manager is None:
                    raise RuntimeError(
                        "Traffic Manager is unavailable in autopilot mode"
                    )
                speed_limit = float(ego.get_speed_limit())
                speed_difference = (
                    100.0 * (1.0 - args.max_speed_kmh / speed_limit)
                    if speed_limit > 0
                    else 100.0
                )
                traffic_manager.vehicle_percentage_speed_difference(
                    ego, max(0.0, min(100.0, speed_difference))
                )
                control = ego.get_control()
                steer = float(control.steer)
                throttle = float(control.throttle)
                brake = float(control.brake)
            else:
                display_rgb = read_latest_rgb_frame(display_queue)
                if display_rgb is None:
                    display_rgb = rgb
                display = cv2.resize(
                    display_rgb, (960, 540), interpolation=cv2.INTER_LINEAR
                )
                gear_label = "REVERSE" if gear_reverse else "FORWARD"
                info = (
                    f"MANUAL {gear_label} | {current_speed:.1f} km/h | "
                    f"steer {steer:+.2f} throttle {throttle:.2f} brake {brake:.2f}"
                )
                cv2.putText(
                    display, info, (16, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2, cv2.LINE_AA,
                )
                cv2.imshow("CARLA training collector", display)
                key = cv2.waitKeyEx(1)
                key_char = key & 0xFF
                if key_char == ord("q"):
                    break
                (
                    steer,
                    throttle,
                    brake,
                    requested_reverse,
                ) = update_manual_controls(
                    direction,
                    key_char,
                    steer,
                    throttle,
                    brake,
                    requested_reverse,
                )

                if args.max_seconds and time.perf_counter() - started_at >= args.max_seconds:
                    break

                active_brake = brake
                active_throttle = throttle
                max_speed = (
                    min(args.max_speed_kmh, 4.0)
                    if gear_reverse
                    else args.max_speed_kmh
                )
                if current_speed > max_speed:
                    active_throttle = 0.0
                    active_brake = max(
                        active_brake, 0.5 if gear_reverse else 0.25
                    )
                gear_reverse, shift_pending = resolve_manual_gear(
                    direction,
                    requested_reverse,
                    gear_reverse,
                    current_speed,
                    reverse_safe,
                )
                if shift_pending:
                    active_throttle = 0.0
                    active_brake = 1.0
                if direction == "reverse" and requested_reverse and not reverse_safe:
                    active_throttle = 0.0
                    active_brake = 1.0
                control = carla.VehicleControl(
                    throttle=float(active_throttle),
                    steer=float(steer),
                    brake=float(active_brake),
                    reverse=gear_reverse,
                    manual_gear_shift=gear_reverse,
                    gear=-1 if gear_reverse else 0,
                )

            if args.control_mode == "autopilot":
                display = cv2.resize(
                    rgb, (960, 540), interpolation=cv2.INTER_LINEAR
                )
                info = (
                    f"AUTOPILOT | {current_speed:.1f} km/h | "
                    f"steer {steer:+.2f} throttle {throttle:.2f} brake {brake:.2f}"
                )
                cv2.putText(
                    display, info, (16, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2, cv2.LINE_AA,
                )
                cv2.imshow("CARLA training collector", display)
                if cv2.waitKeyEx(1) & 0xFF == ord("q"):
                    break
                if args.max_seconds and time.perf_counter() - started_at >= args.max_seconds:
                    break

            if frames % args.sample_every == 0 and (
                direction != "reverse"
                or (reverse_safe and bool(control.reverse))
            ):
                state = build_runtime_state(ego)
                location = ego.get_location()
                transform = ego.get_transform()
                lane = lane_metadata(world.get_map(), location)
                labels = {
                    **lane,
                    "behavior": direction,
                    "control_mode": args.control_mode,
                    "map_name": active_town,
                    "spawn_index": args.spawn_index,
                    "route_id": episode_id,
                    "location_x": float(location.x),
                    "location_y": float(location.y),
                    "yaw_deg": float(transform.rotation.yaw),
                    "weather": weather_metadata,
                    "steer": float(control.steer),
                    "throttle": float(control.throttle),
                    "brake": float(control.brake),
                    "reverse": bool(control.reverse),
                    "rear_clearance_m": rear_clearance,
                }
                write_sample(
                    output_root,
                    episode_id,
                    frame_number,
                    rgb,
                    readings,
                    state,
                    labels,
                )
                completed_samples += 1

            if args.control_mode == "manual":
                ego.apply_control(control)
            frame_number = world.tick()
            frames += 1
            rgb = read_rgb_frame(rgb_queue, frame_number)
            readings = fusion_rig.read(frame_number)

    finally:
        if ego is not None and ego.is_alive:
            if args.control_mode == "autopilot":
                ego.set_autopilot(False, args.tm_port)
            ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
        if display_sensor is not None and display_sensor.is_alive:
            display_sensor.stop()
            display_sensor.destroy()
        if rgb_sensor is not None and rgb_sensor.is_alive:
            rgb_sensor.stop()
            rgb_sensor.destroy()
        if reverse_rig is not None:
            reverse_rig.stop()
        if fusion_rig is not None:
            fusion_rig.stop()
        if ego is not None and ego.is_alive:
            ego.destroy()
        if traffic_manager is not None:
            traffic_manager.set_synchronous_mode(False)
        if world is not None and original_settings is not None:
            world.apply_settings(original_settings)
        cv2.destroyAllWindows()

    print(
        f"Saved {completed_samples} samples to "
        f"{output_root / 'manifest.jsonl'} for episode {episode_id}."
    )
    if completed_samples == 0:
        raise RuntimeError(
            "No samples were collected. Check sensor startup and, for reverse, "
            "rear clearance before training."
        )


if __name__ == "__main__":
    main()
