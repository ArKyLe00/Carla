"""Synchronous depth, semantic, LiDAR, and radar sensors for CARLA demos."""

import math
import queue
import threading

import numpy as np


def decode_depth(raw, height, width):
    bgra = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
    return (
        (bgra[..., 2].astype(np.float32)
         + bgra[..., 1].astype(np.float32) * 256.0
         + bgra[..., 0].astype(np.float32) * 65536.0)
        / 16777215.0 * 1000.0
    )


def decode_semantic(raw, height, width):
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)[..., 2].copy()


def decode_radar(measurement):
    points = []
    for detection in measurement:
        cos_altitude = math.cos(detection.altitude)
        points.append((
            detection.depth * cos_altitude * math.cos(detection.azimuth),
            detection.depth * cos_altitude * math.sin(detection.azimuth),
            detection.depth * math.sin(detection.altitude),
            detection.velocity,
        ))
    return np.asarray(points, dtype=np.float32).reshape(-1, 4)


def lidar_rear_clearance(
    points,
    vehicle_half_length_m,
    vehicle_half_width_m,
    sensor_forward_offset_m=-1.5,
    max_range_m=12.0,
):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 4)
    if not len(points):
        return float(max_range_m)

    rear_bumper_from_sensor = max(
        0.0, float(vehicle_half_length_m) + float(sensor_forward_offset_m)
    )
    clearance = -points[:, 0] - rear_bumper_from_sensor
    in_rear_corridor = (
        (clearance >= 0.0)
        & (clearance <= max_range_m)
        & (np.abs(points[:, 1]) <= float(vehicle_half_width_m) + 0.35)
        & (points[:, 2] >= -1.5)
        & (points[:, 2] <= 0.8)
    )
    if not np.any(in_rear_corridor):
        return float(max_range_m)
    return float(np.min(clearance[in_rear_corridor]))


class ReverseRecoverySensorRig:
    """Rear camera, LiDAR, and short-range proximity sensors for reverse recovery."""

    LIDAR_RANGE_M = 12.0
    SONAR_RANGE_M = 8.0

    def __init__(self, world, ego, carla, fixed_delta, width=640, height=360):
        self.actors = []
        self._lock = threading.Lock()
        self._camera = None
        self._lidar = None
        self._sonar_hits = [None, None, None]
        self._vehicle_half_length_m = abs(float(ego.bounding_box.extent.x))
        self._vehicle_half_width_m = abs(float(ego.bounding_box.extent.y))
        blueprints = world.get_blueprint_library()

        try:
            camera_blueprint = blueprints.find("sensor.camera.rgb")
            for name, value in {
                "image_size_x": width,
                "image_size_y": height,
                "fov": 100,
                "sensor_tick": fixed_delta,
            }.items():
                camera_blueprint.set_attribute(name, str(value))
            camera = world.spawn_actor(
                camera_blueprint,
                carla.Transform(
                    carla.Location(x=-2.0, z=1.2),
                    carla.Rotation(yaw=180.0, pitch=-5.0),
                ),
                attach_to=ego,
            )
            self.actors.append(camera)
            camera.listen(self._on_camera)

            lidar_blueprint = blueprints.find("sensor.lidar.ray_cast")
            for name, value in {
                "channels": 16,
                "points_per_second": 32000,
                "rotation_frequency": 1.0 / fixed_delta,
                "range": self.LIDAR_RANGE_M,
                "sensor_tick": fixed_delta,
            }.items():
                lidar_blueprint.set_attribute(name, str(value))
            lidar = world.spawn_actor(
                lidar_blueprint,
                carla.Transform(carla.Location(x=-1.5, z=1.8)),
                attach_to=ego,
            )
            self.actors.append(lidar)
            lidar.listen(self._on_lidar)

            obstacle_blueprint = blueprints.find("sensor.other.obstacle")
            for name, value in {
                "distance": self.SONAR_RANGE_M,
                "hit_radius": 0.5,
                "only_dynamics": False,
                "debug_linetrace": False,
                "sensor_tick": fixed_delta,
            }.items():
                obstacle_blueprint.set_attribute(name, str(value))
            for index, yaw in enumerate((180.0, 145.0, 215.0)):
                sensor = world.spawn_actor(
                    obstacle_blueprint,
                    carla.Transform(
                        carla.Location(x=-2.0, z=0.8),
                        carla.Rotation(yaw=yaw),
                    ),
                    attach_to=ego,
                )
                self.actors.append(sensor)
                sensor.listen(self._sonar_callback(index))
        except Exception:
            self.stop()
            raise

    def _on_camera(self, measurement):
        with self._lock:
            self._camera = measurement

    def _on_lidar(self, measurement):
        with self._lock:
            self._lidar = measurement

    def _sonar_callback(self, index):
        def receive(measurement):
            with self._lock:
                self._sonar_hits[index] = (
                    int(measurement.frame),
                    float(measurement.distance),
                )

        return receive

    def rear_camera_frame(self, frame_number):
        with self._lock:
            measurement = self._camera
        if measurement is None or frame_number - measurement.frame > 2:
            return None
        return np.frombuffer(
            measurement.raw_data, dtype=np.uint8
        ).reshape(measurement.height, measurement.width, 4)[..., :3].copy()

    def rear_clearance(self, frame_number):
        with self._lock:
            lidar = self._lidar
            sonar_hits = tuple(self._sonar_hits)
        if lidar is None or frame_number - lidar.frame > 2:
            return None, None

        points = np.frombuffer(lidar.raw_data, dtype=np.float32).reshape(-1, 4)
        lidar_distance = lidar_rear_clearance(
            points,
            vehicle_half_length_m=self._vehicle_half_length_m,
            vehicle_half_width_m=self._vehicle_half_width_m,
        )
        fresh_hits = [
            distance
            for hit in sonar_hits
            if hit is not None
            for hit_frame, distance in (hit,)
            if 0 <= frame_number - hit_frame <= 2
        ]
        sonar_distance = min(fresh_hits, default=self.SONAR_RANGE_M)
        return lidar_distance, sonar_distance

    def stop(self):
        for actor in self.actors:
            if actor.is_alive:
                actor.stop()
        for actor in self.actors:
            if actor.is_alive:
                actor.destroy()
        self.actors.clear()


class FusionSensorRig:
    def __init__(
        self,
        world,
        ego,
        carla,
        fixed_delta,
        width,
        height,
        fov=90.0,
        direction="forward",
    ):
        if direction not in ("forward", "reverse"):
            raise ValueError("direction must be 'forward' or 'reverse'")
        sensor_yaw = 180.0 if direction == "reverse" else 0.0
        sensor_x = -1.5 if direction == "reverse" else 1.5
        lidar_x = -1.5 if direction == "reverse" else 0.0
        self.actors = []
        self.queues = {}
        blueprints = world.get_blueprint_library()
        transform = carla.Transform(
            carla.Location(x=sensor_x, z=2.0),
            carla.Rotation(yaw=sensor_yaw),
        )
        camera_attrs = {
            "image_size_x": width,
            "image_size_y": height,
            "fov": fov,
            "sensor_tick": fixed_delta,
        }
        specifications = (
            ("depth", "sensor.camera.depth", transform, camera_attrs),
            ("semantic", "sensor.camera.semantic_segmentation", transform, camera_attrs),
            ("lidar", "sensor.lidar.ray_cast",
             carla.Transform(
                 carla.Location(x=lidar_x, z=2.2),
                 carla.Rotation(yaw=sensor_yaw),
             ), {
                 "channels": 32,
                 "points_per_second": 56000,
                 "rotation_frequency": 1.0 / fixed_delta,
                 "range": 50,
                 "sensor_tick": fixed_delta,
             }),
            ("radar", "sensor.other.radar", transform, {
                "horizontal_fov": 35,
                "vertical_fov": 20,
                "range": 80,
                "sensor_tick": fixed_delta,
            }),
        )
        try:
            for name, blueprint_id, sensor_transform, attributes in specifications:
                blueprint = blueprints.find(blueprint_id)
                for key, value in attributes.items():
                    blueprint.set_attribute(key, str(value))
                sensor = world.spawn_actor(
                    blueprint, sensor_transform, attach_to=ego
                )
                self.actors.append(sensor)
                self.queues[name] = queue.Queue()
                sensor.listen(self.queues[name].put)
        except Exception:
            self.stop()
            raise

    def read(self, frame_number, timeout=10.0):
        readings = {}
        for name, sensor_queue in self.queues.items():
            while True:
                try:
                    measurement = sensor_queue.get(timeout=timeout)
                except queue.Empty as exc:
                    raise TimeoutError(
                        f"{name} sensor timed out waiting for frame {frame_number}"
                    ) from exc
                if measurement.frame == frame_number:
                    readings[name] = measurement
                    break
                if measurement.frame > frame_number:
                    raise RuntimeError(
                        f"{name} sensor frame mismatch: expected {frame_number}, "
                        f"got {measurement.frame}"
                    )

        depth_measurement = readings["depth"]
        semantic_measurement = readings["semantic"]
        lidar_measurement = readings["lidar"]
        return {
            "depth": decode_depth(
                depth_measurement.raw_data,
                depth_measurement.height,
                depth_measurement.width,
            ),
            "semantic": decode_semantic(
                semantic_measurement.raw_data,
                semantic_measurement.height,
                semantic_measurement.width,
            ),
            "lidar": np.frombuffer(
                lidar_measurement.raw_data, dtype=np.float32
            ).reshape(-1, 4).copy(),
            "radar": decode_radar(readings["radar"]),
        }

    def stop(self):
        for actor in self.actors:
            if actor.is_alive:
                actor.stop()
        alive = [actor for actor in self.actors if actor.is_alive]
        for actor in alive:
            actor.destroy()
        self.actors.clear()
