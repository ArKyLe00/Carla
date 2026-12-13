# CARLA Driving Module — Node 1 (Vehicle Onboard AI)

**Node 1** is the vehicle-onboard autonomous driving module of a **Distributed Edge AI Autonomous Vehicle System** for **CARLA Simulator**.  
It runs real-time perception, steering inference, and collision-avoidance braking locally on the simulation machine while receiving **exact weighted shortest-path** routes, turn-by-turn navigation guidance, and live destination/obstacle updates from **Node 2 (Edge Navigation Server)**.

---

## Distributed Edge Architecture

```text
┌─────────────────────────────────────────────┐         HTTP Keep-Alive         ┌─────────────────────────────────────────────┐
│        NODE 1: Vehicle Onboard AI           │ ◄─────────────────────────────► │       NODE 2: Edge Navigation Server        │
│   (CARLA + PyTorch + YOLOv8 + Failsafe)     │    (LAN / Wi-Fi / Localhost)    │  (FastAPI + Dijkstra + /dashboard)            │
├─────────────────────────────────────────────┤                                 ├─────────────────────────────────────────────┤
│ • Reads current standing (x, y, yaw)        │  POST /plan_route               │ • Lazy-loads road graph (1 map in RAM)      │
│ • YOLOv8 obstacle detection & E-Brake       │ ──────────────────────────────► │ • Exact weighted route planning             │
│ • Neural steering (KITTI / Fused model)     │  POST /navigation/step (20 Hz)  │ • Pure Pursuit + Stanley guidance           │
│ • Hybrid local RouteFollower failsafe       │ ◄────────────────────────────── │ • Tap-anywhere /dashboard & /obstacles      │
└─────────────────────────────────────────────┘                                 └─────────────────────────────────────────────┘
```

### Key Features
* **Safety-First Edge Split:** YOLOv8 obstacle emergency braking and neural steering run 100% locally at full CARLA FPS. Braking distance is calculated from speed, reaction time, and configured deceleration.
* **Hybrid Edge Streaming with Local Failsafe (`EdgeNavClient`):** Streams per-tick navigation instructions over persistent HTTP keep-alive (`--edge-timeout`, default `60 ms`). If Node 2 disconnects or lags, Node 1 seamlessly switches to its locally cached route (`FALLBACK`).
* **Local Dynamic Physarum Fallback:** If Node 1 is launched without `--edge-nav-url`, `RoadRouter` uses the local `DynamicPhysarumSolver` (`OfflineCacheRouter`) directly instead of CARLA's legacy A* planner.
* **Third-Person Chase View:** The display camera follows behind and above the vehicle, while a separate forward-facing camera remains dedicated to perception and driving models.

---

## Project Structure

```text
CARLA_Driving_Module/
├── live_demo.py                  # Main CARLA + Edge AI driving entry point
├── kritty_motion_controller.py   # KITTI MLP steering model (AVControlModel)
├── fused_control_model.py        # Multimodal RGB/Depth/Semantic/LiDAR/Radar model
├── fused_carla_sensors.py        # Synchronous CARLA sensor rig
├── navigation/
│   ├── edge_client.py            # Hybrid EdgeNavClient + local RouteFollower failsafe
│   ├── physarum_solver.py        # Dynamic Physarum Solver (slime mold algorithm)
│   ├── offline_router.py         # Road-cache Dynamic Physarum router
│   ├── route_follower.py         # Pure Pursuit + Stanley controller
│   └── router.py                 # RoutePlan & local Dynamic Physarum RoadRouter
├── visualization/
│   └── minimap.py                # Live 2D road map + route overlay
├── config/                       # Road geometry caches (Town04)
├── tests/                        # Unit & live Node 1 ↔ Node 2 integration tests
├── steer_model.pth               # Pretrained KITTI steering weights
├── steer_fusion.pth              # Pretrained multimodal weights
├── yolov8n.pt                    # YOLOv8 Nano weights
└── requirements.txt
```

---

## Quick Start (Connected to Node 2)

```bash
python live_demo.py --edge-nav-url http://<NODE2_IP>:8000
```

With an active route, steering defaults to `nav_only`; the KITTI steering model does not receive lane-marking pixels or lane-boundary labels. Use `--edge-steer-mode blend` only for experiments until it is trained and validated on CARLA lane-following data.

## Training lane-aware steering

Use the manual demonstration collector and episode-held-out trainer in
[`training/README.md`](../training/README.md). Forward and reverse demonstrations
are recorded and trained separately; reverse checkpoints are not accepted by the
live forward controller.

## Running Tests

```bash
python -m unittest discover -s tests -v
```
