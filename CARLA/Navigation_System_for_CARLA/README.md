# CARLA Edge Navigation Server — Node 2 (Dynamic Physarum Solver)

**Node 2** is the lightweight Edge Navigation & Mission Server of a **Distributed Edge AI Autonomous Vehicle System** for **CARLA Simulator**.  
It offloads road-graph construction, **Dynamic Physarum Solver (slime mold)** routing, turn-by-turn maneuver guidance, and dynamic obstacle rerouting from **Node 1 (the vehicle PC)**—and hosts a live **Tap-Anywhere Web/Mobile Dashboard** (`/dashboard`) so you can monitor and reroute the vehicle in real time.

---

## Key Features

* **Dynamic Physarum Solver (Slime Mold Algorithm):** Replaces static A* shortest-path search with an adaptive tubular conductivity network (`navigation/physarum_solver.py`):
  * Topological degree-2 chain contraction reduces Town04's 15,349-node road graph to 411 terminal nodes and 714 exact-length macro-edges for ~17–36 ms solve times.
  * Solves Kirchhoff nodal pressure equations ($L \cdot p = b$) and updates Poiseuille flux $Q_e = (D_e / L_e^{\text{eff}})(p_u - p_v)$ and tube conductivity $D_e(t + \Delta t) = \max(D_{\min}, (1 - \gamma \Delta t)D_e(t) + \Delta t |Q_e|^\mu)$.
  * Retains conductivity memory for fast **warm-started dynamic replanning** when the vehicle moves, destination changes, or dynamic obstacles are injected/cleared (`POST /obstacles`, `DELETE /obstacles`).
* **Zero CARLA / PyTorch Overhead:** Runs purely on Python, FastAPI, Uvicorn, NumPy, SciPy, and NetworkX.
* **Single-Map Lazy Caching:** Loads only the active CARLA map's road graph and solver into memory and evicts the previous one automatically.
* **Tap-Anywhere-on-the-Map (`/dashboard`):** Interactive HTML5 `<canvas>` map where clicking/tapping any spot snaps to the nearest reachable road (`POST /set_destination`) and pushes the new route to Node 1 mid-drive.
* **Automatic Off-Route Replanning:** Detects lateral route deviation (`> 4.5 m`) and warm-starts the Physarum solver from the vehicle's live position.

---

## Project Structure

```text
Navigation_System_for_CARLA/
├── edge_server.py               # FastAPI Edge server & REST endpoints
├── schemas.py                   # Pydantic v2 request/response models
├── dashboard.html               # Live mobile/desktop map & tap-to-reroute UI
├── navigation/
│   ├── physarum_solver.py       # Dynamic Physarum Solver (slime mold algorithm)
│   ├── offline_router.py        # CARLA-free lazy road-cache Dynamic Physarum router
│   ├── route_follower.py        # Pure Pursuit + Stanley steering & speed controller
│   ├── gps_tracker.py           # Odometry, GPS & route progress tracker
│   └── router.py                # RoutePlan dataclass & departure check
├── config/                      # Pre-cached road network (town04_roads_cache.json)
├── tests/                       # FastAPI TestClient & offline unit tests
└── requirements.txt
```

---

## Running & Testing

1. Start the Edge server:
   ```bash
   uvicorn edge_server:app --host 0.0.0.0 --port 8000
   ```
2. Run all offline & integration tests:
   ```bash
   python -m unittest discover -s tests -v
   ```
