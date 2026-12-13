# CARLA control-model training

These scripts collect synchronized CARLA demonstrations and train the existing
multimodal `FusedControlModel` (RGB, depth, semantic segmentation, LiDAR, radar,
and vehicle state). The RGB and semantic inputs let the model learn from road
edges and lane markings; steering and pedal targets come from keyboard
demonstrations rather than CARLA autopilot.

## Requirements

- Start CARLA on the selected map (Town04 by default).
- Use the project's Python environment with PyTorch, NumPy, and OpenCV installed.
- Stop `live_demo.py` or any other synchronous CARLA client before collecting;
  the collector temporarily enables synchronous mode and restores world settings
  when it exits.

## Collecting data

[`collect_data.py`](./collect_data.py) manually records synchronized
demonstrations. It captures RGB, depth, semantic segmentation, LiDAR, radar,
and vehicle state, plus the applied steering, throttle, and brake. It also
stores lane offset, lane width, on-road status, road ID, and lane ID as
metadata. The current model does not use those lane fields as inputs or
targets; it learns the demonstrated control values from the sensor and vehicle
state inputs.

From the repository root in PowerShell, collect three forward episodes:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py collect --episodes 3 --behavior forward
```

For a lane-following dataset, manually demonstrate lane keeping across varied
routes and spawn points, and save it separately:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py collect --episodes 3 --behavior forward --dataset-dir CARLA\EdgeNodeCar\training\data\lane_following
```

The collector opens an OpenCV window. Use **W** to raise throttle, **S** to
increase braking, **A/D** to steer, **X** to center steering, **E** to release
pedals, **Space** for full braking, and **Q** to finish an episode. Each episode
starts a fresh vehicle at `--spawn-index`; choose a suitable spawn point with
`--spawn-index N`. Samples are synchronized and downsampled at 160x90.

The master command runs the collector once per episode. To collect individual
episodes directly, use [`collect_data.py`](./collect_data.py); each run gets a
timestamped episode ID by default and appends to that dataset's manifest:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\collect_data.py --behavior forward --spawn-index 0
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\collect_data.py --behavior forward --spawn-index 1
```

Use options such as `--host`, `--port`, `--town`, `--sample-every`, and
`--max-seconds` to configure collection; run `collect_data.py --help` for all
options.

## Training the forward model

[`train_model.py`](./train_model.py) trains from the dataset manifest. At least
two distinct episodes are required; complete episodes are held out for
validation. Collect more than the minimum across varied routes and spawn
points, including narrow roads, before judging generalization.

Train from the default dataset, or use the same `--dataset-dir` used during
collection for a separate lane-following dataset:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py train --behavior forward
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py train --behavior forward --dataset-dir CARLA\EdgeNodeCar\training\data\lane_following
```

You can also train directly from a manifest:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\train_model.py --behavior forward
```

To collect and train in one command, use `master.py all`:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py all --episodes 3 --behavior forward
```

The best-validation checkpoint is saved to
`CARLA\EdgeNodeCar\training\checkpoints\fused_forward.pth` by default. It is
not activated automatically. Evaluate it before passing it to `live_demo.py`
with `--fusion-weights`; use `--edge-steer-mode blend` only for a controlled
experiment with an active EdgeServerNavigation route.

## Reverse demonstrations

Collect a separate reverse dataset and train a separate checkpoint. Reverse
collection uses rear-facing RGB/depth/semantic/LiDAR/radar sensors, a 4 km/h
speed cap, and a rear-clearance interlock:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py all --episodes 3 --behavior reverse `
  --dataset-dir CARLA\EdgeNodeCar\training\data\reverse
```

The model does not choose reverse gear: gear selection and clearance checks
remain deterministic safety responsibilities. The reverse checkpoint is saved
separately as `fused_reverse.pth`; the live forward controller rejects it by
default. Validate it in a dedicated reverse-only test harness before considering
runtime integration. Use separate dataset directories for independent
experiments, or intentionally append episodes to an existing manifest.

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py all --episodes 3 --behavior forward `
  --dataset-dir CARLA\EdgeNodeCar\training\data\town04_narrow
```
