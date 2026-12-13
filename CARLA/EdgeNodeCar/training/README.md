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

From the repository root, collect three episodes and train a forward model:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py all --episodes 3 --behavior forward
```

Or run collection and training separately:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py collect --episodes 3 --behavior forward
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py train --behavior forward
```

The collector opens an OpenCV window. Use **W** to raise throttle, **S** to
increase braking, **A/D** to steer, **X** to center steering, **E** to release
pedals, **Space** for full braking, and **Q** to finish an episode. Each episode
starts a fresh vehicle at `--spawn-index`; choose a suitable spawn point with
`--spawn-index N`. Samples are synchronized and downsampled at 160x90; map lane
offset, lane width, and on-road status are also recorded for later analysis.

The dataset is written to `CARLA\EdgeNodeCar\training\data\manifest.jsonl`.
Training requires at least two distinct episodes and reserves complete episodes
for validation, avoiding leakage between adjacent frames. The best-validation
checkpoint is written to `training\checkpoints\fused_forward.pth`.
Three episodes are only the minimum for a held-out split; collect different
routes and spawn points, including narrow roads, before judging generalization.
The checkpoint is not activated automatically. After evaluating it, pass it to
`live_demo.py` with `--fusion-weights` and explicitly select
`--edge-steer-mode blend` for a controlled experiment.

## Reverse demonstrations

Collect a separate reverse dataset and train a separate checkpoint with:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py all --episodes 3 --behavior reverse
```

Reverse collection uses rear-facing RGB/depth/semantic/LiDAR/radar sensors, a
4 km/h speed cap, and a rear-clearance interlock. It does not let the model
choose reverse gear: gear selection and clearance checks remain a deterministic
safety responsibility. The reverse checkpoint is saved separately as
`fused_reverse.pth`; the live forward controller rejects it by default. Validate
it in a dedicated reverse-only test harness before considering any runtime
integration.

Use separate dataset directories when collecting multiple independent
experiments, or intentionally append episodes to the default manifest. Example:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py all --episodes 3 --behavior forward `
  --dataset-dir CARLA\EdgeNodeCar\training\data\town04_narrow
```
