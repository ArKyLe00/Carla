# CARLA control-model training

These scripts collect synchronized CARLA data and train the multimodal
`FusedControlModel` (RGB, depth, semantic segmentation, LiDAR, radar, and
vehicle state). CARLA Traffic Manager autopilot is the default control source;
the model learns to reproduce its steering, throttle, and brake. Manual
collection is optional and requires an explicit confirmation before the vehicle
is spawned.

## Requirements

- Start CARLA on the selected map (Town04 by default).
- Use the project's Python environment with PyTorch, NumPy, and OpenCV installed.
- Stop `live_demo.py` or any other synchronous CARLA client before collecting;
  the collector temporarily enables synchronous mode and restores world settings
  when it exits.

For an interactive workflow that selects and loads a CARLA map, chooses forward
or reverse behavior, and then collects and/or trains, start CARLA and run this
from the repository root:

```powershell
.\.venv\Scripts\python.exe train_and_collect.py
```

Reverse collection uses confirmed manual controls and trains a separate
reverse checkpoint. The launcher reuses the collector and trainer documented
below.

## Collecting data

[`collect_data.py`](./collect_data.py) records synchronized RGB, depth,
semantic segmentation, LiDAR, radar, and vehicle state, plus the applied
steering, throttle, and brake. By default, CARLA Traffic Manager drives the
vehicle. The collector stores lane offset, lane width, on-road status, road ID,
and lane ID as metadata. The current model does not use those lane fields as
inputs or targets; it learns the control values from the sensor and vehicle
state inputs. Each manifest row records whether its controls came from
`autopilot` or confirmed `manual` mode.

From the repository root in PowerShell, collect three forward episodes:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py collect --episodes 3 --behavior forward --control-mode autopilot --town Town10HD_Opt --spawn-index 0 --max-seconds 45 --dataset-dir CARLA\EdgeNodeCar\training\data\lane_following_autopilot
```

The master command uses successive spawn indices for the episodes. For manual
collection, explicitly select `--control-mode manual`; the collector asks for
confirmation before spawning the vehicle and shows a third-person camera
behind and above it. The recorded model input remains the forward-facing
training sensor:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\collect_data.py --behavior forward --control-mode manual --spawn-index 0
```

In confirmed forward manual mode, use **W** to raise throttle, **S** to brake,
**A/D** to steer, **X** to center steering, **E** to release pedals, **Space**
for full braking, and **Q** to finish. In reverse manual mode, the chase camera
sits in front of the vehicle and faces backward so the rear is visible. Use
**W** for forward throttle, **S** for reverse throttle, **A/D** to steer, **X**
to center, **E** to release pedals, **Space** to brake, and **Q** to finish.
Direction changes brake to a stop before shifting. Forward repositioning in a
reverse episode is not recorded; reverse samples are saved only when rear
clearance is safe. In autopilot mode, **Q** ends the current episode;
`--max-seconds` can end it automatically. Each episode starts a fresh vehicle
at its spawn index. Samples are synchronized and downsampled at 160x90.

The master command runs the collector once per episode. To collect individual
episodes directly, use [`collect_data.py`](./collect_data.py); each run gets a
timestamped episode ID by default and appends to that dataset's manifest:

```powershell
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\collect_data.py --behavior forward --control-mode autopilot --town Town10HD_Opt --spawn-index 0 --max-seconds 45
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\collect_data.py --behavior forward --control-mode autopilot --town Town10HD_Opt --spawn-index 50 --max-seconds 45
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
.\.venv\Scripts\python.exe CARLA\EdgeNodeCar\training\master.py train --behavior forward --dataset-dir CARLA\EdgeNodeCar\training\data\lane_following_autopilot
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
  --control-mode manual `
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
