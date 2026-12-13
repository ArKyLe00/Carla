# Project setup and usage

This repository contains two cooperating applications:

- **EdgeNodeCar**: `CARLA/EdgeNodeCar/CAR` runs local perception and vehicle
  control, and can receive route guidance from EdgeServerNavigation.
- **EdgeServerNavigation**: `CARLA/EdgeServerNavigation` provides route
  planning and the web dashboard.

## Requirements

- Python 3.12 and the repository-root `.venv`.
- A CARLA server running on the driving client's configured host and RPC port (default `localhost:2000`). The launcher does not start CARLA itself.

The virtual environment should include the dependencies from both projects' `requirements.txt` files.

See the [evaluation report](./evaluation_report.md) for the benchmark protocol,
link-impairment controls, current evidence inventory, and outstanding
controlled experiments.

## First-time setup on Windows

Install Python 3.12, clone this repository, then open PowerShell in the repository root and run:

```powershell
.\setup.ps1
```

The script creates `.venv`, installs both applications' requirements, checks the installed packages, and prints the launcher command. If PowerShell blocks the script, allow it for the current terminal only and retry:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup.ps1
```

To run EdgeNodeCar, install CARLA Simulator separately and install its matching
PythonAPI wheel into the project environment. The script warns if `import
carla` is unavailable. EdgeServerNavigation itself does not require CARLA, but
the `run.py` launcher connects to CARLA to load the selected map and prepare
road-cache files for both applications.

## Start the applications

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe run.py
```

Choose an application from the menu, then select one of **Town01**,
**Town01_Opt**, **Town02**, or **Town02_Opt**. The launcher loads that map into
CARLA and generates matching elevation-aware road caches for EdgeNodeCar and
EdgeServerNavigation before starting the selected application(s). The dashboard
opens with the same map selected.

Choose an option from the menu:

1. **EdgeNodeCar only** — starts `live_demo.py`.
2. **EdgeServerNavigation only** — starts the server, opens its dashboard in
   your default browser, and prints the dashboard URL.
3. **Both applications** — asks for confirmation, starts EdgeServerNavigation
   on an automatically selected available localhost port, opens its dashboard
   in your default browser, then starts EdgeNodeCar connected to that port.

EdgeServerNavigation listens on `127.0.0.1` and uses an automatically selected
port, excluding EdgeNodeCar's default CARLA RPC and Traffic Manager ports. For
combined mode, the launcher passes the selected EdgeServerNavigation URL to
EdgeNodeCar.
The launcher suppresses routine Uvicorn HTTP access logs while leaving startup and error messages visible.
Pass `--map Town02` (or any of the four listed choices) to skip the map prompt.

## Collect data and train a steering model

The driving module can collect synchronized CARLA driving data and train
separate forward and reverse multimodal control models. Traffic Manager
autopilot is the default control source for forward lane-following data. Each sample
contains camera, depth, semantic, LiDAR, radar, and vehicle-state data alongside
its steering, throttle, and brake. Lane position and road-status
metadata are recorded too, but are not currently model inputs or training
targets. Training holds out complete episodes for validation, rather than
splitting adjacent frames between training and validation.

Reverse demonstrations use rear-facing sensors and a low-speed clearance
interlock; reverse gear and clearance checks remain safety-controlled. Read the
detailed guide for prerequisites, the data-collection process and controls,
the manual-mode confirmation and chase camera, exact commands, output paths,
and evaluation cautions:

- [What the collector records and how to collect demonstrations](../CARLA/EdgeNodeCar/training/README.md#collecting-data)
- [Forward model training commands and validation](../CARLA/EdgeNodeCar/training/README.md#training-the-forward-model)
- [Reverse data collection and training](../CARLA/EdgeNodeCar/training/README.md#reverse-demonstrations)

## Elevation-aware routing and obstacle safety

Road caches use format version 2 and store XYZ coordinates. `run.py` generates
the selected Town01 or Town02 cache from the live CARLA map and copies it to
both application config directories. The router only
connects nearby road endpoints when their elevations match and their forward
directions form a turn-compatible transition. Routes stay aligned with the
vehicle's current heading and cannot traverse cached one-way segments backwards.
The dashboard color-codes road heights and offers a level selector when a
destination click overlaps multiple decks.

Both application config directories receive the same version-2 cache before
launch. Old XY-only caches are rejected rather than used for potentially
incorrect routing.

The driving client indexes CARLA's fixed environment obstacles and combines
them with nearby vehicles, pedestrians, and props for a speed-dependent
emergency-braking check. This is a conservative safety aid, not a guarantee
against collisions; use a controlled simulation and keep CARLA's collision
sensor enabled.

You can also select an option directly:

```powershell
.\.venv\Scripts\python.exe run.py 1
.\.venv\Scripts\python.exe run.py 2
.\.venv\Scripts\python.exe run.py 3
```

Option `3` always asks for confirmation before starting either application. Press `Ctrl+C` to stop the running application(s).
For Edge link testing, pass `--sim-delay-ms` (non-negative milliseconds) and `--sim-drop` (probability from 0 to 1); impairment is applied to navigation-step requests only. For example:

```powershell
.\.venv\Scripts\python.exe run.py 3 --sim-delay-ms 30 --sim-drop 0.05
```

## Run tests

Run the driving tests from the repository root in PowerShell. Its imports use the repository package namespace:

```powershell
$oldPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = (Get-Location).Path
Push-Location CARLA\EdgeNodeCar\CAR
& ..\..\..\.venv\Scripts\python.exe -m unittest discover -s tests -v
Pop-Location
$env:PYTHONPATH = $oldPythonPath

Push-Location CARLA\EdgeServerNavigation
& ..\..\.venv\Scripts\python.exe -m unittest discover -s tests -v
Pop-Location
```
