# CARLA Distributed Driving Project

This repository contains two cooperating applications:

- **Driving client**: `CARLA/EdgeNodeCar/CAR` runs local perception and vehicle control, and can receive navigation from the Edge Node.
- **Edge Node**: `CARLA/EdgeServerNavigation` provides route planning and the web dashboard.

## Requirements

- Python 3.12 and the repository-root `.venv`.
- A CARLA server running on the driving client's configured host and RPC port (default `localhost:2000`). The launcher does not start CARLA itself.

The virtual environment should include the dependencies from both projects' `requirements.txt` files.

See [evaluation_report.md](./evaluation_report.md) for the benchmark protocol, link-impairment controls, current evidence inventory, and outstanding controlled experiments.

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

To run the driving client, install the CARLA simulator separately and install its matching PythonAPI wheel into the project environment. The script warns if `import carla` is unavailable; the Edge Node server does not require CARLA.

## Start the applications

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe run.py
```

Choose an option from the menu:

1. **Driving client only** — starts `live_demo.py`.
2. **Edge Node only** — starts the Node server, opens its dashboard in your default browser, and prints the dashboard URL.
3. **Both** — asks for confirmation, starts the Node server on an automatically selected available localhost port, opens its dashboard in your default browser, then starts the driving client connected to that port.

The Edge Node listens on `127.0.0.1` and uses an automatically selected port, excluding the driving client's default CARLA RPC and Traffic Manager ports. For combined mode, the launcher passes the selected Edge Node URL to the driving client.
The launcher suppresses routine Uvicorn HTTP access logs while leaving startup and error messages visible.

## Elevation-aware routing and obstacle safety

Town04 road caches use format version 2 and store XYZ coordinates. The router only
connects nearby road endpoints when their elevations match and their forward
directions form a turn-compatible transition. Routes stay aligned with the
vehicle's current heading and cannot traverse cached one-way segments backwards.
The dashboard color-codes road heights and offers a level selector when a
destination click overlaps multiple decks.

Both `CARLA/EdgeNodeCar/CAR/config/town04_roads_cache.json` and
`CARLA/EdgeServerNavigation/config/town04_roads_cache.json` must contain the same
version-2 cache. Regenerate the driving client's cache from a running Town04
CARLA server with `live_demo.py --refresh-map-cache`, then copy that cache to the
Edge Server config directory. Old XY-only caches are rejected rather than used
for potentially incorrect routing.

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
