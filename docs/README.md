# CARLA Distributed Driving Project

This repository contains two cooperating applications:

- **Driving client**: `CARLA/EdgeNodeCar/CAR` runs local perception and vehicle control, and can receive navigation from the Edge Node.
- **Edge Node**: `CARLA/EdgeServerNavigation` provides route planning and the web dashboard.

## Requirements

- Python 3.12 and the repository-root `.venv`.
- A CARLA server running on the driving client's configured host and RPC port (default `localhost:2000`). The launcher does not start CARLA itself.

The virtual environment should include the dependencies from both projects' `requirements.txt` files.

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

You can also select an option directly:

```powershell
.\.venv\Scripts\python.exe run.py 1
.\.venv\Scripts\python.exe run.py 2
.\.venv\Scripts\python.exe run.py 3
```

Option `3` always asks for confirmation before starting either application. Press `Ctrl+C` to stop the running application(s).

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
