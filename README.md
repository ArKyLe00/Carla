# CARLA Distributed Edge AI Driving Project

This repository contains two cooperating applications for CARLA:

- **EdgeNodeCar** (`CARLA/EdgeNodeCar/CAR`) runs onboard perception, vehicle
  control, route following, and local safety behavior.
- **EdgeServerNavigation** (`CARLA/EdgeServerNavigation`) provides route
  planning, navigation updates, and a web dashboard.

EdgeNodeCar can use EdgeServerNavigation for route guidance and falls back to
local route following if the server is unavailable. CARLA Simulator must be
installed separately.

## Start here

For Python setup, launching the applications, and running tests, see the
[project setup and usage guide](docs/README.md).
The `run.py` launcher prompts for Town01, Town01_Opt, Town02, or Town02_Opt and
loads the selected map for CARLA and the dashboard.

## Documentation

- [Interactive training launcher](train_and_collect.py): select and load a CARLA
  map, collect forward or reverse demonstrations, and train from the menu.
- [EdgeNodeCar driving application](CARLA/EdgeNodeCar/CAR/README.md): onboard
  architecture, navigation, safety behavior, and quick start.
- [EdgeServerNavigation](CARLA/EdgeServerNavigation/README.md): route planning,
  dashboard, and server tests.
- [Training guide](CARLA/EdgeNodeCar/training/README.md): what data is
  collected, collection controls, forward and reverse training commands,
  validation, and checkpoint paths.
- [Evaluation report](docs/evaluation_report.md): current evidence, test
  protocols, and outstanding controlled evaluations.
- [Project setup and usage](docs/README.md): dependencies, Windows setup,
  launcher options, and test commands.

The training guide links to the collection and training Python entry points:
[`collect_data.py`](CARLA/EdgeNodeCar/training/collect_data.py),
[`train_model.py`](CARLA/EdgeNodeCar/training/train_model.py), and
[`master.py`](CARLA/EdgeNodeCar/training/master.py).

For the menu-driven workflow, start CARLA and run from the repository root:

```powershell
.\.venv\Scripts\python.exe train_and_collect.py
```
