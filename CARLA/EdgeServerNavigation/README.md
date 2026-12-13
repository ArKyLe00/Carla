# CARLA Edge Navigation Server

The Edge Node serves the map dashboard and calculates routes for the CARLA driving client. Its cached Town04 road geometry is exposed in full to the dashboard and converted into a directed, weighted graph for routing.

## Routing

The router preserves the coordinates and forward segment order in the road cache. Where nearby endpoints in the same 2 m topology cell have matching elevations, it adds short, turn-compatible connectors weighted by their actual distance instead of moving road points onto a grid. Start snapping considers the vehicle heading, and forward-only weighted Dijkstra prevents routes from traversing cached lanes backwards. Connector-only geometry is omitted from steering waypoints. Dynamic obstacles increase the cost of intersecting road segments and are included in replans.

The route response includes the exact routing algorithm, physical path length, weighted cost, graph size, connector count, obstacle count, and solve time. These values are also included in the live dashboard telemetry.

## Start

From the repository root, use the launcher:

```powershell
.\.venv\Scripts\python.exe run.py 2
```

The dashboard URL is printed by the launcher. The Edge Node serves `/dashboard`, `/health`, `/maps`, and `/map_roads/{map_name}`.

## Tests

From this directory, run:

```powershell
..\..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
