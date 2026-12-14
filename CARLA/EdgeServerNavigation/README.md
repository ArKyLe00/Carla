# EdgeServerNavigation

EdgeServerNavigation serves the map dashboard and calculates routes for
EdgeNodeCar. Version-2 CARLA road caches are exposed to the dashboard and
converted into directed, weighted graphs for routing. The root `run.py`
launcher prepares matching caches for Town01, Town01_Opt, Town02, and
Town02_Opt from the selected live CARLA map.

## Routing

The router preserves the coordinates and forward segment order in the road cache. Where nearby endpoints in the same 2 m topology cell have matching elevations, it adds short, turn-compatible connectors weighted by their actual distance instead of moving road points onto a grid. Start snapping considers the vehicle heading, and forward-only weighted Dijkstra prevents routes from traversing cached lanes backwards. Connector-only geometry is omitted from steering waypoints. Dynamic obstacles increase the cost of intersecting road segments and are included in replans.

The route response includes the exact routing algorithm, physical path length, weighted cost, graph size, connector count, obstacle count, and solve time. These values are also included in the live dashboard telemetry.

## Start

From the repository root, use the launcher:

```powershell
.\.venv\Scripts\python.exe run.py 2
```

The launcher prompts for a map, loads it into CARLA, prepares its road cache,
and opens the dashboard with that map displayed. EdgeServerNavigation serves
`/dashboard`, `/health`, `/maps`, and `/map_roads/{map_name}`.

## Tests

From this directory, run:

```powershell
..\..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
