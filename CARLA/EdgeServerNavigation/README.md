# CARLA Edge Navigation Server

The Edge Node serves the map dashboard and calculates routes for the CARLA driving client. Its cached Town04 road geometry is exposed in full to the dashboard and converted into a connected, weighted graph for routing.

## Routing

The router preserves the coordinates in the road cache. Where coordinates fall into the same 2 m topology cell, it connects them with explicit edges weighted by their actual distance instead of moving the road points onto a grid. It uses exact weighted Dijkstra routing, so the selected route is optimal for the reconstructed graph. Dynamic obstacles increase the cost of intersecting road segments and are included in replans.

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
