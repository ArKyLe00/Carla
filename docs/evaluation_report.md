# CARLA Evaluation Report

**Status:** instrumentation and protocol prepared; controlled simulator results are pending  
**Snapshot date:** 2026-12-13

## Summary

This report distinguishes existing repository evidence from the controlled experiments requested below. No new CARLA driving trials were run for this report, so it does not claim measured fallback, tracking, CPU, steering-ablation, scenario-safety, or test-set steering results.

The repository contains 13 `live_runs.jsonl` entries. All have `destination: null` and `route_progress_m: 0`; 12 report `planned_route_m: 0`, and one planned 2017 m without making progress. They are not completed, repeatable fixed-route trials. Older CSVs lack edge latency/fallback and reverse-control diagnostics; the latest diagnostic CSV adds those fields but still lacks cross-track error, CPU usage, and steering jerk. These logs must not be used as Config A/B or ablation evidence.

The checked-in Edge Server road caches cover Town04 and Town04_Opt (the latter
resolves to Town04). The launcher now generates runtime caches for Town01,
Town01_Opt, Town02, and Town02_Opt from CARLA's map topology; controlled route
benchmarks on those maps are still pending. No Town10 cache or labeled
held-out steering test set is checked in.

## Findings from available results

| Evidence source | Result | Finding |
|---|---|---|
| `live_runs.jsonl` (13 records) | 6 `ok`, 5 `interrupted`, 2 `error` | All have no recorded destination and zero route progress; one planned 2017 m but made no progress. The `ok` status alone does not establish destination completion. |
| Historical collision and lane-invasion counters | Collisions: 0–755 per record; lane invasions: 0–61 per record | These are unmatched historical event counts, not rates or safety comparisons. The two error records report a minimap `world_to_pixel()` argument-count `TypeError`; exclude them from performance summaries. |
| Historical run configuration | All 13 have Edge navigation configured with `blend` and a 60 ms client timeout | There is no local-only Config A control and no steering-mode ablation in these records. |
| Lane/steering diagnostic (`live_20261213_165238.csv`) | 8 cumulative lane-invasion events; at 63.6 s, model steer was -1.0 while navigation steer was +0.7259 and blended steer +0.3102 as the counter rose from 6 to 7 | The model opposed a sharp navigation turn in this sample. This is suggestive, not causal proof: the run had no destination and zero route progress. |
| Default steering behavior | Changed from `blend` to `nav_only`; live retest pending | The active KITTI MLP uses vehicle-state and object-count features plus map-relative heading, but no lane-marking pixels or lane-boundary labels. Blending it into route steering can counter the route controller without lane awareness. |
| Edge Server test suite | 25 tests passed | Existing route/server behavior remains covered, and the impairment test verifies the configured async delay is awaited, a 100% drop setting returns HTTP 503, and `/health` is not impaired. |
| Link impairment performance | Not measured in repeated client/server runs | The test verifies middleware behavior, not EdgeNavClient fallback rate, switchover timing, or vehicle tracking under impairment. |
| Reverse-recovery diagnostic run (`live_20261213_163313.csv`; before the gear/throttle change) | 20 reverse requests; 19 sampled controls showed reverse enabled; 0.18 throttle; minimum rear clearance 8 m; maximum displacement 0.03 m | The rear-clearance interlock passed. The vehicle received reverse control but barely moved, pointing to actuation/gear behavior rather than a rear-clearance refusal. |
| Current reverse/braking changes | Implemented; live CARLA retest pending | Reverse now requests manual gear `-1` at 0.35 throttle, capped at 4 km/h, with a one-second no-motion abort. Braking now uses `d_stop = vτ + v²/(2a)` with `τ=1 s`, `a=5 m/s²`, and 0.5 m release hysteresis (no 5 m floor or extra 2 m buffer). |

The historical collision range is deliberately shown only as context: the records have no matched route, controlled speed/scenario, or repeatable seed, and therefore cannot support a causal or comparative conclusion.

## Link impairment controls

The root launcher now accepts `--sim-delay-ms` and `--sim-drop`. The middleware applies them only to `POST /navigation/step`: it waits for the configured delay, then returns HTTP 503 with the configured probability. This is API-level failure injection, not packet loss in a network emulator. Defaults are zero.

Example delay sweep, with no injected drops:

```powershell
.\.venv\Scripts\python.exe run.py 3 --sim-delay-ms 0 --sim-drop 0
.\.venv\Scripts\python.exe run.py 3 --sim-delay-ms 30 --sim-drop 0
.\.venv\Scripts\python.exe run.py 3 --sim-delay-ms 60 --sim-drop 0
.\.venv\Scripts\python.exe run.py 3 --sim-delay-ms 100 --sim-drop 0
```

Use the same fixed start, destination, weather, traffic seed, client timeout, and route for each condition. Keep `--edge-step-stride 1`. Run at least five repetitions per delay. Separately test a declared non-zero drop probability (for example `--sim-drop 0.05`) at a fixed delay.

| Injected delay | Injected drop | Runs | Fallback rate | Switchover time | Mean/max cross-track error |
|---:|---:|---:|---:|---:|---:|
| 0 ms | 0 | Not run | Not measured | Not measured | Not measured |
| 30 ms | 0 | Not run | Not measured | Not measured | Not measured |
| 60 ms | 0 | Not run | Not measured | Not measured | Not measured |
| 100 ms | 0 | Not run | Not measured | Not measured | Not measured |
| Fixed delay | 0.05 | Not run | Not measured | Not measured | Not measured |

Define fallback rate as fallback navigation responses divided by navigation-step requests. Define switchover time as elapsed wall time from the first failed Edge response to the first local-fallback control response. The client timeout is currently 60 ms by default; report the actual configured timeout with each result.

## Requested controlled evaluations

| Evaluation | Required runs and measures | Current evidence/status |
|---|---|---|
| Config A/B | At least five matched runs each, with and without `--edge-nav-url`; per-tick route latency, EdgeNodeCar CPU use, mean/max cross-track error, completion time, collisions | Not measured. There are no matched controls or completed fixed-route runs. New CSVs record edge latency/fallback, but not CPU or cross-track error. |
| Steering ablation | At least five matched runs for `blend`, `nav_only`, and `model_only`; cross-track error, steering-command jerk, lane invasions, completion | Not measured. The three modes are available through `--edge-steer-mode`; the current CSV does not log the required cross-track or jerk series. |
| Safety scenarios | Stopped lead car, crossing pedestrian, and red-light runner at 15, 25, and 40 km/h, with multiple declared seeds; minimum gap and collisions | Not measured. There is no checked-in repeatable scenario harness or scenario-seed record. Collision totals in historical logs alone do not measure minimum gap. |
| Physarum benchmark | At least 30 declared route pairs, mean ± standard deviation, and a second map (Town01 or Town10) | Not measured. Runtime cache generation adds Town01/Town02 map support, but route quality and performance on those maps have not been evaluated. Town04_Opt is not an independent map. |
| Steering test set | Held-out labels and degree-valued predictions; MAE and RMSE in degrees | Not measured. A labeled held-out set and its preprocessing/split metadata are not present in the repository. A single-frame steering error is not a test-set metric. |

## Reporting requirements for the next run

1. Save each run's command line, route start/destination, simulator and map version, fixed delta, weather, traffic seed, model weights, client timeout, impairment settings, and run status alongside its raw CSV.
2. Log each navigation request's latency and fallback flag; compute mean and percentile latency, fallback rate, and switchover time from those per-tick records.
3. Compute cross-track error as shortest point-to-route-segment distance in meters, and steering-command jerk as the second time derivative of the applied normalized steering command. State these definitions with every table.
4. Report CPU measurement method, completion criterion, sample count, mean, standard deviation, and all failed/incomplete runs. For safety scenarios, report the minimum measured vehicle-to-hazard gap as well as collisions.
5. For the steering model, report MAE/RMSE on a held-out labeled test set in degrees, including the sample count and split method.

Until these controlled runs and missing datasets are available, the tables above are intentionally marked **Not measured** rather than populated with estimates.

The added live-demo diagnostics improve stop/recovery triage but do not yet calculate cross-track error, steering jerk, CPU usage, or minimum obstacle gap; those measures still require dedicated instrumentation and controlled runs.

## Tooling validation

The Edge Server unit suite passes **25 tests**, including a test that verifies configured delay is awaited, injected drops return HTTP 503, and `/health` remains unaffected. This validates the impairment hook only; it is not evidence of live EdgeNavClient fallback behavior or vehicle tracking performance.
