# Use cases

Target robot: an indoor warehouse AMR, up to 1.5 m/s, sharing aisles with people
and forklifts. The numbers are **targets**, not results.

| ID | Use case | Target | Status |
|---|---|---|---|
| UC-01 | Detect obstacles and free space; unknown is never free | Recall ≥ 99% for objects ≥ 10 cm within 5 m, ≥ 10 Hz | 98.1% of occupied cells within 5 m in simulation; not measured per object |
| UC-02 | Detect, track and yield to people | Recall ≥ 99.5% within 6 m | Tracking done in simulation, no person detector |
| UC-03 | Slow or stop before a collision | Camera to command p99 ≤ 200 ms | Trained model in the loop in Isaac Sim. Capture to obstacles alone takes 138–171 ms (median) there, up to 422 ms; not yet met |
| UC-04 | Degrade safely on sensor or node faults | Every injected fault reaches the right state | Sector loss and stale input done |
| UC-05 | Blind corners and forklifts | To be defined | Planned |
| UC-06 | Approach a pallet or dock | ≤ 2 cm, ≤ 1° | Planned |
| UC-07 | Run fully offline | No change with the network unplugged | Planned |
| UC-08 | Record and replay stop events (MCAP) | Replay gives the same decision | Done in simulation, without camera images |

## Why 6 m

At 1.5 m/s, with 1 m/s² braking and 0.2 s reaction time, the robot needs
0.3 + 1.125 ≈ 1.4 m and 1.7 s to stop. A person approaching at 1.6 m/s covers
another 2.7 m. With a 0.3 m margin that is about 4.5 m, so 6 m leaves reserve.
