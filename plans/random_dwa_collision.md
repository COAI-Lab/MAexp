# Random DWA collision diagnosis and tuning

User steering: solve the observed collision before launching the full Random
evaluation. Prefer tuning at the DWA boundary; keep the existing framework and
the reference physical/sensor/model parameters wherever possible.

The full evaluation launch was cancelled before its launcher executed: no
runs/vit_crossatt_random3_testset directory or launch manifest exists.

Evidence from the completed CUDA probe and exact control replay:
- Testset index0 / map80 / agent2 collides at physical step350.
- Contact point [31,26] was already in the DWA static memory at step36.
- prediction_steps=3 and dt=.1 look ahead .3s only. At speed6 and acceleration2,
  straight braking takes roughly3s and9.3m with the discrete vehicle integrator.
- Emergency brake first occurs at input step347: speed4.392m/s, nearest boundary
  1.610m, discrete braking distance5.043m. At350 distance=.7477m < threshold.75.
- Replay controls match original logs. The immediate mechanism is entering a
  state from which the fallback straight brake cannot stop, not missing map data.

Plan: compare prediction horizons without production edits; if tuning succeeds,
update only the Random DWA YAML and document the departure from the old3-step
default. Validate the original failure and one initial condition per Random test
map with the actual learned policy. Then rerun real CUDA+video, final checks, and
launch the user-authorized1000-case evaluation. If tuning alone cannot retain
braking safety, fix the missing safety condition narrowly in DWA with regression
proof rather than changing environment dynamics or suppressing collision flags.

Progress:
- Parameter-only map80 comparison (actual actor, same fixed initial states):
  10 steps -> 900 physical steps, collision flags [false,false,false], coverage
  87.2007%, 0 emergency-brake steps, 44.4s without rendering.
  30 steps -> same900-step budget, no collisions, coverage42.3945%, 136.2s.
- Prefer10 steps pending all-map checks: longer constant-control trajectories
  constrain useful motion and cost more. No production code/config changed yet.
- Ten-step test finished: 10 maps x3 agents x900 physical steps, no collisions
  and no emergency-brake steps. Source report dwa_tuning/prediction_10_margin_0.0_cpu/report.json.
- Random YAML now selects prediction_steps10; no planner/framework code changes,
  physical max speed6, acceleration2, lidar12, threshold.75 all retained. New
  profile assertion failed at3 and passes at10. Reference alignment documents
  this safety exception explicitly. CUDA/video and final test gates running.
- map73 has low coverage12.48% and short paths; comparing original3-step DWA on
  the same fixed case to distinguish pre-existing policy/goal behavior from a
  tuning regression before launching.
- Baseline3 on map73 gives88.9347% coverage (no collisions), so the10-step
  constant-control horizon introduces a material stall. Ten-step CUDA map80 also
  collision-free but72.1189% coverage (CPU87.20%; tiny inference differences can
  select different trajectories). Do not launch this candidate. Compare5/7-step
  horizons on both the collision case(index0) and stall case(index3).
- User explicitly selected5-step prediction. Random YAML and profile assertion
  now use5 (0.5s). Await both-case validation before launching; if it fails,
  retain5 as requested and resolve braking safety separately.
- Final5: all10 sampled maps /30 agents have no collisions; map73 coverage71.07%
  with useful motion (compared to10-step12.48%). Actual CUDA map80 reaches95.0129%
  at step614, no collisions,124 retained PNG/MP4 frames. All173 tests pass under
  both Python3.8/PyTorch1.9 and Python3.13/PyTorch2.9 with FFmpeg integrations.
- Collision addressed by changing only Random prediction_steps3->5. Source loop,
  DWA implementation, model, physics and collision metric remain unchanged. Full
  testset results may still contain failures; ten sampled cases are not a proof
  for every initial state. Formal launch pending, with guards for final5 evidence.
- Formal1000-case evaluation startedPID2952963, directory
  runs/vit_crossatt_random3_testset/eval_20261019T033323Z_9fdccd32.
  Startup confirmed27 completed,0 failures,0 observed collision cases. First
  episode reproduces the final5 CUDA result:614steps,95.0129%,124frames, no
  collisions. Per-episode PNG/MP4 in oneflat visualizations folder, no episodes
  or debug step_logs. No continuous tracking requested; task complete at startup.
