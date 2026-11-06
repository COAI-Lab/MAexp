# Unified evaluation implementation plan

Goal: one YAML per scene + policy, with learned and planning policies using the same existing evaluation runner.

Approved scope: raycast_2d sensing for fair comparisons; Maze/Random planning parameters reference the original yaml/*_ft.yaml and env_v8_ft.add_ft_config; retain Indoor/Outdoor configurations. Random means random3. Preserve the original DWA now named dwa. Do not start full evaluation or change training algorithms.

Design: extend models/checkpoint.py to accept native MARLlib Tune checkpoint files/directories and parent-trial params.json; normalize actor-prefixed tensors in memory and retain checkpoint/input-contract provenance. Existing exported actors and legacy checkpoints remain supported. This lets policy.model.checkpoint point at checkpoint-6600 directly without a separate evaluation loop or temporary actor copy. Reuse run_batch -> run_simulation for all fixed-testset evaluations. Record a policy-independent evaluation protocol in metadata so runs can be compared by testset, map contents, seed, sensing, dynamics, navigation, budget and goal cadence. Policy preprocessing/communication strategy remains algorithm-owned.

Tasks:
- [x] Add failing checkpoint tests for native directory layout, metadata, actor prefix, ambiguity and malformed actors; implement compatibility and compare with the existing exported checkpoint-6600 actor.
- [x] Add evaluation protocol regression tests; attach protocol metadata to the shared batch runner, retaining episode accounting and metrics.
- [x] Organize configs/evaluation/{maze,random3,indoor,outdoor}/{policy}.yaml. Maze/Random share their fixed testset, map order, seed, environment, agents, DWA, no A*, cadence and rendering across four policies. Indoor/Outdoor retain their existing single-map evaluation scope and common per-scene settings.
- [x] Update references/documentation; test config uniqueness and comparison invariants, exercise all Maze/Random policies on bounded testset episodes, and run relevant regressions.

Acceptance: native checkpoint and exported actor yield identical actor weights/predictions; all configs resolve; same-scene comparisons share protocol; policy differences do not change testset/seed/budget/metric handling; existing collection/training behavior preserved. External datasets/checkpoints remain untracked assets.

Verification: 270 tests completed successfully (12 skipped) under Python 3.13/PyTorch 2.9; 11 focused tests passed under Python 3.8/PyTorch 1.9. All 14 YAMLs loaded. All eight Maze/Random scene-policy pairs completed one three-step real-map testset episode with matching per-scene protocol fingerprints. Native checkpoint-6600 actor tensors and predictions exactly matched the prior exported actor. A* grid fingerprint regression verified red/green; final review had no remaining findings. No full 1000-episode performance rerun.

2026-11-06 execution follow-up: stopped ongoing MARLlib training on request (last logged iteration 10154; latest saved checkpoint 9900; evaluation remains on 6600). Audited runs without deleting files; see docs/runs-cleanup-2026-11-06.md. Full-budget Maze preflight exposed the old APF clear_disk:false mapping omission. Maze APF now uses clear_radius:0; only APF validation accepts zero. Regression suite: 272 tests, OK with 12 skipped; focused Python 3.8 suite: 25 tests passed. Independent review found no remaining issue in this fix.
