# Maze accepted-episode collection implementation plan

Goal: run Voronoi on map0..map69 until 1000 episodes with final coverage strictly above 92% and published training samples are collected. Save one final global exploration PNG per attempt. Existing data stays unchanged.

Architecture: add optional collection.target_saved_episodes to the existing sequential batch runner. When set, cycle maps with a fresh seed per attempt and count episodes with published samples; retain fixed episodes_per_map behavior otherwise. Reuse the renderer with save_on_reset=false and save_every_n_steps greater than max_steps. Use nextafter(0.92,+inf) for the existing inclusive coverage threshold, preserving its behavior for other configurations.

- [x] Add failing tests for target validation, rejected/empty/failed attempts, map cycling, unique seeds, final metadata counts and final-only rendering.
- [x] Implement target scheduling and accepted-episode progress; preserve existing fixed collection/evaluation paths.
- [x] Create maze0..69 Voronoi config with random starts, 1000 accepted episodes, 5000-step limit, strict >92% sample gate and final-only PNGs.
- [x] Run collection tests and full suite, independently review changes, validate all 70 maps.
- [x] Launch detached process with log/PID/status artifacts and verify real progress; report actual current counts and output locations.

Constraints: no changes to existing runs, no extra dependencies, three agents, raycast sensing and DWA parameters inherited from voronoi_maze_collect.yaml. No upper limit on attempted episodes. Target counts include only completed episodes with coverage above the gate and at least one saved sample. No automatic resume added; interruption retains finished artifacts.

Ruling: production max_steps raised to 5000 after map0 seed4 reached only 87.08% at 1000 steps without collisions; termination_coverage stays .95. This avoids discarding potentially qualifying longer explorations.

Validation: 202 unittest tests passed. Independent review ran a two-episode target batch, loaded six samples successfully, and found no blockers. map0/seed4 smoke at 1000 steps: coverage 0.8708031599736669, zero retained samples, one terminal PNG. Detached production launcher PID 1179888; output runs/voronoi_maze_0_69_1000_accepted/collect_20261029T113047Z_a07921c3. Sandbox subprocess did not survive, so production was launched outside sandbox with explicit runtime approval. Existing datasets untouched.

User update: stopped production PID 1179888 after verifying its command, deleted only runs/voronoi_maze_0_69_1000_accepted, and changed the configuration output_dir to /mnt/shaohao_zhu_nas_Bzone/code/MAexp/pretrain_data. Collection remains paused; no replacement process started.
