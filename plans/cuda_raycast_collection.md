# CUDA raycast collection plan

User requirements: align local_step=20, max_global_step=30 (600 physical steps). Accelerate environment point-cloud calculations only; preserve raycast_2d sensing. Leave DWA and Voronoi on CPU. Continue map0..69 collection until 1000 accepted >92% episodes, one terminal PNG per attempt. Retain earlier data separately.

Implementation: optional runtime.simulation_device=cuda selects a batched raycast CUDA kernel plus map/vehicle collision kernels. Keep static point clouds/grid on device; transfer current poses and return NumPy observation masks. Preserve first-hit, dynamic occlusion, closed-edge/corner rules and both map_points/ray_cells formats. Use installed PyTorch CUDA tensors and nvcc to compile a small C ABI library cached under /tmp, no added Python dependency. CPU stays the reference and default. CUDA failure must stop before entering the target retry loop. Include kernel source in provenance/package data.

- [x] Test CPU/GPU sensor equivalence (sparse maps, walls, corners, grid edges, outside center, dynamic bodies, ray_cells) and collision flags, multiple agents and resets.
- [x] Implement CUDA backend, factory and environment wiring; keep CPU physics and planners unchanged.
- [x] Update 600-step YAML and terminal-frame cadence; retain replan/sample interval20. Document device/toolchain requirements and actual scope.
- [x] Run real L20 GPU tests, CPU suite, environment benchmark and complete collection smoke. Review before launching.
- [x] Launch fresh detached batch in pretrain_data, preserve old 30 accepted episodes /2604 samples, verify CUDA log and output progress.

Current state: old PID1213548 stopped; old summary marked stopped, files retained. NVIDIA L20 GPU0 is available. No DWA modifications made.

Verified: 209 tests passed on the L20 host, including CPU/GPU equivalence and final sample/PNG checks; independent review passed. Later user request changed only collection DWA speed_limit to 8.0, matching vehicle max_speed; 19 focused tests and resolved-config motion checks passed.

Launched 2026-10-29 15:48:35 UTC: PID1244269, batch collect_20261029T154836Z_b5f40801 under pretrain_data (symlink target exploration_data). Confirmed CUDA startup and completed first 600-step episode with terminal PNG. map0 coverage87.13% correctly rejected; target collection continues. No existing batch was deleted by this launch.

User update: stopped PID1244269 on 2026-10-29 15:52:39 UTC; retained 13 accepted episodes /317 samples from18 completed attempts, plus interrupted files. New collection config uses replan_interval=15, sample_every_n_steps=15 and max_steps=600 (40×15); CUDA and8.0 m/s retained. Launcher preflight updated to the new intervals. Not restarted.
