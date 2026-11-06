# ViT cross-attention Maze inference and evaluation

User approved the in-chat migration design and requested implementation followed by a detached evaluation of `testset/Final_testdata_mazes_test.pt`.

**Goal:** run the supplied VDA2C/RLlib Maze actor through the existing platform policy, DWA, simulation and evaluation interfaces.

**Architecture:** native PyTorch actor in `models/vit_crossatt.py`; checkpoint extraction in `models/checkpoint.py`; observation/action adapter in `policies/preprocessors/vit_crossatt.py`; policy scheduling in `policies/learned/vit_crossatt.py`. Only factory/config registration and vehicle-spec forwarding touch the existing execution boundary.

**Constraints:** Python >=3.8; NumPy-only simulation remains available without torch; preserve all original sources/checkpoints/maps and existing planning policies. No Ray trainer or runtime imports from the legacy tree. New YAML uses the `vit_crossatt` architecture name. Keep individual histories; crop/normalize only at the network boundary. First validation uses legacy sensor and no A*. Checkpoints are not silently partially loaded.

**Execution ruling:** implement in the existing user-authorized platform directory. The whole platform is untracked and `.git` is read-only, so worktree creation/commits would not preserve the current working state. No git changes or destructive migration. The approved design is the specification; this file records implementation and evidence without another approval round.

## Tasks

- [x] 1. Pin checkpoint/model/input/action compatibility with failing tests.
  - Real checkpoint extraction must isolate `shared_policy` weights without rebuilding RLlib policy classes.
  - Actor keys/shapes must match completely; known critic/mixer keys are identified separately.
  - Verify original network layers/forward on identical images and neighbors, including region masking.
  - Pin legacy 124-cell local crop -> 128 image, normalization, 0.5 history, 0.8 self/0.5 neighbor body markers, and rear-axle goal translation.
- [x] 2. Implement native actor, loader and optional dependency boundary.
  - Preserve parameter names and custom attention operations, use eval/no-grad.
  - Missing actor keys, unexpected keys, wrong shapes and invalid device fail clearly.
  - Cache immutable loaded inference model for sequential evaluation episodes.
- [x] 3. Implement learned preprocessor and policy; register configuration.
  - Reuse individual `PointCloudGridPreprocessor` history and `Vehicle` geometry.
  - Never merge own maps; communicate only allowed neighbors. No GT dependency.
  - Fixed 20-step model decisions; preserve current goals between model decisions; reset clears episode history.
  - Region argmax + Gaussian mean, RLlib-compatible clipping, decode to world goals.
  - Validate Maze profile, checkpoint paths, shape/scale and device before output is created.
- [x] 4. Run tests and actual Maze episodes.
  - Python3.13 base path remains torch-optional; Python3.8 environment exercises PyTorch1.9 actor.
  - Run map70/map71 up to1000 steps using the same model/parameters, save PNG samples and final coverage/collisions.
  - Run actual .pt startup probes and initial-state checks across all testset cases.
  - Request focused independent review; fix actionable issues before launching final evaluation.
- [x] 5. Document and launch fixed-testset evaluation.
  - One persistent Maze YAML using supplied checkpoint, full requested .pt, map70..79 in original order, deterministic actions, no A*, 1000 physical steps maximum.
  - Evaluation headless; retain ordinary per-episode logs/config/metadata and batch progress.
  - Record command, PID, config/checkpoint/testset hashes and log path. Confirm startup, then leave it running.

## Review focus

- Local crop uses rear axle; own position marker uses sensor/vehicle center. Decode preserves original 125m action scale despite 124-cell input crop.
- Neighbor patch encoding must use exactly the loaded actor patch weights, not an independently initialized encoder.
- Original full checkpoints contain serialized training classes after weights; extraction must not execute these classes.
- Disconnected communication must not expose another agent's current image or state/body to the actor.
- Runtime errors must not silently become zero goals, partial weights or a traditional-planner fallback.

## Progress and evidence

Tasks1–4 complete. Real checkpoint:188 weights,120 actor +68 training; exact local crop/logit/action parity under PyTorch1.9 and2.9. Python3.8 and3.13 each166 tests (162 pass,4 optional FFmpeg skips). map70/index2 and map71/index8 each1000 physical steps, no collisions, coverage91.9849%/83.8545%,51 PNG frames each. All1000 testset initial states validated; first2 real .pt cases passed through shared evaluation runner. Independent read-only review found no blockers and separately verified partial communication isolation and torch-free planning imports. Sources/maps/checkpoint hashes verified. Evidence: runs/learned_maze_validation/verification.json. Persistent config and documentation ready; detached evaluation launched and first episode completed.

Task5 complete: detached PID 2796468, batch /mnt/shaohao_zhu_nas_Bzone/code/MAexp/platform_next/runs/vit_crossatt_maze_testset/eval_20261018T191047Z_f7014075, log /mnt/shaohao_zhu_nas_Bzone/code/MAexp/platform_next/runs/vit_crossatt_maze_testset/launch_20261018T191034Z.log. First complete episode: 1000 physical steps. Startup summary: 1/1000 completed, 0 failed. Source/checkpoint checksums match; leave evaluation running.

Follow-up: user required basic settings from yaml/maze.yaml and explicitly killed the old evaluation. PID2796468 stopped after10 cases; old results retained and marked superseded. Persistent YAML now uses600 physical steps (30x20), DWA8m/s/3 predicted steps/3m influence/weight100/zero extra margin, actorCUDA. Hardware validation outside sandbox: NVIDIA L20/PyTorch1.9; full probe reached95.0790% at423 steps without collisions. Restarted full1000 cases as PID2803158; startup verified, zero failures. See maze_parameter_alignment.json and new launch manifest. No platform implementation changes in this follow-up.
