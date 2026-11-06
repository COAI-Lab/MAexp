# P3: Global-grid collection through the shared batch runner

Approved scope: one map source per YAML; collection/evaluation selected by optional blocks; Voronoi/APF/RRT reuse the native simulation. No raw point clouds, agent-centering, resizing, videos, training backend or mixed-source scheduler.

Implementation is inline in the existing workspace: platform_next is untracked and cannot be transferred through a git worktree; git metadata is read-only. Preserve unrelated changes; do not commit.

- [x] Add failing tests for block dispatch/validation and native collection, real time alignment, hand-computed Return, spatial fidelity and behavior preservation.
- [x] Extend strict YAML validation; extract the existing evaluation loop into a shared batch runner and retain run_evaluation compatibility.
- [x] Add an optional collector to the native simulation. Maintain independent observation-only grids with the same sharing rules; persist full-resolution uint8 occupancy plus current dynamic masks, states, communication, targets, controls and interval outcomes. Store truth separately once per map.
- [x] Add compressed NPZ loading and A+1-panel previews generated from saved samples. Preserve x/y world-grid axes, unknown cells, sparse truth, physical units and sample provenance.
- [x] Run focused and existing suites on supported Python environments; compare collection on/off trajectories/rewards; check filtering, terminal/truncated intervals, reset isolation and failure progress.
- [x] Collect Voronoi data on five maps each of Maze, Random3, Indoor and Outdoor (four separate YAMLs, 1000 max physical steps, interval 20). Retain inspection samples with min coverage 0; production default remains .55. Preview 3 agent inputs and GT per map; produce scene contact sheets and a machine-readable report.
- [x] Review implementation, artifacts and source hashes; update platform.md with actual behavior and validation evidence.

Rulings: collection on a simulate YAML activates batch collection without a new collect mode. evaluation without an explicit mode infers evaluate. Explicit simulate+evaluation remains invalid. Both blocks, evaluate+collection and non-goal policies in collection are rejected. Fixed poses remain usable on one map only; multi-map collection requires random initialization. Intervals use the final valid exploration goal at the sampled observation, actual subsequent rewards and real next sample/terminal states; rejected targets never become imitation labels. End-of-run time limits are truncations, with finite-horizon Return and no bootstrap.

Format: input[A,X,Y] uint8 {0:unknown,1:free,2:obstacle}; dynamic[A,X,Y] bool; vehicle positions are separate states, not burned into occupancy. GT[X,Y] shares the configured workspace and is independent of policy inputs. Full map geometry outside the workspace is an error, not silently clipped. Network-specific channels/crops/normalization belong in future adapters; this is not a directly compatible TaskExp tensor export.

Completion evidence: runs/collection_validation/report.json and verification.json; 20/20 cases, 915 samples, 2521 targets, no collisions, 5,880,907 compressed dataset bytes. Independent reviewer found no Critical/Important issues; all reported test gaps now have focused regressions. Optional video tests skip because FFmpeg/ffprobe are absent. A preview-layout-only change is tracked separately from execution source hashes.
