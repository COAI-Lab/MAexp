# Compact evaluation and Random learned policy

Approved scope: compact evaluation outputs, preserve evaluation metrics and
standalone/collection behavior, then launch checkpoint_random on the fixed
Random testset with yaml/random.yaml parameters and PNG/video every 5 steps.

1. Establish existing evaluation/collection baseline; add layout, metric parity,
   provenance and optional step log regression coverage.
2. Reuse the physical loop and live metric reducer; batch owns configuration,
   metadata and summaries. Evaluation writes media only under
   visualizations/episode_<index>_map<name>/, and optional step_logs/.
3. Reuse the existing ViT actor/preprocessor for the compatible Random3 profile;
   validate checkpoint scene, add one Random YAML, check reference parameters.
4. Run regressions, actual CUDA/video probe, validate all fixed initial poses,
   review changes, then launch the complete testset and confirm startup.

Preservation: standalone run_simulation and collection layouts stay compatible;
historical _episode_summary remains readable. Existing Maze process/results stay
untouched. No changes to environment dynamics, DWA scoring, reward or actor math.

Decisions: user selected every 5 physical steps per image. Random test maps are
map71..map80, as listed in the reference YAML's test split; the active map list
there is the training split. 30 decisions x 30 steps = 900 physical steps.
The repository's platform_next files are untracked; work stays in the explicitly
authorized shared directory without commits or moving ongoing experiments.

Progress:
- Baseline: 53 evaluation/config/simulation/collection tests passed before edits.
- Compact regression: new assertions failed on old layout; 36 evaluation/config/
  collection tests now pass. Exact metrics and optional log contents match native
  standalone runs. Flat image folders and consolidated map/source hashes checked.
- Random profile tests failed on missing support/config before implementation.
- Shared-loop option returns metrics/metadata in memory; historical reader kept.
- Random actor: 11 learned-policy tests pass, including actual Random weights,
  finite inference, exact shape reuse and mismatched scene rejection.
- Additional provenance regression: a changed map hash now fails that episode
  instead of silently replacing provenance for earlier episodes (RED -> GREEN).
- All 1000 Random initial states across 10 maps pass existing spawn/clearance
  validation. All YAML basic field mappings asserted in parameter_alignment.json.
- Actual CUDA/video probe completed 900 steps: coverage 87.8381%, collision flags
  [false,false,true], 181 PNG/decoded MP4 frames at 10fps. Actor cadence verified
  every30 steps; observed speeds <=6m/s. Source hashes match final implementation.
- Fresh read-only review by review_compact_random: no important/blocking findings.
- Final Python3.13 gate: 173/173 pass, including FFmpeg/ffprobe integrations.
- Python3.8 final gate also173/173 passed. User then requested collision tuning
  before launch; see random_dwa_collision.md for the full comparison and final
  selected5-step horizon. Both final suites173/173, CUDA/video and10-map sampling
  pass with5. Detached1000-case evaluation launchedPID2952963; startup check27
  completed,0 failures, no observed collisions. Output:
  runs/vit_crossatt_random3_testset/eval_20261019T033323Z_9fdccd32.
