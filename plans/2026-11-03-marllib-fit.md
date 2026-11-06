# Native MARLlib fit integration

Implement the user's requested new-platform training path through the installed
`marl.algos.vda2c(...).fit(env, model, ...)` API, keeping the native VDA2C policy,
postprocessing, loss and optimizer. Existing experiment configurations remain usable.

Required new configuration: learner GPU=1, four workers at 0.25 GPU each,
batch_episode=2, local_steps=20, global_steps=30 (600 physical steps), lr=0.0001,
entropy_coeff=0.001, and the existing epoch-40 actor initialization.

## Implementation

- [x] Add failing tests for accepting the native 60-step batch despite 80-step
  sampling rounds; exercise the real fit-to-Tune configuration path at the
  external scheduler boundary; reject overlapping learner/worker GPU assignments.
- [x] Add an explicit marllib backend, its environment/model integration, native
  fit runner and GPU allocation audit. Keep the current platform backend as the
  default for existing configs. Do not modify installed Ray/MARLlib packages.
- [x] Add a fresh-run YAML and executable launch_marllib_vda2c.sh with --check,
  timestamped output and saved configuration. Document Tune checkpoint behavior.
- [x] Verify focused config/environment/backend tests, the new launcher and a
  bounded native fit smoke run where runtime resources permit. Review the change.

## Constraints and checks

The whole platform is currently untracked and the user requested edits here;
work in this directory without moving unrelated changes or creating a worktree.
No full training run, installation, package mutation or git commit is requested.
The native API owns rollout rounding and Tune output. Preserve worker-specific
seeds even though MARLlib's registry wrapper drops RLlib's EnvContext.
Reject resume for the new fresh-run entry rather than silently reinitializing.
Verify placement bundles and record actual Ray GPU IDs; CUDA verification is
conditional on driver availability (nvidia-smi currently cannot access a driver).

## Verification and review

- New config/allocation tests first failed on missing native backend and audit.
- 26 focused regression tests passed; the opt-in smoke was skipped in that run.
- The opt-in real native fit CPU smoke passed separately: one training iteration,
  60 environment decisions, mean episode length 30, and a saved Tune checkpoint.
  Ray sockets required the approved execution outside the filesystem/network sandbox.
- Shell syntax and launcher --check passed without starting training.
- Independent review found learner allocation auditing depended on evaluation
  creating a local environment. Added a failing model-only audit test, moved
  auditing into model initialization, and verified it passes. Also covered
  integer/float Ray GPU ID equivalence so overlap checks cannot be bypassed.
- Legacy platform checkpoint contract hashes remain unchanged by added defaults.
- Actual dual-GPU CUDA training was not run. Native placement-group resources
  and the runtime audit are covered; production records actual assignments in
  gpu_assignment.json.
