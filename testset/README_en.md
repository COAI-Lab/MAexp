# Test Sets

English | [简体中文](README.md)

A fixed test set specifies the map and initial robot states for each evaluation episode. The `seen` split uses training maps, and `unseen` measures performance on new maps. Prepare the maps and NPZ files separately.

## Existing Test Sets

All of these sets use three robots.

| File | Maps | Episodes |
| --- | --- | ---: |
| `maze_seen.npz` | map0–69 | 1000 |
| `maze_unseen.npz` | map70–79 | 1000 |
| `random_seen.npz` | map0–69 excluding map24 (69 maps) | 1000 |
| `random_unseen.npz` | map71–80 | 1000 |
| `room_unseen.npz` | 500 maps, 4 episodes each | 2000 |
| `dungeon_unseen.npz` | 2000 maps, 1 episode each | 2000 |
| `indoor_unseen.npz` | 72 maps, 27–28 episodes each | 2000 |
| `outdoor_unseen.npz` | 34 maps, 14–15 episodes each | 500 |

## Generate and Verify

After [setting up the environment](../README.md#environment-setup), run the [generator](generate_testset.py) from the repository root. Each map needs `<map_name>_freespace.npy`, `<map_name>_obstacles.npy`, and `<map_name>_boundary.npy` under `map/<scene>/<seen|unseen>/`.

```bash
"$PYTHON" testset/generate_testset.py \
  --scene maze --map-names map70 map71 --episodes 100 \
  --output testset/maze_unseen_custom.npz
```

The generator reads `configs/evaluation/<scene>/voronoi.yaml` by default and uses all complete maps in the configured split. The provided templates select `unseen`. Use `--config`, `--map-root`, `--map-split`, or `--map-names` to override the defaults. `--seed` defaults to `4`, and `--output` defaults to `testset/<scene>_<split>.npz`. Each selected map needs at least one episode, and counts differ by at most one. Relative command-line paths start at the current directory, and paths within YAML start at the directory containing the YAML file.

The generator samples and verifies the initial states on the CPU, using `agents.count` for the robot count. The existing learned models and RL interface require three robots. The generator writes the NPZ and its matching JSON after verification and preserves existing outputs. The JSON records map order, episode seeds, settings, file hashes, and verification results. Keep it to verify the set again. Reuse any config, map root, or split overrides you used for generation.

```bash
"$PYTHON" testset/generate_testset.py \
  --scene maze --output testset/maze_unseen_custom.npz --verify-only
```

## Use a Test Set for Evaluation

The NPZ contains `text_set` (`float32 (N, A, 4)`, with `[x, y, velocity, theta]` per robot and headings in radians), `test_id` (`int64 (N,)`, the zero-based map index), and the ordered string array `map_names`. The evaluator reads the NPZ directly. The generator uses the JSON for verification.

In `configs/evaluation/maze/voronoi.yaml`, keep `experiment.mode: evaluate` and set `environment.map_split` to the split used during generation. Update the fields below, keeping the map order from the NPZ. Set `max_episodes` to `null` to run all episodes from `start_index` onward.

```yaml
evaluation:
  testset: ../../../testset/maze_unseen_custom.npz
  map_names: [map70, map71]
  start_index: 0
  max_episodes: null
```
