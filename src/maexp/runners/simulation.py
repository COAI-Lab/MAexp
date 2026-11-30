"""A reproducible single-environment simulation run."""

from datetime import datetime, timezone
from dataclasses import replace
from contextlib import nullcontext
import hashlib
from importlib import metadata as package_metadata
import json
from pathlib import Path
import platform
import uuid

import numpy as np
import yaml

from maexp import __version__
from maexp.envs.maps import PointCloudMap
from maexp.envs.exploration import ExplorationEnv
from maexp.local_planners.factory import build_local_planner
from maexp.policies.factory import build_policy
from maexp.policies.base import PolicyDecision


class _EpisodeMetrics:
    """Reduce the same metrics from live scenes or persisted step records."""
    def __init__(self, agent_count):
        self.rewards = np.zeros(agent_count, dtype=np.float64)
        self.path_lengths = np.zeros(agent_count, dtype=np.float64)
        self.previous = None
        self.initial_states = None
        self.first_85 = self.first_95 = None

    def update(self, states, rewards, step, coverage):
        states = np.asarray(states, dtype=np.float64)
        positions = states[:, :2]
        if self.previous is not None:
            self.path_lengths += np.linalg.norm(positions - self.previous, axis=1)
            self.rewards += np.asarray(rewards, dtype=np.float64)
        else:
            self.initial_states = states.tolist()
        self.previous = positions.copy()
        if self.first_85 is None and coverage > .85:
            self.first_85 = step
        if self.first_95 is None and coverage > .95:
            self.first_95 = step

    def summary(self):
        return dict(reward_totals=self.rewards.tolist(), total_reward=float(self.rewards.sum()),
                    path_length_per_agent=self.path_lengths.tolist(),
                    path_length_reference='vehicle state x/y (rear axle)',
                    first_step_over_85=self.first_85, first_step_over_95=self.first_95,
                    success_95=self.first_95 is not None)


def _plan_decision(policy, observation, global_planner=None, retry_limit=4):
    """Coordinate bounded replanning; destination history stays in the policy."""
    decision = policy.act(observation)
    if global_planner is None:
        return decision, None
    rejections = []
    for retry in range(retry_limit + 1):
        navigation = global_planner.plan(observation, decision)
        rejected = policy.report_navigation_result(
            observation, decision, [agent['status'] for agent in navigation.diagnostics])
        if not rejected:
            break
        rejections.extend(rejected)
        if retry == retry_limit:
            # Keep successful agents' plans, and brake failed agents until the
            # next physical observation. Even the final failure is remembered.
            valid = decision.valid.copy()
            valid[[entry['agent_id'] for entry in rejected]] = False
            decision = PolicyDecision(decision.kind, decision.values, valid, decision.revision, decision.diagnostics)
            break
        decision = policy.act(observation)
    if rejections:
        diagnostics = dict(decision.diagnostics, goal_rejections=rejections, navigation_retries=retry,
                           goal_retry_exhausted=bool(rejected))
        decision = PolicyDecision(decision.kind, decision.values, decision.valid, decision.revision, diagnostics)
    return decision, navigation


def _record(scene, decision, observation_step, controls=None, planner_diagnostics=None, navigation=None):
    policy = {'kind': decision.kind, 'revision': decision.revision, 'observation_step': observation_step,
              'valid': decision.valid.tolist(), 'diagnostics': decision.diagnostics}
    if decision.kind == 'goals':
        policy['goals'] = [goal.tolist() if enabled else None for goal, enabled in zip(decision.values, decision.valid)]
    record = {"event": "reset" if scene.step == 0 else "step", "episode": scene.episode,
            "step": scene.step, "elapsed": scene.elapsed, "coverage": scene.coverage,
            "states": scene.states.tolist(), "collisions": scene.collisions.tolist(),
            "rewards": scene.rewards.tolist(), "controls": None if controls is None else controls.tolist(),
            "terminated": scene.terminated, "termination_reason": scene.termination_reason,
            'policy': policy, 'local_planner': planner_diagnostics}
    if navigation is not None:
        record['global_planner'] = {'name': 'astar', 'observation_step': observation_step,
                                    'agents': navigation.diagnostics}
    return record


def _with_decision(scene, decision, navigation=None):
    goals = None
    if decision.kind == 'goals':
        goals = decision.values.copy()
        goals[~decision.valid] = np.nan  # Renderer-only sentinel; JSON uses null above.
        goals.setflags(write=False)
    waypoints = None
    if navigation is not None:
        waypoints = navigation.decision.values.copy()
        waypoints[~navigation.decision.valid] = np.nan
        waypoints.setflags(write=False)
    return replace(scene, goals=goals, decision_step=decision.revision,
                   global_paths=() if navigation is None else navigation.paths, waypoints=waypoints)


def runtime_provenance():
    """Capture the implementation used by a run or batch, once at startup."""
    package = Path(__file__).resolve().parents[1]
    return {"package_version": __version__, "python": platform.python_version(),
            "numpy": np.__version__, "pyyaml": yaml.__version__,
            "matplotlib": package_metadata.version("matplotlib"),
            "package_source_sha256": {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in sorted(package.rglob("*")) if path.suffix in ('.py','.cu')}}


def _navigation_grid(config, map_data):
    """Resolve the same A* grid for execution and evaluation provenance."""
    if config['policy']['name'] != 'vit_crossatt':
        return config['policy']['preprocessor'], None
    bounds = np.asarray(map_data.bounds)
    origin = bounds[[0, 2]]
    size = bounds[[1, 3]] - origin
    grid = {'origin': origin.tolist(),
            'shape': np.maximum(1, np.ceil(size/map_data.resolution-1.e-5).astype(int)).tolist(),
            'resolution': map_data.resolution, 'sharing': 'none'}
    return grid, bounds


def run_simulation(config, collection=None, evaluation=None):
    """Run one physical loop; batch modes return metrics through result."""
    if collection is not None and evaluation is not None:
        raise ValueError('collection and evaluation are mutually exclusive')
    settings = config["environment"]
    map_data = PointCloudMap.load(settings["map_root"], settings["scene"], settings["map_name"], settings["map_resolution"],
                                  split=settings.get('map_split'))
    environment = ExplorationEnv(map_data, config)
    if config['runtime']['simulation_device'] == 'cuda':
        print('Environment CUDA: {} | raycast + point-cloud visibility + collisions | planners: CPU'.format(
            environment.sensor.device_name), flush=True)
    observation = environment.reset()
    policy = build_policy(config['policy'], config['agents']['count'], config['experiment']['seed'],
                          vehicle_spec=environment.spec,
                          map_geometry={'bounds': map_data.bounds, 'resolution': map_data.resolution})
    policy.reset()
    if hasattr(policy, 'provenance'):
        print('Policy model: checkpoint={} training_scene={} runtime_scene={}'.format(
            policy.provenance['checkpoint_path'], policy.provenance.get('training_scene', 'unknown'),
            settings['scene']), flush=True)
    agents = config['agents']
    planner = build_local_planner(config['local_planner'], environment.spec, agents['count'], settings['dt'],
                                  agents['max_acceleration'], agents['max_steering_angle'],
                                  settings['collision_threshold'], settings['use_all_points_collision'])
    global_planner = None
    navigation_grid = None
    if config['global_planner']['name'] == 'astar':
        from maexp.global_planners.astar import AStarPlanner
        clearance = settings['collision_threshold']
        if settings['use_all_points_collision']:
            clearance += np.hypot(config['agents']['length'], config['agents']['width']/2)
        navigation_grid, bounds = _navigation_grid(config, map_data)
        global_planner = AStarPlanner(config['global_planner'], navigation_grid,
                                      config['agents']['count'], float(clearance),
                                      goal_radius=config['policy']['params']['reached_radius'],
                                      waypoint_tolerance=min(config['policy']['params']['reached_radius'],
                                                             navigation_grid['resolution']/4),
                                      map_bounds=bounds)
    decision, navigation = _plan_decision(policy, observation, global_planner)
    renderer = None
    if config["visualization"]["enabled"]:
        from maexp.visualization.global_map import GlobalRenderer
        renderer = GlobalRenderer(config["visualization"])
    video = config['visualization']['video']
    if video['enabled']:
        from maexp.visualization.video import check_video_encoder, export_video
        encoder = check_video_encoder(video['ffmpeg'])
    # Initialization succeeds before a run directory is created.
    name = "run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    directory = Path(config["experiment"]["output_dir"])
    if collection is None and evaluation is None:
        directory = directory / name
    if evaluation is None:
        directory.mkdir(parents=True, exist_ok=False)
    if collection is None and evaluation is None:
        (directory / "config.original.yaml").write_text(config.original_text, encoding="utf-8")
        (directory / "config.resolved.yaml").write_text(yaml.safe_dump(dict(config), sort_keys=False), encoding="utf-8")
    provenance = evaluation['provenance'] if evaluation is not None else runtime_provenance()
    metadata = dict(provenance, **{"name": config["experiment"]["name"], "mode": "simulate",
                "seed": config["experiment"]["seed"], "source_config": str(config.source),
                "map_name": map_data.name,
                "scene": settings['scene'], "map_normalization": map_data.normalization,
                "coverage_metric": "fraction of original normalized freespace samples observed",
                "map_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in map_data.files}})
    collector = None
    if hasattr(policy, 'provenance'):
        metadata['policy_model'] = policy.provenance
    if hasattr(policy, 'input_provenance'):
        metadata['policy_input'] = policy.input_provenance
    if navigation_grid is not None:
        metadata['navigation_grid'] = {key: navigation_grid[key] for key in ('origin', 'shape', 'resolution', 'sharing')}
    if collection is not None:
        from maexp.data.collection import EpisodeCollector
        collection['provenance'] = {key: metadata[key] for key in
                                    ('package_version', 'python', 'numpy', 'pyyaml', 'matplotlib', 'package_source_sha256')}
        collector = EpisodeCollector(config, directory, map_data, collection)
    elif evaluation is None:
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    else:
        evaluation['result']['metadata'] = {key: metadata[key] for key in
                                           ('scene', 'map_normalization', 'map_sha256', 'policy_model', 'policy_input', 'navigation_grid')
                                           if key in metadata}
    metrics = _EpisodeMetrics(config['agents']['count']) if collector is not None or evaluation is not None else None
    visualization_directory = (Path(collection['batch_directory']) / 'visualizations' / directory.name
                               if collector is not None else directory)
    if evaluation is not None:
        visualization_directory = directory / 'visualizations' / evaluation['episode_name']
        frame_directory = visualization_directory
        step_path = (directory / 'step_logs' / (evaluation['episode_name'] + '.jsonl')
                     if evaluation['save_step_logs'] else None)
        if step_path is not None:
            step_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        frame_directory = visualization_directory / "frames/worker_000/env_000/episode_000000"
        step_path = None if collector is not None else directory / 'steps.jsonl'

    def save_frame(scene):
        renderer.render(scene, frame_directory / "step_{:06d}.png".format(scene.step))

    with (nullcontext(None) if step_path is None else step_path.open("w", encoding="utf-8")) as log:
        scene = _with_decision(environment.snapshot(), decision, navigation)
        if log is not None:
            log.write(json.dumps(_record(scene, decision, observation['step'], navigation=navigation), allow_nan=False) + "\n")
        if metrics is not None:
            metrics.update(scene.states, scene.rewards, scene.step, scene.coverage)
        if renderer is not None and config["visualization"]["save_on_reset"]:
            save_frame(scene)
        while not environment.terminated:
            input_step = observation['step']
            diagnostics = None
            if decision.kind == 'controls':
                controls = decision.values
            else:
                if navigation is None:
                    controls, diagnostics = planner.plan(observation, decision)
                else:
                    controls, diagnostics = planner.plan(observation, navigation.decision)
            if collector is not None:
                collector.before_step(observation, decision, navigation, controls)
            observation, rewards, terminated = environment.step(controls)
            if collector is not None:
                collector.after_step(observation, rewards, terminated, environment.termination_reason)
            scene = _with_decision(environment.snapshot(), decision, navigation)
            if log is not None:
                log.write(json.dumps(_record(scene, decision, input_step, controls, diagnostics, navigation), allow_nan=False) + "\n")
            if metrics is not None:
                metrics.update(scene.states, scene.rewards, scene.step, scene.coverage)
            if renderer is not None and (scene.step % config["visualization"]["save_every_n_steps"] == 0 or scene.terminated):
                save_frame(scene)
            if not environment.terminated:
                decision, navigation = _plan_decision(policy, observation, global_planner)
    summary = {"run_dir": str(directory), "physical_steps": scene.step, "coverage": scene.coverage,
               "termination_reason": scene.termination_reason, "collisions": scene.collisions.tolist(),
               "frames": len(list(frame_directory.glob("*.png")))}
    if collector is not None:
        summary['collection'] = collector.finish(scene.coverage)
    if metrics is not None:
        summary.update(metrics.summary())
    if video['enabled']:
        output = export_video(frame_directory, visualization_directory / 'exploration.mp4', video['fps'], encoder)
        summary.update(video=str(output), video_fps=video['fps'])
    if evaluation is not None:
        summary.pop('run_dir')
        if 'video' in summary:
            summary['video'] = str(output.relative_to(directory))
        evaluation['result'].update(summary=summary, initial_states=metrics.initial_states,
                                    visualization_dir=str(visualization_directory.relative_to(directory))
                                    if visualization_directory.exists() else None,
                                    step_log=str(step_path.relative_to(directory)) if step_path is not None else None)
    elif collector is None:
        (directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        collection['result'].update(summary=summary, initial_states=metrics.initial_states)
    return directory
