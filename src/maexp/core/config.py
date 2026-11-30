"""One configuration file, with explicit defaults and startup validation."""

from copy import deepcopy
from pathlib import Path
import math

import yaml


class ConfigError(ValueError):
    """An experiment cannot start with the supplied configuration."""


class ExperimentConfig(dict):
    def __init__(self, values, source, original_text):
        super().__init__(values)
        self.source = source
        self.original_text = original_text


class _UniqueLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader, node):
    values = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str):
            raise ConfigError("YAML field names must be strings")
        if key in values:
            raise ConfigError("Duplicate YAML key: {}".format(key))
        values[key] = loader.construct_object(value_node)
    return values


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)

DEFAULTS = {
    "schema_version": 1,
    "experiment": {"mode": "simulate", "name": "maze_debug", "seed": 4, "output_dir": "../runs/maze_debug"},
    "environment": {
        "scene": "maze", "map_root": None, "map_split": None, "map_name": None, "map_resolution": 1.0,
        "dt": 0.1, "max_steps": 60, "collision_threshold": 0.75,
        "use_all_points_collision": False, "communication_range": 800.0, "termination_coverage": 0.95,
        "reward": {"new_area_weight": 0.3, "overlap_weight": 0.01, "time_weight": 1.0,
                   "normalization_area": 60.0, "completion_bonus": 100.0, "failure_penalty": 200.0},
    },
    "agents": {
        "count": 3, "model": "vehicle", "initial_states": None,
        "length": 1.5, "width": 1.0, "wheelbase": 1.0, "geometry_resolution": 5,
        "max_speed": 8.0, "max_acceleration": 2.0, "max_steering_angle": math.pi / 3,
        "lidar_range": 10.0, "occlusion_cosine": 0.989,
        "sensor": {"name": "legacy"},
    },
    "policy": {"name": "scripted", "controls": [[0.5, 0.0]]},
    "local_planner": {"name": "none"},
    "global_planner": {"name": "none"},
    "runtime": {"simulation_device": "cpu"},
    "visualization": {
        "enabled": True, "backend": "matplotlib", "view": "global",
        "save_on_reset": True, "save_every_n_steps": 1, "show_ground_truth": False,
        "show_trajectories": True, "show_goals": True, "dpi": 120, "width": 9.0, "height": 8.0,
        "video": {"enabled": False, "fps": 10.0, "ffmpeg": "ffmpeg", "open_on_finish": "ask"},
    },
}

VORONOI_DEFAULTS = {
    'name': 'voronoi',
    'preprocessor': {'name': 'pointcloud_grid', 'origin': [0., 0.], 'shape': [125, 125],
                     'resolution': 1., 'sharing': 'connected'},
    'params': {'replan_interval': 20, 'reached_radius': 1.5, 'clear_radius': 3.,
               'cluster_radius': 15., 'min_cluster_size': 5, 'utility_radius': 10., 'random_goal': True,
               'goal_rejection_steps': 200, 'async_replan': True},
}

APF_DEFAULTS = deepcopy(VORONOI_DEFAULTS)
APF_DEFAULTS['name'] = 'apf'
APF_DEFAULTS['params'].update(k_attract=1., k_agents=1., agent_influence_radius=10.,
                              num_iters=100, repeat_penalty=.5, max_clusters=16)

RRT_DEFAULTS = deepcopy(VORONOI_DEFAULTS)
RRT_DEFAULTS['name'] = 'rrt'
RRT_DEFAULTS['params'].update(expand_distance=5., max_iterations=400,
                              frontier_sample_probability=.2, max_candidates=32, min_cluster_size=1)

LEARNED_DEFAULTS = {
    'name': 'vit_crossatt',
    'model': {'checkpoint': None, 'device': 'cpu'},
    'preprocessor': {'name': 'vit_crossatt', 'origin': [0., 0.], 'shape': [125, 125],
                     'resolution': 1., 'sharing': 'none', 'fit_map': False},
    'params': {'replan_interval': 20, 'reached_radius': 1.5},
}

DWA_DEFAULTS = {
    'name': 'dwa',
    'params': {'acceleration_samples': 3, 'steering_samples': 25, 'prediction_steps': 3,
               'multi_para': 4., 'obstacle_weight': 100., 'recovery_speed': 0.,
               'recovery_distance': 2.},
}

ASTAR_DEFAULTS = {
    'name': 'astar',
    'params': {'allow_unknown': True, 'replan_interval': 20, 'lookahead_distance': 5.,
               'obstacle_inflation_radius': None, 'no_progress_steps': 0,
               'progress_min_distance': 2., 'allow_start_escape': False},
}

EVALUATION_DEFAULTS = {'testset': None, 'map_names': [], 'start_index': 0, 'max_episodes': None,
                       'save_step_logs': False}
COLLECTION_DEFAULTS = {'workers': 1, 'map_names': None, 'episodes_per_map': 1, 'sample_every_n_steps': 20,
                       'target_saved_episodes': None,
                       'gamma': .6, 'min_episode_coverage': .55, 'min_return': -100., 'preview_samples': 1}


def _component_defaults(supplied):
    if not isinstance(supplied, dict):
        raise ConfigError('configuration must be a mapping')
    defaults = deepcopy(DEFAULTS)
    experiment = supplied.get('experiment', {})
    if not isinstance(experiment, dict):
        raise ConfigError('experiment must be a mapping')
    if 'collection' in supplied and 'evaluation' in supplied:
        raise ConfigError('collection and evaluation are mutually exclusive')
    if 'evaluation' in supplied or experiment.get('mode') == 'evaluate':
        if experiment.get('mode', 'evaluate') != 'evaluate':
            raise ConfigError('evaluation conflicts with experiment.mode: simulate')
        defaults['experiment']['mode'] = 'evaluate'
        defaults['evaluation'] = deepcopy(EVALUATION_DEFAULTS)
    if 'collection' in supplied:
        if experiment.get('mode', 'simulate') != 'simulate':
            raise ConfigError('collection requires experiment.mode: simulate (or omit mode)')
        defaults['collection'] = deepcopy(COLLECTION_DEFAULTS)
    agents = supplied.get('agents', {})
    if not isinstance(agents, dict):
        raise ConfigError('agents must be a mapping')
    sensor = agents.get('sensor', {})
    if not isinstance(sensor, dict):
        raise ConfigError('agents.sensor must be a mapping')
    sensor_name = sensor.get('name', 'legacy')
    if not isinstance(sensor_name, str) or sensor_name not in ['legacy', 'raycast_2d']:
        raise ConfigError('agents.sensor.name supports legacy, raycast_2d')
    defaults['agents']['sensor'] = {'name': sensor_name}
    if sensor_name == 'raycast_2d':
        defaults['agents']['sensor']['num_beams'] = 360
        defaults['agents']['sensor']['free_space'] = 'map_points'
    for section, choices in [('policy', {'scripted': DEFAULTS['policy'], 'voronoi': VORONOI_DEFAULTS,
                                       'apf': APF_DEFAULTS, 'rrt': RRT_DEFAULTS, 'vit_crossatt': LEARNED_DEFAULTS}),
                             ('local_planner', {'none': DEFAULTS['local_planner'], 'dwa': DWA_DEFAULTS}),
                             ('global_planner', {'none': DEFAULTS['global_planner'], 'astar': ASTAR_DEFAULTS})]:
        component = supplied.get(section, {})
        if not isinstance(component, dict):
            raise ConfigError(section + ' must be a mapping')
        name = component.get('name', DEFAULTS[section]['name'])
        if not isinstance(name, str) or name not in choices:
            raise ConfigError(section + '.name supports ' + ', '.join(choices))
        defaults[section] = deepcopy(choices[name])
    if defaults['policy']['name'] in ('voronoi', 'apf', 'rrt') and 'evaluation' in defaults:
        defaults['policy']['params']['async_replan'] = False
    return defaults


def _merge(defaults, supplied, prefix=""):
    if not isinstance(supplied, dict):
        raise ConfigError("{} must be a mapping".format(prefix or "configuration"))
    result = deepcopy(defaults)
    for key, value in supplied.items():
        path = prefix + "." + key if prefix else key
        if key not in defaults:
            raise ConfigError("Unknown field: " + path)
        if isinstance(defaults[key], dict):
            result[key] = _merge(defaults[key], value, path)
        else:
            result[key] = value
    return result


def _number(value, path, minimum=0, integer=False, allow_zero=False):
    valid = type(value) is int if integer else type(value) in (int, float)
    if not valid or not math.isfinite(value) or (value < minimum if allow_zero else value <= minimum):
        raise ConfigError("{} must be a finite {} {} {}".format(path, "integer" if integer else "number", ">=" if allow_zero else ">", minimum))


def _validate(config):
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ConfigError("schema_version must be 1")
    if config["experiment"]["mode"] not in ('simulate', 'evaluate'):
        raise ConfigError("experiment.mode supports simulate, evaluate; use a collection block to collect data")
    if config['experiment']['mode'] == 'evaluate':
        evaluation = config['evaluation']
        if not isinstance(evaluation['testset'], str) or not evaluation['testset'].strip():
            raise ConfigError('evaluation.testset must be a nonempty path')
        names = evaluation['map_names']
        if not isinstance(names, list) or not names or any(
                not isinstance(name, str) or not name.strip() or Path(name).name != name or name in ('.', '..')
                for name in names):
            raise ConfigError('evaluation.map_names must be a nonempty list of map names without paths')
        if len(set(names)) != len(names):
            raise ConfigError('evaluation.map_names must not contain duplicates')
        _number(evaluation['start_index'], 'evaluation.start_index', integer=True, allow_zero=True)
        if evaluation['max_episodes'] is not None:
            _number(evaluation['max_episodes'], 'evaluation.max_episodes', integer=True)
        if type(evaluation['save_step_logs']) is not bool:
            raise ConfigError('evaluation.save_step_logs must be a boolean')
    if config['environment']['scene'] not in ('maze', 'random', 'random2', 'random3', 'indoor', 'outdoor', 'dungeon', 'room'):
        raise ConfigError('environment.scene supports maze, random, random2, random3, indoor, outdoor, dungeon, room')
    if config['environment']['map_split'] not in (None, 'seen', 'unseen', 'train', 'test'):
        raise ConfigError('environment.map_split supports null, seen or unseen (legacy train/test aliases)')
    selections = [("agents", "model", "vehicle"),
                  ("visualization", "backend", "matplotlib"),
                  ("visualization", "view", "global")]
    for section, key, expected in selections:
        if config[section][key] != expected:
            raise ConfigError("{}.{} currently supports {}".format(section, key, expected))
    if config['runtime']['simulation_device'] not in ('cpu', 'cuda'):
        raise ConfigError('runtime.simulation_device supports cpu or cuda')
    if config['runtime']['simulation_device'] == 'cuda' and config['agents']['sensor']['name'] != 'raycast_2d':
        raise ConfigError('CUDA environment currently requires agents.sensor.name: raycast_2d')
    pair = (config['policy']['name'], config['local_planner']['name'])
    planning_goal_policy = config['policy']['name'] in ('voronoi', 'apf', 'rrt')
    learned_policy = config['policy']['name'] == 'vit_crossatt'
    goal_policy = planning_goal_policy or learned_policy
    if 'collection' in config:
        if not planning_goal_policy:
            raise ConfigError('collection requires a voronoi/apf/rrt goal policy')
        collection = config['collection']
        if collection['map_names'] is None:
            collection['map_names'] = [config['environment']['map_name']]
        names = collection['map_names']
        if not isinstance(names, list) or not names or any(
                not isinstance(name, str) or not name.strip() or Path(name).name != name or name in ('.', '..')
                for name in names) or len(set(names)) != len(names):
            raise ConfigError('collection.map_names must contain distinct map names without paths')
        if len(names) > 1 and config['agents']['initial_states'] is not None:
            raise ConfigError('Multi-map collection requires agents.initial_states: null')
        for key in ['episodes_per_map', 'sample_every_n_steps', 'workers']:
            _number(collection[key], 'collection.' + key, integer=True)
        if collection['target_saved_episodes'] is not None:
            _number(collection['target_saved_episodes'], 'collection.target_saved_episodes', integer=True)
        _number(collection['preview_samples'], 'collection.preview_samples', integer=True, allow_zero=True)
        for key in ['gamma', 'min_episode_coverage']:
            _number(collection[key], 'collection.' + key, allow_zero=True)
            if collection[key] > 1:
                raise ConfigError('collection.' + key + ' must be <= 1')
        value = collection['min_return']
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ConfigError('collection.min_return must be a finite number')
    if pair != ('scripted', 'none') and not (goal_policy and pair[1] == 'dwa'):
        raise ConfigError('Compatible combinations: scripted + none; voronoi/apf/rrt/vit_crossatt + dwa')
    if config['global_planner']['name'] == 'astar':
        if not goal_policy or pair[1] != 'dwa':
            raise ConfigError('global_planner astar requires voronoi/apf/rrt/vit_crossatt + dwa')
        params = config['global_planner']['params']
        if type(params['allow_unknown']) is not bool:
            raise ConfigError('global_planner.params.allow_unknown must be a boolean')
        if type(params['allow_start_escape']) is not bool:
            raise ConfigError('global_planner.params.allow_start_escape must be a boolean')
        _number(params['replan_interval'], 'global_planner.params.replan_interval', integer=True)
        _number(params['lookahead_distance'], 'global_planner.params.lookahead_distance')
        _number(params['no_progress_steps'], 'global_planner.params.no_progress_steps', integer=True, allow_zero=True)
        _number(params['progress_min_distance'], 'global_planner.params.progress_min_distance')
        resolution = (config['environment']['map_resolution'] if pair[0] == 'vit_crossatt'
                      else config['policy']['preprocessor']['resolution'])
        _number(resolution, 'policy.preprocessor.resolution')
        if params['lookahead_distance'] < resolution/math.sqrt(2):
            raise ConfigError('Global lookahead_distance must be >= navigation grid resolution / sqrt(2)')
        if params['obstacle_inflation_radius'] is not None:
            _number(params['obstacle_inflation_radius'], 'global_planner.params.obstacle_inflation_radius', allow_zero=True)
    _number(config["experiment"]["seed"], "experiment.seed", integer=True, allow_zero=True)
    if config['agents']['sensor']['name'] == 'raycast_2d':
        _number(config['agents']['sensor']['num_beams'], 'agents.sensor.num_beams', integer=True)
        if config['agents']['sensor']['free_space'] not in ('map_points', 'ray_cells'):
            raise ConfigError('agents.sensor.free_space supports map_points or ray_cells')
    video = config['visualization']['video']
    if type(video['enabled']) is not bool:
        raise ConfigError('visualization.video.enabled must be a boolean')
    _number(video['fps'], 'visualization.video.fps')
    if not isinstance(video['ffmpeg'], str) or not video['ffmpeg'].strip():
        raise ConfigError('visualization.video.ffmpeg must be a nonempty executable name or path')
    if video['open_on_finish'] not in ('ask', 'never'):
        raise ConfigError('visualization.video.open_on_finish supports ask or never')
    if video['enabled'] and not config['visualization']['enabled']:
        raise ConfigError('Video requires visualization.enabled: true')
    for section, keys in [("environment", ["max_steps"]), ("agents", ["count", "geometry_resolution"]),
                          ("visualization", ["save_every_n_steps", "dpi"])]:
        for key in keys:
            _number(config[section][key], section + "." + key, integer=True)
    for section, keys in [("environment", ["map_resolution", "dt", "collision_threshold", "communication_range"]),
                          ("agents", ["length", "width", "wheelbase", "max_speed", "max_acceleration", "max_steering_angle", "lidar_range"]),
                          ("visualization", ["width", "height"])]:
        for key in keys:
            _number(config[section][key], section + "." + key)
    for section, keys in [("environment", ["use_all_points_collision"]),
                          ("visualization", ["enabled", "save_on_reset", "show_ground_truth", "show_trajectories", "show_goals"])]:
        for key in keys:
            if type(config[section][key]) is not bool:
                raise ConfigError(section + "." + key + " must be a boolean")
    for section, key in [("environment", "termination_coverage"), ("agents", "occlusion_cosine")]:
        _number(config[section][key], section + "." + key)
        if config[section][key] > 1:
            raise ConfigError(section + "." + key + " must be <= 1")
    if config["agents"]["max_steering_angle"] >= math.pi / 2:
        raise ConfigError("agents.max_steering_angle must be < pi/2")
    for key, value in config["environment"]["reward"].items():
        _number(value, "environment.reward." + key, allow_zero=key != "normalization_area")
    for section, key in [("experiment", "name"), ("experiment", "output_dir"), ("environment", "map_root"), ("environment", "map_name")]:
        value = config[section][key]
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(section + "." + key + " must be a nonempty string")
    if Path(config["environment"]["map_name"]).name != config["environment"]["map_name"]:
        raise ConfigError("environment.map_name must be a map name, not a path")
    for key, columns in [("initial_states", 4), ("controls", 2)]:
        if key == 'controls' and config['policy']['name'] != 'scripted':
            continue
        values = config["agents"][key] if key == "initial_states" else config["policy"][key]
        if key == "initial_states" and values is None:
            continue
        lengths = [config["agents"]["count"]] if key == "initial_states" else [1, config["agents"]["count"]]
        if not isinstance(values, list) or len(values) not in lengths:
            raise ConfigError(key + " must contain one row per agent" + (" (or one shared control)" if key == "controls" else ""))
        for row in values:
            if not isinstance(row, list) or len(row) != columns or any(type(x) not in (int, float) or not math.isfinite(x) for x in row):
                raise ConfigError(key + " contains an invalid row")
        if key == "controls":
            if any(abs(row[0]) > config["agents"]["max_acceleration"] or abs(row[1]) > config["agents"]["max_steering_angle"] for row in values):
                raise ConfigError("policy.controls exceeds vehicle limits")
    if goal_policy:
        prep = config['policy']['preprocessor']
        expected = 'vit_crossatt' if learned_policy else 'pointcloud_grid'
        if prep['name'] != expected or prep['sharing'] not in ['connected', 'none']:
            raise ConfigError('Policy requires {}; sharing supports connected or none'.format(expected))
        if not isinstance(prep['origin'], list) or len(prep['origin']) != 2 or any(type(x) not in (int, float) or not math.isfinite(x) for x in prep['origin']):
            raise ConfigError('policy.preprocessor.origin must contain two finite coordinates')
        if not isinstance(prep['shape'], list) or len(prep['shape']) != 2:
            raise ConfigError('policy.preprocessor.shape must contain two positive dimensions')
        for dimension in prep['shape']:
            _number(dimension, 'policy.preprocessor.shape', integer=True)
        _number(prep['resolution'], 'policy.preprocessor.resolution')
        params = config['policy']['params']
        _number(params['replan_interval'], 'policy.params.replan_interval', integer=True)
        _number(params['reached_radius'], 'policy.params.reached_radius')
        if planning_goal_policy:
            if type(params['async_replan']) is not bool:
                raise ConfigError('policy.params.async_replan must be a boolean')
            for key in ['min_cluster_size', 'goal_rejection_steps']:
                _number(params[key], 'policy.params.' + key, integer=True)
            for key in ['clear_radius', 'cluster_radius', 'utility_radius']:
                _number(params[key], 'policy.params.' + key,
                        allow_zero=config['policy']['name'] == 'apf' and key == 'clear_radius')
            if type(params['random_goal']) is not bool:
                raise ConfigError('policy.params.random_goal must be a boolean')
        if learned_policy:
            model = config['policy']['model']
            if not isinstance(model['checkpoint'], str) or not model['checkpoint'].strip():
                raise ConfigError('policy.model.checkpoint must select a checkpoint file or directory')
            if model['device'] not in ('cpu', 'cuda'):
                raise ConfigError('policy.model.device supports cpu or cuda')
            if config['agents']['count'] != 3:
                raise ConfigError('vit_crossatt requires three agents')
            if type(prep['fit_map']) is not bool:
                raise ConfigError('policy.preprocessor.fit_map must be a boolean')
            if (prep['sharing'] != 'none' or prep['shape'] != [125, 125] or prep['origin'] != [0., 0.] or
                    prep['resolution'] != 1.):
                raise ConfigError('vit_crossatt requires individual 125x125 model grids, origin [0,0], resolution 1')
            if not prep['fit_map'] and config['environment']['map_resolution'] != 1.:
                raise ConfigError('Set policy.preprocessor.fit_map: true for nonunit map resolution')
        if config['policy']['name'] == 'apf':
            for key in ['num_iters', 'max_clusters']:
                _number(params[key], 'policy.params.' + key, integer=True)
            for key in ['k_attract', 'k_agents', 'agent_influence_radius', 'repeat_penalty']:
                _number(params[key], 'policy.params.' + key, allow_zero=key in ['k_agents', 'repeat_penalty'])
        if config['policy']['name'] == 'rrt':
            for key in ['max_iterations', 'max_candidates']:
                _number(params[key], 'policy.params.' + key, integer=True)
            _number(params['expand_distance'], 'policy.params.expand_distance')
            _number(params['frontier_sample_probability'], 'policy.params.frontier_sample_probability', allow_zero=True)
            if params['frontier_sample_probability'] > 1:
                raise ConfigError('policy.params.frontier_sample_probability must be <= 1')
        params = config['local_planner']['params']
        for key in ['acceleration_samples', 'steering_samples']:
            _number(params[key], 'local_planner.params.' + key, minimum=3, integer=True, allow_zero=True)
            if params[key] % 2 == 0:
                raise ConfigError('local_planner.params.' + key + ' must be odd to include zero')
        _number(params['prediction_steps'], 'local_planner.params.prediction_steps', integer=True)
        _number(params['multi_para'], 'local_planner.params.multi_para')
        _number(params['obstacle_weight'], 'local_planner.params.obstacle_weight', allow_zero=True)
        _number(params['recovery_speed'], 'local_planner.params.recovery_speed', allow_zero=True)
        _number(params['recovery_distance'], 'local_planner.params.recovery_distance')
        if params['recovery_speed'] > config['agents']['max_speed']:
            raise ConfigError('local_planner.params.recovery_speed must not exceed agents.max_speed')
        minimum_recovery_speed = (2 * config['agents']['max_acceleration'] * config['environment']['dt']
                                  / (params['acceleration_samples'] - 1))
        if 0 < params['recovery_speed'] < minimum_recovery_speed - 1.e-6:
            raise ConfigError('local_planner.params.recovery_speed is below the acceleration grid speed increment')


def load_config(path):
    source = Path(path).resolve()
    try:
        original = source.read_text(encoding="utf-8")
        supplied = yaml.load(original, Loader=_UniqueLoader)
    except (OSError, yaml.YAMLError) as error:
        raise ConfigError(str(error)) from error
    return resolve_config(supplied, source, original)


def resolve_config(supplied, source, original=""):
    """Validate a parsed config, resolving resources relative to its owner YAML."""
    source = Path(source).resolve()
    if isinstance(supplied, dict) and supplied.get("experiment", {}).get("mode") == "train":
        from maexp.rl.config import resolve_rl_config
        try:
            return resolve_rl_config(supplied, source)
        except (ValueError, TypeError, KeyError) as error:
            raise ConfigError(str(error)) from error
    if isinstance(supplied, dict) and supplied.get("experiment", {}).get("mode") == "pretrain":
        from maexp.pretrain.config import resolve_pretrain_config
        try:
            return resolve_pretrain_config(supplied, source)
        except (ValueError, TypeError, KeyError) as error:
            raise ConfigError(str(error)) from error
    config = _merge(_component_defaults(supplied), supplied)
    _validate(config)
    for section, key in [("environment", "map_root"), ("experiment", "output_dir")]:
        value = Path(config[section][key]).expanduser()
        config[section][key] = str((source.parent / value).resolve())
    if config['policy']['name'] == 'vit_crossatt':
        from maexp.models.checkpoint import checkpoint_profile, resolve_checkpoint
        value = Path(config['policy']['model']['checkpoint']).expanduser()
        try:
            config['policy']['model']['checkpoint'] = str(resolve_checkpoint(source.parent / value))
            checkpoint_profile(config['policy']['model']['checkpoint'])
        except ValueError as error:
            raise ConfigError(str(error)) from error
    if config['experiment']['mode'] == 'evaluate':
        value = Path(config['evaluation']['testset']).expanduser()
        testset = (source.parent / value).resolve()
        if not testset.is_file() or testset.suffix.lower() != '.npz':
            raise ConfigError('evaluation.testset must be an existing .npz file: ' + str(testset))
        config['evaluation']['testset'] = str(testset)
    from maexp.envs.maps import MapError, map_files
    if 'collection' in config:
        names = config['collection']['map_names']
    else:
        names = config['evaluation']['map_names'] if config['experiment']['mode'] == 'evaluate' else [config['environment']['map_name']]
    for name in names:
        try:
            assets = map_files(config['environment']['map_root'], config['environment']['scene'],
                               name, config['environment']['map_split'])
        except MapError as error:
            raise ConfigError(str(error)) from error
        for asset in assets:
            if not asset.is_file():
                raise ConfigError("Missing map resource: " + str(asset))
    return ExperimentConfig(config, source, original)
