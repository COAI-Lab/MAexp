"""Train the platform environment through the installed MARLlib fit API."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path

import yaml


def runtime_versions():
    from importlib.metadata import version
    return {name:version(name) for name in ('ray','marllib','torch','gym','numpy')}


def validate_runtime():
    versions=runtime_versions()
    if versions['ray']!='1.8.0' or versions['marllib']!='1.0.3':
        raise ValueError('Use the existing maexp Python environment (Ray 1.8.0 / MARLlib 1.0.3): '+str(versions))
    return versions


def validate_config(config):
    options = config['rl']
    from maexp.rl.algorithms import get_algorithm_spec, resolve_algorithm_params
    spec = get_algorithm_spec(options['algorithm'])
    resolve_algorithm_params(options['algorithm'], options.get('algorithm_params', {}))
    if options['num_gpus'] > spec['max_learner_gpus']:
        raise ValueError('{} currently supports at most {} learner GPU; multi-GPU trust-region updates are not supported'.format(
            options['algorithm'], spec['max_learner_gpus']))
    if options['backend'] != 'marllib':
        raise ValueError('This entry requires rl.backend: marllib')
    if options['resume']:
        raise ValueError('The native fit entry starts fresh; rl.resume must be null')
    # MARLlib 1.0.3 run_vd does not forward arbitrary RLlib running_params.
    # Reject unsupported differences instead of silently ignoring the YAML.
    inherited = dict(rollout_fragment_length=20, gamma=.99, grad_clip=40.,
                     num_envs_per_worker=1, num_cpus_per_worker=1, evaluation_episodes=10)
    for key, expected in inherited.items():
        if options[key] != expected:
            raise ValueError('Native MARLlib requires rl.{}={} (library default)'.format(key, expected))
    if options['simulation_device'] == 'cuda':
        layout = (options['num_gpus'], options['num_workers'], options['num_gpus_per_worker'])
        if layout not in ((1, 4, .25), (8, 8, 1)):
            raise ValueError('GPU mode requires (learner GPUs, workers, GPU/worker) = (1,4,0.25) or (8,8,1)')
        if options['train_batch_size'] % options['num_gpus']:
            raise ValueError('train_batch_size must be divisible by learner num_gpus')
    elif options['num_gpus'] != 0 or options['num_gpus_per_worker'] != 0:
        raise ValueError('CPU fit requires num_gpus=0 and num_gpus_per_worker=0')
    checkpoint = options['init_checkpoint']
    if checkpoint and not Path(checkpoint).is_file():
        raise ValueError('Checkpoint not found: ' + checkpoint)


def record_gpu_assignment(directory, worker_index, gpu_ids, visible_devices,
                          node_id=None, learner_gpus=1, num_workers=4):
    """Verify actual Ray GPU IDs, including when workers start before the learner."""
    expected = learner_gpus if worker_index == 0 else 1
    ids = [str(int(value)) if isinstance(value, (int, float)) else str(value) for value in gpu_ids]
    if len(ids) != expected or len(set(ids)) != expected or worker_index not in range(num_workers + 1):
        raise ValueError('GPU allocation count does not match the learner/sampling worker role')
    if learner_gpus > 1 and not node_id:
        raise ValueError('Multi-node GPU allocation requires a node ID')
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'gpu_assignment.json'
    with (root / 'gpu_assignment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(path.read_text()) if path.exists() else dict(workers={})
        data['workers'][str(worker_index)] = dict(
            role='learner' if worker_index == 0 else 'sampler',
            ray_gpu_id=ids[0], ray_gpu_ids=ids, node_id=node_id or 'local',
            cuda_visible_devices=visible_devices, pid=os.getpid())
        learner = data['workers'].get('0')
        def devices(entry):
            return {(entry.get('node_id', 'local'), gpu) for gpu in entry.get('ray_gpu_ids', [entry['ray_gpu_id']])}
        samplers = [entry for key, entry in data['workers'].items() if key != '0']
        sampling = set().union(*(devices(entry) for entry in samplers))
        if learner and devices(learner) & sampling:
            raise ValueError('GPU isolation failed: learner overlaps sampling workers')
        if learner_gpus == 1 and len(sampling) > 1:
            raise ValueError('GPU isolation failed: local sampling workers must share one GPU')
        if learner_gpus > 1:
            if len(sampling) != len(samplers):
                raise ValueError('GPU isolation failed: sampling workers must have distinct GPUs')
            nodes = {entry['node_id'] for entry in samplers}
            if len(nodes) > 1 or (learner and learner['node_id'] in nodes):
                raise ValueError('GPU isolation failed: eight samplers must occupy the other node')
        data['verified'] = len(data['workers']) == num_workers + 1
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(data, indent=2))
        temporary.replace(path)
    print(json.dumps(dict(event='marllib_gpu_assignment', worker_index=worker_index,
                          ray_gpu_ids=list(gpu_ids), cuda_visible_devices=visible_devices,
                          verified=data['verified'])), flush=True)


def fit(config):
    """Use MARLlib fit with platform-owned model and algorithm adaptations."""
    from maexp.rl.compat import prepare_subprocesses
    prepare_subprocesses()
    from marllib import marl
    from marllib.envs.global_reward_env import COOP_ENV_REGISTRY
    from marllib.envs.base_env import ENV_REGISTRY
    from maexp.rl.backend import MARLlibExplorationEnv
    from maexp.rl.algorithms import build_algorithm_args, model_class, platform_algorithm

    validate_config(config)
    options = config['rl']
    env_name = 'maexp_next'
    COOP_ENV_REGISTRY[env_name] = MARLlibExplorationEnv
    ENV_REGISTRY[env_name] = MARLlibExplorationEnv
    scenes=[entry['config']['environment']['scene'] for entry in config.get('environment_configs',
            [dict(config=config['environment_config'])])]
    env_args = dict(config=deepcopy(config), map_name=scenes[0] if len(scenes)==1 else 'mixed')
    # run_vd registers its environment itself; run_il/run_cc expect make_env
    # to have done so. This platform constructs the env directly instead.
    from ray.tune import register_env
    register_env(env_name + '_' + env_args['map_name'], lambda _: MARLlibExplorationEnv(env_args))
    env = MARLlibExplorationEnv(env_args)
    info = marl.set_ray(dict(env=env_name, env_args=env_args, force_coop=False,
                             mask_flag=False, global_state_flag=False, opp_action_in_cc=False))
    method = getattr(marl.algos, options['algorithm'])(hyperparam_source='common', **build_algorithm_args(options))
    model = (model_class(options['algorithm']), dict(
        model_arch_args=dict(core_arch='vit_crossatt', mixer_embedding=options['mixer_embedding']),
        fit_map=options['fit_map'], region_threshold=options['region_threshold'], training_scenes=scenes,
        init_checkpoint=options['init_checkpoint'], algorithm_params=options.get('algorithm_params', {}),
        gpu_assignment_learner_gpus=options['num_gpus'], gpu_assignment_num_workers=options['num_workers'],
        gpu_assignment_dir=config['experiment']['output_dir'] if options['simulation_device']=='cuda' else None))
    try:
        with platform_algorithm(options['algorithm']):
            return method.fit((env, info), model,
            stop=dict(timesteps_total=options['total_env_steps'], training_iteration=options['max_iterations']),
            local_mode=False, framework='torch', share_policy='all', seed=config['experiment']['seed'],
            num_gpus=options['num_gpus'], num_workers=options['num_workers'],
            num_gpus_per_worker=options['num_gpus_per_worker'],
            evaluation_interval=options['evaluation_interval'] or None,
            checkpoint_freq=options['checkpoint_interval'], checkpoint_end=True,
            restore_path=dict(model_path='', params_path=''), local_dir=config['experiment']['output_dir'])
    finally:
        env.close()


def run_marllib(config):
    validate_config(config)
    from maexp.rl.compat import prepare_subprocesses
    prepare_subprocesses()
    versions = validate_runtime()
    import torch
    import ray
    if ray.is_initialized():
        raise ValueError('Native fit requires an uninitialized Ray driver')
    cluster = config['rl']['num_gpus'] == 8
    address = os.environ.get('RAY_ADDRESS')
    if cluster:
        if not address or address == 'auto' or address.startswith('ray://'):
            raise ValueError('Eight learner GPUs require explicit RAY_ADDRESS=head_ip:port')
    elif address:
        raise ValueError('Local fit must start its own Ray runtime; unset RAY_ADDRESS')
    expected_gpus = 8 if cluster else 2
    if config['rl']['simulation_device'] == 'cuda' and torch.cuda.device_count() != expected_gpus:
        raise ValueError('Select exactly {} visible GPUs with CUDA_VISIBLE_DEVICES'.format(expected_gpus))
    if cluster:
        from maexp.rl.cluster import wait_for_cluster
        wait_for_cluster(address, float(os.environ.get('CLUSTER_TIMEOUT', '600')))
    directory = Path(config['experiment']['output_dir'])
    directory.parent.mkdir(parents=True, exist_ok=True)
    with directory.with_name(directory.name + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if directory.exists() and any(directory.iterdir()):
            raise ValueError('Native fit output is not empty; use a fresh output_dir')
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'config.resolved.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        (directory / 'runtime.json').write_text(json.dumps(versions, indent=2))
        try:
            fit(config)
        finally:
            # run_vd normally shuts down Ray, but not on a failed trial.
            if ray.is_initialized():
                ray.shutdown()
    return directory


def main():
    from maexp.core.config import load_config
    from maexp.rl.config import load_training_config
    from maexp.rl.algorithms import FAMILIES
    parser = argparse.ArgumentParser(description='ViT Cross-Attention + 六种 MARL 算法；每次创建新实验')
    parser.add_argument('--config', required=True, help='Native MARLlib training YAML')
    parser.add_argument('--check', action='store_true', help='只检查配置，不启动 Ray 或训练')
    parser.add_argument('--gpu-limit', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--algorithm', choices=tuple(FAMILIES), help='覆盖算法；切换算法时使用该算法的默认专用参数')
    parser.add_argument('--init-checkpoint', help='预训练 actor 权重（相对当前工作目录）')
    args = parser.parse_args()
    source = Path(args.config).expanduser().resolve()
    try:
        config = load_training_config(source, args.algorithm, args.init_checkpoint)
        validate_config(config)
        options = config['rl']
        if args.gpu_limit is not None:
            requested = options['num_gpus'] + options['num_workers'] * options['num_gpus_per_worker']
            if args.gpu_limit < 1 or requested > args.gpu_limit:
                raise ValueError('This launcher permits at most {} GPUs; the configuration requests {}. '
                                 'Use scripts/rl_multi.sh for the sixteen-GPU preset.'.format(args.gpu_limit, requested))
        print('Config: {}'.format(source), flush=True)
        planner = config['environment_config']['local_planner']
        print('Local planner: {} (prediction_steps={})'.format(
            planner['name'], planner['params']['prediction_steps']), flush=True)
        print('API: marl.algos.{}(...).fit(...) / {} critic'.format(options['algorithm'], FAMILIES[options['algorithm']]), flush=True)
        print('Algorithm parameters: {}'.format(options['algorithm_params']), flush=True)
        print('Learner GPUs: {}; workers: {}; GPU/worker: {}'.format(
            options['num_gpus'], options['num_workers'], options['num_gpus_per_worker']), flush=True)
        print('batch_episode={}; train_batch_size={}; max_decision_steps={}'.format(
            options['batch_episode'], options['train_batch_size'], options['global_steps']), flush=True)
        for entry in config.get('environment_configs',[]):
            environment=entry['config']
            print('Scene: {}; weight={}; train_maps={}; evaluation_maps={}; physical_limit={}; global_planner={}; local_steps={}'.format(
                environment['environment']['scene'],entry['weight'],len(entry['map_names']),len(entry['evaluation_map_names']),
                environment['environment']['max_steps'],environment['global_planner']['name'],entry['local_steps']),flush=True)
        if args.check:
            print('CHECK ONLY: 未创建文件或启动训练；实际 GPU/节点分配在启动时检查。')
            return
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        name = config['experiment']['name'] + '_' + stamp
        supplied = yaml.safe_load(source.read_text())
        supplied['rl'].update(algorithm=options['algorithm'], algorithm_params=options['algorithm_params'])
        supplied['experiment'].update(name=name, output_dir=str(Path(config['experiment']['output_dir']).parent / name))
        # Generated run inputs live with results, not among reusable templates.
        if isinstance(supplied['environment_config'],list):
            for entry, resolved in zip(supplied['environment_config'], config['environment_configs']):
                if isinstance(entry['config'], dict):
                    entry['config'] = deepcopy(resolved['config'])
                else:
                    entry['config']=str((source.parent/Path(entry['config']).expanduser()).resolve())
        else:
            environment_path = Path(supplied['environment_config']).expanduser()
            supplied['environment_config'] = str((source.parent / environment_path).resolve())
        for key in ('init_checkpoint', 'resume'):
            if options[key]:
                supplied['rl'][key] = options[key]
        generated = Path(supplied['experiment']['output_dir']).parent / 'configs' / (name + '.yaml')
        generated.parent.mkdir(parents=True, exist_ok=True)
        with generated.open('x') as stream:
            yaml.safe_dump(supplied, stream, sort_keys=False)
        print('Generated config: {}'.format(generated), flush=True)
        print('Output directory: {}'.format(supplied['experiment']['output_dir']), flush=True)
        run_marllib(load_config(generated))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
