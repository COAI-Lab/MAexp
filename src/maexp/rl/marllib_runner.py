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
        if (options['num_gpus'], options['num_workers'], options['num_gpus_per_worker']) != (1, 4, .25):
            raise ValueError('Dedicated GPU mode requires num_gpus=1, num_workers=4, num_gpus_per_worker=0.25')
    elif options['num_gpus'] != 0 or options['num_gpus_per_worker'] != 0:
        raise ValueError('CPU fit requires num_gpus=0 and num_gpus_per_worker=0')
    checkpoint = options['init_checkpoint']
    if checkpoint and not Path(checkpoint).is_file():
        raise ValueError('Checkpoint not found: ' + checkpoint)


def record_gpu_assignment(directory, worker_index, gpu_ids, visible_devices):
    """Verify actual Ray GPU IDs, including when workers start before the learner."""
    if len(gpu_ids) != 1 or worker_index not in range(5):
        raise ValueError('Each learner/sampling worker must have exactly one assigned GPU')
    gpu_id = gpu_ids[0]
    if isinstance(gpu_id, (int, float)):
        gpu_id = int(gpu_id)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'gpu_assignment.json'
    with (root / 'gpu_assignment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(path.read_text()) if path.exists() else dict(workers={})
        data['workers'][str(worker_index)] = dict(
            role='learner' if worker_index == 0 else 'sampler',
            ray_gpu_id=str(gpu_id), cuda_visible_devices=visible_devices, pid=os.getpid())
        learner = data['workers'].get('0')
        sampling = {entry['ray_gpu_id'] for key, entry in data['workers'].items() if key != '0'}
        if len(sampling) > 1 or (learner and learner['ray_gpu_id'] in sampling):
            raise ValueError('GPU isolation failed: learner must use a different GPU from all sampling workers')
        data['verified'] = len(data['workers']) == 5
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(data, indent=2))
        temporary.replace(path)
    print(json.dumps(dict(event='marllib_gpu_assignment', worker_index=worker_index,
                          ray_gpu_ids=list(gpu_ids), cuda_visible_devices=visible_devices,
                          verified=data['verified'])), flush=True)


def fit(config):
    """Use the real fit -> run_vd -> run_vda2c -> tune.run chain unchanged."""
    from maexp.rl.compat import prepare_subprocesses
    prepare_subprocesses()
    from marllib import marl
    from marllib.envs.global_reward_env import COOP_ENV_REGISTRY
    from maexp.rl.backend import MARLlibExplorationEnv
    from maexp.rl.model import MARLViTModel

    validate_config(config)
    options = config['rl']
    env_name = 'maexp_next'
    COOP_ENV_REGISTRY[env_name] = MARLlibExplorationEnv
    env_args = dict(config=deepcopy(config), map_name='maze')
    env = MARLlibExplorationEnv(env_args)
    info = marl.set_ray(dict(env=env_name, env_args=env_args, force_coop=False,
                             mask_flag=False, global_state_flag=False, opp_action_in_cc=False))
    method = marl.algos.vda2c(hyperparam_source='common', batch_episode=options['batch_episode'],
        batch_mode='truncate_episodes', lr=options['lr'], entropy_coeff=options['entropy_coeff'],
        use_gae=True, **{'lambda': options['gae_lambda']}, vf_loss_coeff=options['vf_loss_coeff'], mixer='qmix')
    model = (MARLViTModel, dict(
        model_arch_args=dict(core_arch='vit_crossatt', mixer_embedding=options['mixer_embedding']),
        fit_map=options['fit_map'], region_threshold=options['region_threshold'],
        init_checkpoint=options['init_checkpoint'],
        gpu_assignment_dir=config['experiment']['output_dir'] if options['simulation_device']=='cuda' else None))
    try:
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
    if ray.is_initialized() or os.environ.get('RAY_ADDRESS'):
        raise ValueError('Native fit must start its own local Ray runtime; unset RAY_ADDRESS')
    if config['rl']['simulation_device'] == 'cuda' and torch.cuda.device_count() != 2:
        raise ValueError('Select exactly two visible GPUs with CUDA_VISIBLE_DEVICES for isolated sampling/learning')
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
    parser = argparse.ArgumentParser(description='新平台环境 + 原生 MARLlib VDA2C fit；每次创建新实验')
    parser.add_argument('--config', required=True, help='Native MARLlib training YAML')
    parser.add_argument('--check', action='store_true', help='只检查配置，不启动 Ray 或训练')
    args = parser.parse_args()
    source = Path(args.config).expanduser().resolve()
    try:
        config = load_config(source)
        validate_config(config)
        options = config['rl']
        print('Config: {}'.format(source), flush=True)
        planner = config['environment_config']['local_planner']
        print('Local planner: {} (prediction_steps={})'.format(
            planner['name'], planner['params']['prediction_steps']), flush=True)
        print('API: marl.algos.vda2c(...).fit(...) / native VDA2CTrainer + postprocessing', flush=True)
        print('Learner GPUs: {}; workers: {}; GPU/worker: {}'.format(
            options['num_gpus'], options['num_workers'], options['num_gpus_per_worker']), flush=True)
        print('batch_episode={}; train_batch_size={}; physical_steps={} x {} = {}'.format(
            options['batch_episode'], options['train_batch_size'], options['local_steps'],
            options['global_steps'], options['local_steps'] * options['global_steps']), flush=True)
        if args.check:
            print('CHECK ONLY: 未创建文件或启动训练；实际双 GPU 分配在启动时检查。')
            return
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        name = config['experiment']['name'] + '_' + stamp
        supplied = yaml.safe_load(source.read_text())
        supplied['experiment'].update(name=name, output_dir=str(Path(config['experiment']['output_dir']).parent / name))
        # Generated run inputs live with results, not among reusable templates.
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
