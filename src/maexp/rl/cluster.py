"""Preflight and bounded readiness checks for the dedicated two-node RL job."""
import argparse
import json
import shutil
import socket
import time


def cluster_ready(nodes, available):
    live = [node for node in nodes if node['Alive']]
    if len(live) > 2:
        raise ValueError('Expected a dedicated two-node Ray cluster')
    for node in live:
        resources = node['Resources']
        if resources.get('GPU', 0) != 8 or resources.get('CPU', 0) < 9:
            raise ValueError('Each Ray node must expose exactly 8 GPUs and at least 9 CPUs')
    return len(live) == 2 and available.get('GPU', 0) >= 16 and available.get('CPU', 0) >= 10


def wait_for_head(host, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError('Ray head did not start at {}:{}'.format(host, port))


def wait_for_cluster(address, timeout):
    from maexp.rl.compat import prepare_subprocesses
    prepare_subprocesses()
    import ray
    deadline = time.monotonic() + timeout
    try:
        ray.init(address=address)
        while time.monotonic() < deadline:
            nodes = ray.nodes()
            if cluster_ready(nodes, ray.available_resources()):
                print(json.dumps(dict(event='rl_cluster_ready', nodes=[
                    dict(node_id=n['NodeID'], address=n['NodeManagerAddress'], resources=n['Resources'])
                    for n in nodes if n['Alive']])), flush=True)
                return
            time.sleep(2)
        raise TimeoutError('Timed out waiting for two idle Ray nodes with 8 GPUs each')
    finally:
        ray.shutdown()


def preflight(config_path, check_only=False, algorithm=None, init_checkpoint=None):
    from maexp.rl.config import load_training_config
    from maexp.rl.marllib_runner import validate_config, validate_runtime
    config = load_training_config(config_path, algorithm, init_checkpoint)
    validate_config(config)
    options = config['rl']
    if (options['num_gpus'], options['num_workers'], options['num_gpus_per_worker']) != (8, 8, 1):
        raise ValueError('This launcher requires the 8 learner + 8 sampler GPU configuration')
    if check_only:
        print('CHECK ONLY: sixteen-GPU allocation is valid; no Ray or CUDA runtime started.', flush=True)
        return
    from maexp.models.checkpoint import read_checkpoint
    from maexp.models.vit_crossatt import ViTCrossAttModel
    import torch
    versions = validate_runtime()
    if torch.cuda.device_count() != 8:
        raise ValueError('Each node must have exactly 8 visible CUDA GPUs')
    if not shutil.which('nvcc') or not shutil.which('g++'):
        raise ValueError('CUDA simulation requires nvcc and g++ on both nodes')
    if options['init_checkpoint']:
        weights, metadata = read_checkpoint(options['init_checkpoint'])
        if metadata.get('input_contract', {}).get('fit_map') != options['fit_map']:
            raise ValueError('Pretrained actor fit_map differs from RL')
        ViTCrossAttModel(options['region_threshold']).load_actor_weights(weights)
    print(json.dumps(dict(event='rl_node_preflight', versions=versions,
                          visible_gpus=8, checkpoint=options['init_checkpoint'])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--algorithm')
    parser.add_argument('--init-checkpoint')
    parser.add_argument('--wait-head', nargs=2, metavar=('HOST', 'PORT'))
    parser.add_argument('--timeout', type=float, default=600)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    if args.check and not args.config:
        parser.error('--check requires --config')
    if args.config:
        try:
            preflight(args.config, check_only=args.check, algorithm=args.algorithm, init_checkpoint=args.init_checkpoint)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    if args.wait_head:
        wait_for_head(args.wait_head[0], int(args.wait_head[1]), args.timeout)


if __name__ == '__main__':
    main()
