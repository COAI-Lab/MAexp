"""Check training dependencies and detect overwritten dependency sources."""
import argparse
import base64
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys


def check_sources(packages):
    results = {}
    for name in packages:
        dist = metadata.distribution(name)
        mismatches, checked = [], 0
        for item in dist.files or []:
            if item.suffix not in ('.py', '.yaml') or not item.hash:
                continue
            path = dist.locate_file(item)
            actual = None
            if path.is_file():
                actual = base64.urlsafe_b64encode(hashlib.new(item.hash.mode, path.read_bytes()).digest()).decode().rstrip('=')
            if actual != item.hash.value:
                mismatches.append(str(item))
            checked += 1
        if not checked:
            raise ValueError('No recorded source hashes for ' + name)
        results[name] = dict(version=dist.version, checked=checked, mismatches=mismatches)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda', action='store_true', help='Also run CUDA tensors and load the simulation kernel')
    args = parser.parse_args()
    from maexp.rl.compat import prepare_subprocesses
    prepare_subprocesses()
    from maexp.rl.marllib_runner import validate_runtime
    versions = validate_runtime()
    from marllib import marl
    import marllib
    import ray
    from maexp.rl.trainers import VDA2CTrainer, MAexpMAPPOTrainer, MAexpITRPOTrainer, MAexpMATRPOTrainer, MAexpVDPPOTrainer
    import torch
    import gym
    import aiohttp.signals
    import aiohttp.frozenlist
    import aioredis
    import opencensus
    import prometheus_client
    from torch.utils.tensorboard import SummaryWriter
    sources = check_sources(('ray', 'marllib', 'torch', 'torchvision', 'gym'))
    origins = {name: str(Path(module.__file__).resolve()) for name, module in
               (('ray', ray), ('marllib', marllib), ('torch', torch), ('gym', gym))}
    prefix = str(Path(sys.prefix).resolve())
    if any(os.path.commonpath((prefix, path)) != prefix for path in origins.values()):
        raise ValueError('Training packages are inherited from another environment: ' + str(origins))
    report = dict(python=sys.executable, prefix=sys.prefix, versions=versions,
                  module_origins=origins, sources=sources)
    if args.cuda:
        if not torch.cuda.is_available():
            raise ValueError('CUDA is unavailable')
        report['cuda'] = dict(device_count=torch.cuda.device_count(),
                              tensor_result=(torch.ones(2, device='cuda') * 2).cpu().tolist())
        from maexp.agents.cuda_raycast import load_cuda_library
        load_cuda_library()
        report['cuda']['simulation_library'] = 'loaded'
    print(json.dumps(report, indent=2))
    if any(entry['mismatches'] for entry in sources.values()):
        raise ValueError('Dependency source differs from installed wheel RECORD; use a clean environment')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, ImportError, OSError, metadata.PackageNotFoundError) as error:
        sys.exit('Environment check failed: ' + str(error))
