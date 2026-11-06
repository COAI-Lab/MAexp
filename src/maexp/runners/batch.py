"""Shared episode accounting for evaluation and sequential/parallel collection."""

from contextlib import ExitStack
from copy import deepcopy
import os
from datetime import datetime, timezone
import hashlib
import json
from itertools import count as count_attempts
from pathlib import Path
import uuid

import yaml

from maexp.core.config import ConfigError, ExperimentConfig
from maexp.runners.simulation import run_simulation, runtime_provenance


def _merge_episode_provenance(metadata, map_name, details):
    details = dict(details)
    model = details.pop('policy_model', None)
    if map_name in metadata['maps'] and metadata['maps'][map_name] != details:
        raise ValueError('Map provenance changed during evaluation: ' + map_name)
    if model is not None and 'policy_model' in metadata and metadata['policy_model'] != model:
        raise ValueError('Policy model provenance changed during evaluation')
    metadata['maps'][map_name] = details
    if model is not None:
        metadata['policy_model'] = model


def _run_episode(config, job, directory, simulate, metadata=None):
    from maexp.runners.evaluation import _atomic_json
    index, map_id, map_name, initial = job
    collect = 'collection' in config
    settings = config['collection'] if collect else config['evaluation']
    episode_name = 'episode_{:06d}_map{}'.format(index, map_name)
    episode_dir = directory / 'episodes' / episode_name
    seed = config['experiment']['seed'] + index
    record = {'index': index, 'map_id': map_id, 'map_name': map_name, 'seed': seed,
              'initial_states': initial, 'run_dir': None, 'status': 'failed', 'summary': None}
    record['worker_pid'] = os.getpid()
    result = {}
    fatal_error = None
    if not collect:
        record.update(visualization_dir=None, step_log=None)
    try:
        episode = deepcopy(dict(config))
        episode.pop('evaluation', None)
        episode.pop('collection', None)
        episode['experiment'].update(mode='simulate', seed=seed,
                                     output_dir=str(episode_dir if collect else directory))
        episode['environment']['map_name'] = map_name
        if not collect:
            episode['agents']['initial_states'] = initial
        # Values already came from the validated, path-resolved batch config.
        resolved = ExperimentConfig(episode, config.source, config.original_text)
        if collect:
            run_dir = simulate(resolved, collection={'settings': settings,
                               'batch_directory': directory, 'result': result})
            record['run_dir'] = str(run_dir)
        else:
            try:
                simulate(resolved, evaluation={'episode_name': episode_name,
                         'save_step_logs': settings.get('save_step_logs', False),
                         'provenance': metadata['provenance'], 'result': result})
            finally:
                if 'metadata' in result:
                    _merge_episode_provenance(metadata, map_name, result['metadata'])
                    _atomic_json(directory / 'metadata.json', metadata)
            record.update(visualization_dir=result['visualization_dir'], step_log=result['step_log'])
        metrics = result['summary']
        record['initial_states'] = result['initial_states']
        record.update(status='completed', summary=metrics)
    except (ValueError, OSError, RuntimeError) as error:
        record['error'] = '{}: {}'.format(type(error).__name__, error)
        from maexp.agents.cuda_raycast import CUDABackendError
        if isinstance(error, CUDABackendError):
            fatal_error = error
    return record, fatal_error


def run_batch(config, simulate=None):
    from maexp.runners.evaluation import _atomic_json, load_testset, evaluation_protocol
    if config['runtime']['simulation_device'] == 'cuda':
        from maexp.agents.cuda_raycast import load_cuda_library
        load_cuda_library()  # Fail once before an unbounded target retry loop.
    simulate = run_simulation if simulate is None else simulate
    collect = 'collection' in config
    if collect and 'evaluation' in config:
        raise ConfigError('collection and evaluation are mutually exclusive')
    mode = 'collection' if collect else 'evaluate'
    target = None
    metadata = {'mode': mode, 'source_config': str(config.source),
                'seed_rule': 'experiment.seed + episode index',
                'coverage_metric': 'fraction of original normalized freespace samples observed'}
    if collect:
        settings = config['collection']
        names = settings['map_names']
        target = settings.get('target_saved_episodes')
        if target is not None:
            jobs = ((index, index % len(names), names[index % len(names)], None) for index in count_attempts())
        else:
            jobs = [(index, map_id, name, None) for index, (map_id, name) in enumerate(
                (pair for pair in enumerate(names) for _ in range(settings['episodes_per_map'])))]
        metadata.update(scene=config['environment']['scene'], map_names=names, collection=settings)
    else:
        settings = config['evaluation']
        testset = Path(settings['testset']).resolve()
        names = settings['map_names']
        states, ids = load_testset(testset, config['agents']['count'], names)
        start, limit = settings['start_index'], settings['max_episodes']
        if type(start) is not int or not 0 <= start < len(states):
            raise ConfigError('evaluation.start_index must select an existing episode')
        if limit is not None and (type(limit) is not int or limit <= 0 or start + limit > len(states)):
            raise ConfigError('evaluation.max_episodes must select a nonempty window within the testset')
        count = len(states) - start if limit is None else limit
        jobs = [(index, int(ids[index]), names[int(ids[index])], states[index].tolist())
                for index in range(start, start + count)]
        digest = hashlib.sha256()
        with testset.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        metadata.update(testset=str(testset), testset_sha256=digest.hexdigest(), dataset_count=len(states),
                        start_index=start, map_names=names, seed_rule='experiment.seed + dataset index')
        metadata['evaluation_protocol'] = evaluation_protocol(config, digest.hexdigest())
    total = None if target is not None else len(jobs)
    metadata['episode_count'] = 0 if target is not None else total
    if not collect:
        metadata.update(layout='compact_evaluation', provenance=runtime_provenance(), maps={})
    name = ('collect_' if collect else 'eval_') + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    directory = Path(config['experiment']['output_dir']) / name
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'config.original.yaml').write_text(config.original_text, encoding='utf-8')
    (directory / 'config.resolved.yaml').write_text(yaml.safe_dump(dict(config), sort_keys=False), encoding='utf-8')
    _atomic_json(directory / 'metadata.json', metadata)
    summary = {'run_dir': str(directory), 'mode': mode, 'status': 'running', 'total': total, 'processed': 0,
               'completed': 0, 'failed': 0, 'mean_coverage': None, 'success_rate_95': None}
    if collect:
        summary.update(saved_samples=0, saved_agent_targets=0, discarded_samples=0,
                       saved_episodes=0, target_saved_episodes=target)
    _atomic_json(directory / 'summary.json', summary)
    goal = '{} saved episodes'.format(target) if target is not None else '{} cases'.format(total)
    print('{} started: {} ({})'.format(mode, directory, goal), flush=True)
    coverage_total, successes = 0., 0
    try:
        with ExitStack() as stack:
            log = stack.enter_context((directory / 'episodes.jsonl').open('w', encoding='utf-8'))
            if collect and settings.get('workers', 1) > 1:
                from maexp.runners.parallel_collection import parallel_results
                records = stack.enter_context(parallel_results(config, jobs, directory, summary, simulate))
            else:
                records = (_run_episode(config, job, directory, simulate, metadata) for job in jobs)
            for record, fatal_error in records:
                metrics = record['summary']
                map_name = record['map_name']
                if record['status'] == 'completed':
                    summary['completed'] += 1
                    coverage_total += metrics['coverage']
                    successes += int(metrics['success_95'])
                    if collect:
                        for key in ['saved_samples', 'saved_agent_targets', 'discarded_samples']:
                            summary[key] += metrics['collection'][key]
                        summary['saved_episodes'] += int(metrics['collection']['saved_samples'] > 0
                                                        and metrics['coverage'] >= settings['min_episode_coverage'])
                if record['status'] == 'failed':
                    summary['failed'] += 1
                log.write(json.dumps(record, allow_nan=False) + '\n')
                log.flush()
                summary['processed'] += 1
                completed = summary['completed']
                summary['mean_coverage'] = coverage_total / completed if completed else None
                summary['success_rate_95'] = successes / completed if completed else None
                finished = (summary['saved_episodes'] >= target if target is not None
                            else summary['processed'] == total)
                if target is not None:
                    # The collector adds map metadata; merge instead of overwriting it.
                    current_metadata = json.loads((directory / 'metadata.json').read_text())
                    current_metadata['episode_count'] = summary['processed']
                    current_metadata['saved_episode_count'] = summary['saved_episodes']
                    current_metadata['status'] = 'failed' if fatal_error else 'completed' if finished else 'running'
                    _atomic_json(directory / 'metadata.json', current_metadata)
                if finished:
                    summary['status'] = 'completed'
                    summary['total'] = summary['processed']
                if fatal_error is not None:
                    summary.update(status='failed', error=record['error'])
                _atomic_json(directory / 'summary.json', summary)
                progress = ('saved={}/{} attempts={}'.format(summary['saved_episodes'], target, summary['processed'])
                            if target is not None else '{}/{}'.format(summary['processed'], total))
                print('{} progress: {} completed={} failed={} map={} status={}'.format(
                    mode, progress, completed, summary['failed'], map_name, record['status']), flush=True)
                if fatal_error is not None:
                    raise fatal_error
                if finished:
                    break
    except BaseException as error:
        status = 'stopped' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'failed'
        summary.update(status=status, error='{}: {}'.format(type(error).__name__, error))
        _atomic_json(directory / 'summary.json', summary)
        current = json.loads((directory / 'metadata.json').read_text())
        current.update(status=status, episode_count=summary['processed'])
        if collect:
            current['saved_episode_count'] = summary['saved_episodes']
        _atomic_json(directory / 'metadata.json', current)
        raise
    return directory
