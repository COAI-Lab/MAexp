"""Spawned episode workers with parent-only publication and target accounting."""
from contextlib import contextmanager
import json
import multiprocessing
import os
from pathlib import Path
from queue import Empty
import shutil
import signal
import threading


def _worker(config, directory, tasks, results, simulate):
    from maexp.runners.batch import _run_episode
    results.put(('ready', os.getpid()))
    while True:
        job = tasks.get()
        if job is None:
            return
        stage = Path(directory) / '.workers' / str(job[0])
        stage.mkdir(parents=True, exist_ok=False)
        record, error = _run_episode(config, job, stage, simulate)
        results.put(('result', (job[0], record, error)))


def _publish(stage, directory, record):
    """Validate shared metadata before making this completed episode visible."""
    from maexp.runners.evaluation import _atomic_json
    incoming = json.loads((stage / 'metadata.json').read_text())
    metadata_path = directory / 'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    for key in ('dataset', 'provenance'):
        if key in metadata and metadata[key] != incoming[key]:
            raise ValueError('Collection {} changed between workers'.format(key))
        metadata[key] = incoming[key]
    maps = metadata.setdefault('maps', {})
    for name, details in incoming['maps'].items():
        if name in maps and maps[name] != details:
            raise ValueError('Map or grid changed between workers: ' + name)
        maps[name] = details
    # Only this parent touches final metadata and shared GT paths.
    for name in incoming['maps']:
        source = stage / 'maps' / name
        destination = directory / 'maps' / name
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.rename(destination)
    _atomic_json(metadata_path, metadata)
    source = Path(record['run_dir'])
    name = source.name
    destination = directory / 'episodes' / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    for kind in ('visualizations', 'previews'):
        folder = stage / kind / name
        if folder.exists():
            target = directory / kind / name
            target.parent.mkdir(parents=True, exist_ok=True)
            folder.rename(target)
    source.rename(destination)
    record['run_dir'] = str(destination)
    record['summary']['run_dir'] = str(destination)
    if 'video' in record['summary']:
        relative = Path(record['summary']['video']).relative_to(stage)
        record['summary']['video'] = str(directory / relative)


def _receive(results, processes, check_stop):
    while True:
        check_stop()
        try:
            return results.get(timeout=.2)
        except Empty:
            dead = [(p.pid, p.exitcode) for p in processes if not p.is_alive()]
            if dead:
                raise RuntimeError('Collection worker exited unexpectedly: {}'.format(dead))


@contextmanager
def parallel_results(config, jobs, directory, summary, simulate):
    """Yield completed records; caller updates summary before requesting another."""
    from maexp.runners.evaluation import _atomic_json
    target = config['collection'].get('target_saved_episodes')
    count = config['collection']['workers']
    if target is not None:
        count = min(count, target)
    elif isinstance(jobs, list):
        count = min(count, len(jobs))
    context = multiprocessing.get_context('spawn')
    tasks, results = context.Queue(), context.Queue()
    processes = []
    original_handlers = {}
    stop_signal = []
    def interrupted(signum, frame):
        # Publication plus caller accounting is one commit boundary. Do not
        # interrupt halfway through moving artifacts or updating the episode log.
        stop_signal.append(signum)
    def check_stop():
        if stop_signal:
            raise KeyboardInterrupt('Collection stopped by signal {}'.format(stop_signal[0]))
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGINT):
            original_handlers[signum] = signal.signal(signum, interrupted)
    limits = {key: os.environ.get(key) for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}
    try:
        # Set before spawn imports NumPy; one CPU compute thread per worker.
        os.environ.update({key:'1' for key in limits})
        for _ in range(count):
            process = context.Process(target=_worker, args=(config, directory, tasks, results, simulate))
            process.start()
            processes.append(process)
        for _ in processes:
            kind, _ = _receive(results, processes, check_stop)
            if kind != 'ready':
                raise RuntimeError('Unexpected collection worker startup result')
        metadata = json.loads((directory/'metadata.json').read_text())
        metadata['worker_pids'] = [p.pid for p in processes]
        _atomic_json(directory/'metadata.json', metadata)
        print('Collection workers: {} (spawn, shared CUDA device when enabled)'.format(metadata['worker_pids']),flush=True)
        iterator = iter(jobs)
        pending = set()
        exhausted = False
        def records():
            nonlocal exhausted
            while True:
                check_stop()
                while not exhausted and len(pending) < count and (target is None or summary['saved_episodes']+len(pending) < target):
                    job = next(iterator, None)
                    if job is None:
                        exhausted = True
                        break
                    pending.add(job[0])
                    tasks.put(job)
                if not pending:
                    return
                kind, payload = _receive(results, processes, check_stop)
                if kind != 'result':
                    raise RuntimeError('Unexpected collection worker result')
                index, record, error = payload
                pending.remove(index)
                stage = directory / '.workers' / str(index)
                if record['status'] == 'completed':
                    _publish(stage, directory, record)
                shutil.rmtree(stage)
                yield record, error
        yield records()
    finally:
        # Public process lifecycle APIs also handle interrupt and partial startup.
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=3)
            if process.is_alive():
                process.kill()
                process.join(timeout=3)
        for queue in (tasks, results):
            queue.cancel_join_thread()
            queue.close()
        for key, value in limits.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
        for signum, handler in original_handlers.items():
            signal.signal(signum, handler)
        staging = directory / '.workers'
        if staging.exists():
            shutil.rmtree(staging)
