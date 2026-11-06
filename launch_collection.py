"""Start the configured collector in the background without launcher files."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / 'src'))
    config_path = root / 'configs/collection/voronoi_maze_0_69_collect_1000.yaml'
    from maexp.core.config import load_config
    from maexp.agents.cuda_raycast import load_cuda_library
    config=load_config(config_path)
    assert config['runtime']['simulation_device']=='cuda'
    assert config['environment']['max_steps']==600
    assert config['agents']['max_speed']==8.0
    assert config['local_planner']['params']['speed_limit']==8.0
    assert config['policy']['params']['replan_interval']==15
    assert config['collection']['sample_every_n_steps']==15
    assert config['environment']['max_steps']//config['policy']['params']['replan_interval']==40
    assert config['collection']['target_saved_episodes']==1000
    assert config['collection']['min_episode_coverage']>.92
    assert config['collection']['map_names']==['map'+str(i) for i in range(70)]
    load_cuda_library()
    # Inspect the running command instead of persisting a separate PID record.
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            arguments = (entry / 'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        expected = [b'-m', b'maexp', b'--config', str(config_path).encode()]
        if any(arguments[index:index+4] == expected for index in range(len(arguments))):
            raise RuntimeError('An existing maexp collector is still running: ' + entry.name)
    output = Path(config['experiment']['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    command=[str(root/'.venv/bin/python'),'-u','-m','maexp','--config',str(config_path)]
    environment=os.environ.copy()
    environment.update(PYTHONPATH=str(root/'src'),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR='/tmp/maexp-mpl',
                       XDG_CACHE_HOME='/tmp/maexp-cache')
    process = subprocess.Popen(
        command, cwd=root, env=environment, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True, close_fds=True)
    print('Collector PID:', process.pid)
    print('Output root:', output)
    print('Progress: collect_*/summary.json inside the output root')


if __name__ == '__main__':
    main()
