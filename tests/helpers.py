from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from maexp.core.config import DEFAULTS


def write_fixture(directory, steps=4, visualize=True):
    directory = Path(directory)
    maps = directory / 'maps' / 'maze'
    maps.mkdir(parents=True, exist_ok=True)
    grid = np.array([[x, y, 0.] for x in range(31) for y in range(31)])
    edge = (grid[:, 0] == 0) | (grid[:, 0] == 30) | (grid[:, 1] == 0) | (grid[:, 1] == 30)
    for part, points in [('freespace', grid[~edge]), ('obstacles', grid[edge]), ('boundary', grid[edge])]:
        np.save(maps / ('fixture_' + part + '.npy'), points)
    config = deepcopy(DEFAULTS)
    config['environment'].update(map_root='maps', map_name='fixture', max_steps=steps, termination_coverage=1.)
    config['experiment']['output_dir'] = 'results'
    config['agents'].update(count=2, initial_states=[[5., 5., 0., 0.], [20., 20., 0., 0.]], lidar_range=3.)
    config['visualization'].update(enabled=visualize, dpi=60, width=5., height=4.)
    path = directory / 'experiment.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    return path
