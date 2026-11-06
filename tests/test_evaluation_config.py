from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml

from maexp.core.config import ConfigError, load_config
from helpers import write_fixture


class EvaluationConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.path = write_fixture(self.root, steps=1, visualize=False)
        np.savez(self.root / 'cases.npz', text_set=[[[5., 5., 0., 0.], [20., 20., 0., 0.]]], test_id=[0])
        self.values = yaml.safe_load(self.path.read_text())
        self.values['experiment']['mode'] = 'evaluate'
        self.values['evaluation'] = {'testset': 'cases.npz', 'map_names': ['fixture']}

    def load(self, values):
        self.path.write_text(yaml.safe_dump(values))
        return load_config(self.path)

    def test_evaluation_paths_defaults_and_each_map_asset_are_validated(self):
        config = self.load(self.values)
        self.assertEqual(config['evaluation']['testset'], str(self.root / 'cases.npz'))
        self.assertEqual(config['evaluation']['start_index'], 0)
        self.assertIsNone(config['evaluation']['max_episodes'])
        self.assertIs(config['evaluation']['save_step_logs'], False)
        self.values['evaluation']['map_names'].append('missing')
        with self.assertRaisesRegex(ConfigError, 'missing_freespace'):
            self.load(self.values)
        self.assertFalse((self.root / 'results').exists())

    def test_bad_windows_map_names_and_paths_fail_before_output(self):
        for field, value in [('start_index', -1), ('start_index', True), ('max_episodes', 0),
                             ('max_episodes', 1.5), ('map_names', []), ('map_names', ['../fixture']),
                             ('map_names', ['fixture', 'fixture']), ('testset', 'missing.pt'),
                             ('testset', None), ('unknown', 1), ('save_step_logs', 'false')]:
            values = deepcopy(self.values)
            values['evaluation'][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ConfigError):
                self.load(values)
        self.assertFalse((self.root / 'results').exists())

    def test_simulation_does_not_accept_an_unused_evaluation_block(self):
        self.values['experiment']['mode'] = 'simulate'
        with self.assertRaisesRegex(ConfigError, 'evaluation'):
            self.load(self.values)

    def test_cli_dispatches_evaluation_without_images_or_video(self):
        self.load(self.values)
        environment = dict(os.environ)
        environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[1] / 'src')
        result = subprocess.run([sys.executable, '-m', 'maexp', '--config', str(self.path)],
                                cwd=str(Path(__file__).resolve().parents[1]), env=environment,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('evaluate', result.stdout.lower())
        summaries = list((self.root / 'results').glob('eval_*/summary.json'))
        self.assertEqual(len(summaries), 1)
        self.assertEqual(list((self.root / 'results').rglob('*.png')), [])
        self.assertEqual(list((self.root / 'results').rglob('*.mp4')), [])
