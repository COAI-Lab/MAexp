"""Shared comparison settings and accounting for planning and learned policies."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from helpers import write_fixture
from maexp.core.config import load_config


class ProtocolTests(unittest.TestCase):
    def test_astar_records_learned_navigation_reselection_separately(self):
        from maexp.runners.evaluation import evaluation_protocol
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_fixture(tmp, visualize=False))
            config['evaluation'] = dict(map_names=['fixture'], start_index=0, max_episodes=None)
            config['global_planner']['name'] = 'astar'
            config['policy'].update(name='vit_crossatt', params=dict(replan_interval=20, reached_radius=1.5))
            timing = evaluation_protocol(config, 'testset')['conditions']['policy_timing']
            self.assertFalse(timing['async_replan'])
            self.assertTrue(timing['navigation_reselection'])

    def test_fingerprint_distinguishes_async_from_fixed_decisions(self):
        from maexp.runners.evaluation import evaluation_protocol
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_fixture(tmp, visualize=False))
            config['evaluation'] = dict(map_names=['fixture'], start_index=0, max_episodes=None)
            config['policy'].update(name='voronoi', params=dict(replan_interval=20, reached_radius=1.5, async_replan=False))
            fixed = evaluation_protocol(config, 'testset')
            config['policy']['params']['async_replan'] = True
            self.assertNotEqual(fixed['sha256'], evaluation_protocol(config, 'testset')['sha256'])
            config['policy']['name'] = 'vit_crossatt'
            config['policy']['params'].pop('async_replan')
            self.assertEqual(fixed, evaluation_protocol(config, 'testset'))

    def test_astar_fingerprint_tracks_effective_navigation_grid(self):
        from maexp.runners.evaluation import evaluation_protocol
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_fixture(tmp, visualize=False))
            config['evaluation'] = dict(map_names=['fixture'], start_index=0, max_episodes=None)
            config['global_planner']['name'] = 'astar'
            config['policy'].update(name='voronoi', preprocessor=dict(
                origin=[0., 0.], shape=[30, 30], resolution=1., sharing='connected'))
            reference = evaluation_protocol(config, 'testset')
            for key, value in [('resolution', 2.), ('sharing', 'none')]:
                changed = deepcopy(config)
                changed['policy']['preprocessor'][key] = value
                self.assertNotEqual(reference['sha256'], evaluation_protocol(changed, 'testset')['sha256'])
            config['policy']['name'] = 'vit_crossatt'
            learned = evaluation_protocol(config, 'testset')
            config['policy']['preprocessor'] = dict(fit_map=True)
            self.assertEqual(learned, evaluation_protocol(config, 'testset'))
            grid = learned['conditions']['navigation_grids']['fixture']['grid']
            self.assertEqual(grid['sharing'], 'none')
            self.assertEqual(grid['resolution'], config['environment']['map_resolution'])

    def test_fingerprint_ignores_policy_and_output_but_tracks_comparison_conditions(self):
        from maexp.runners.evaluation import evaluation_protocol
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_fixture(tmp, visualize=False))
            config['evaluation'] = dict(map_names=['fixture'], start_index=0, max_episodes=None)
            config['policy']['params'] = dict(replan_interval=20, reached_radius=1.5)
            reference = evaluation_protocol(config, 'testset-hash')
            other = deepcopy(config)
            other['policy'].update(name='vit_crossatt', model=dict(checkpoint='/another/model.pt'))
            other['experiment']['output_dir'] = '/another/output'
            other['visualization']['enabled'] = True
            self.assertEqual(reference, evaluation_protocol(other, 'testset-hash'))
            for section, key, value in [('environment', 'max_steps', 100), ('environment', 'dt', .2),
                                        ('agents', 'sensor', dict(name='raycast_2d')),
                                        ('experiment', 'seed', 99)]:
                changed = deepcopy(config)
                changed[section][key] = value
                with self.subTest(key=key):
                    self.assertNotEqual(reference['sha256'], evaluation_protocol(changed, 'testset-hash')['sha256'])
            self.assertNotEqual(reference['sha256'], evaluation_protocol(config, 'other-testset')['sha256'])
            asset = Path(config['environment']['map_root']) / 'maze/fixture_boundary.npy'
            asset.write_bytes(asset.read_bytes() + b'changed')
            self.assertNotEqual(reference['sha256'], evaluation_protocol(config, 'testset-hash')['sha256'])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional PyTorch required')
    def test_all_four_policies_share_episode_selection_accounting_and_metrics(self):
        import torch
        from maexp.models.vit_crossatt import ViTCrossAttModel
        from maexp.runners.batch import run_batch
        from test_native_checkpoint import native_checkpoint
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = write_fixture(root, steps=2, visualize=False)
            values = yaml.safe_load(path.read_text())
            initial = [[5., 5., 0., 0.], [20., 20., 0., 0.], [5., 20., 0., 0.]]
            np.savez(root / 'cases.npz', text_set=[initial, initial], test_id=[0, 0])
            values['experiment']['mode'] = 'evaluate'
            values['agents'].update(count=3, initial_states=None, sensor=dict(name='raycast_2d', num_beams=36))
            values['evaluation'] = dict(testset='cases.npz', map_names=['fixture'])
            values['local_planner'] = dict(name='dwa')
            actor = ViTCrossAttModel()
            weights = {'actor.' + k: v.detach().numpy() for k, v in actor.state_dict().items()}
            checkpoint, _ = native_checkpoint(root, weights)
            protocols, rows = [], []
            for name in ('voronoi', 'apf', 'rrt', 'vit_crossatt'):
                values['policy'] = dict(name=name, params=dict(replan_interval=20, reached_radius=1.5))
                if name == 'vit_crossatt':
                    values['policy'].update(model=dict(checkpoint=str(checkpoint), device='cpu'),
                                            preprocessor=dict(fit_map=True))
                path.write_text(yaml.safe_dump(values))
                directory = run_batch(load_config(path))
                summary = json.loads((directory / 'summary.json').read_text())
                self.assertEqual((summary['processed'], summary['completed'], summary['failed']), (2, 2, 0))
                metadata = json.loads((directory / 'metadata.json').read_text())
                protocols.append(metadata['evaluation_protocol']['sha256'])
                episodes = [json.loads(line) for line in (directory / 'episodes.jsonl').read_text().splitlines()]
                rows.append([(e['index'], e['seed'], e['map_name'], e['initial_states'], sorted(e['summary']))
                             for e in episodes])
            self.assertEqual(len(set(protocols)), 1)
            for row in rows[1:]:
                self.assertEqual(rows[0], row)
