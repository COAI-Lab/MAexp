from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from helpers import write_fixture
from maexp.core.config import ExperimentConfig, load_config
from maexp.runners.evaluation import _episode_summary, load_testset, run_evaluation
from maexp.runners.simulation import run_simulation


class TestsetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'cases.npz'
        self.states = np.array([[[5., 5., 0., .2], [20., 20., 0., -.2]],
                                [[6., 5., 0., .3], [21., 20., 0., -.3]]])

    def save(self, states=None, ids=None):
        np.savez(self.path, text_set=self.states if states is None else states,
                 test_id=np.array([1, 0]) if ids is None else ids)

    def test_load_preserves_states_and_explicit_map_ids(self):
        self.save(ids=np.array([[1.], [0.]]))
        states, ids = load_testset(self.path, 2, ['fixture', 'second'])
        self.assertEqual(states.dtype, np.float32)
        self.assertEqual(ids.dtype, np.int64)
        np.testing.assert_array_equal(states, self.states.astype(np.float32))
        np.testing.assert_array_equal(ids, [1, 0])

    def test_rejects_invalid_shapes_values_and_types(self):
        malformed = [
            (self.states[:, :, :3], [0, 1]), (self.states[:1], [0, 1]),
            (self.states[:0], []), (self.states, [0]),
            (self.states, [-1, 0]), (self.states, [0, 2]),
            (self.states, [0., .5]), (self.states, [0., np.nan]),
            (self.states, [True, False]), (self.states, ['0', '1']),
            (self.states, [[0, 1]]), (self.states.astype(str), [0, 1]),
            (self.states.astype(bool), [0, 1]),
            (np.full_like(self.states, np.nan), [0, 1]),
            (np.full_like(self.states, 1.e100), [0, 1]),
        ]
        for states, ids in malformed:
            with self.subTest(shape=np.shape(states), ids=ids):
                self.save(states, np.asarray(ids))
                with self.assertRaises(ValueError):
                    load_testset(self.path, 2, ['fixture', 'second'])

    def test_missing_keys_and_pickled_arrays_are_rejected(self):
        np.savez(self.path, wrong=self.states)
        with self.assertRaises(ValueError):
            load_testset(self.path, 2, ['fixture'])
        self.save(states=np.asarray(self.states, dtype=object))
        with self.assertRaises(ValueError):
            load_testset(self.path, 2, ['fixture', 'second'])

    def test_old_and_new_torch_load_receive_supported_keywords(self):
        path = self.path.with_suffix('.pt')
        path.write_bytes(b'fixture')
        calls = []

        def old_load(source, map_location=None):
            calls.append((map_location, None))
            return {'text_set': self.states, 'test_id': np.array([1, 0])}

        def new_load(source, map_location=None, *, weights_only=False):
            calls.append((map_location, weights_only))
            return {'text_set': self.states, 'test_id': np.array([1, 0])}

        for loader in (old_load, new_load):
            with patch.dict('sys.modules', {'torch': SimpleNamespace(load=loader)}):
                load_testset(path, 2, ['fixture', 'second'])
        self.assertEqual(calls, [('cpu', None), ('cpu', True)])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = load_config(write_fixture(self.root, steps=2, visualize=False))
        for source in (self.root / 'maps/maze').glob('fixture_*.npy'):
            shutil.copyfile(source, source.with_name(source.name.replace('fixture_', 'second_')))
        self.states = np.array([[[5., 5., 0., .2], [20., 20., 0., -.2]],
                                [[6., 5., 0., .3], [21., 20., 0., -.3]]], dtype=np.float32)
        self.dataset = self.root / 'cases.npz'
        np.savez(self.dataset, text_set=self.states, test_id=[1, 0])
        self.config['experiment']['mode'] = 'evaluate'
        self.config['evaluation'] = {'testset': str(self.dataset), 'map_names': ['fixture', 'second'],
                                     'start_index': 0, 'max_episodes': None}

    def records(self, directory):
        return [json.loads(line) for line in (directory / 'episodes.jsonl').read_text().splitlines()]

    def test_two_real_episodes_preserve_map_order_poses_seeds_and_headless_settings(self):
        directory = run_evaluation(self.config)
        records = self.records(directory)
        self.assertTrue(directory.name.startswith('eval_'))
        self.assertEqual([row['map_name'] for row in records], ['second', 'fixture'])
        self.assertEqual([row['index'] for row in records], [0, 1])
        for index, row in enumerate(records):
            self.assertEqual(row['status'], 'completed')
            self.assertIsNone(row['run_dir'])
            self.assertEqual(row['seed'], 4 + index)
            np.testing.assert_array_equal(row['initial_states'], self.states[index])
            self.assertEqual(len(row['summary']['reward_totals']), 2)
            self.assertEqual(len(row['summary']['path_length_per_agent']), 2)
            np.testing.assert_allclose(row['summary']['path_length_per_agent'], [.005, .005], atol=1.e-6)
            self.assertIsNone(row['summary']['first_step_over_95'])
        self.assertEqual(list(directory.rglob('*.png')), [])
        self.assertEqual(list(directory.rglob('*.mp4')), [])
        self.assertEqual({p.name for p in directory.iterdir()}, {
            'config.original.yaml', 'config.resolved.yaml', 'metadata.json', 'episodes.jsonl', 'summary.json'})
        summary = json.loads((directory / 'summary.json').read_text())
        self.assertEqual((summary['completed'], summary['failed'], summary['total']), (2, 0, 2))
        self.assertEqual(summary['status'], 'completed')
        self.assertEqual(summary['success_rate_95'], 0.)
        metadata = json.loads((directory / 'metadata.json').read_text())
        self.assertEqual(metadata['testset_sha256'], hashlib.sha256(self.dataset.read_bytes()).hexdigest())
        self.assertIn('package_source_sha256', metadata['provenance'])
        self.assertEqual(set(metadata['maps']), {'fixture', 'second'})
        for name, info in metadata['maps'].items():
            self.assertEqual(info['scene'], 'maze')
            self.assertIn('map_normalization', info)
            for path, digest in info['map_sha256'].items():
                self.assertEqual(digest, hashlib.sha256(Path(path).read_bytes()).hexdigest())
        self.assertTrue((directory / 'config.original.yaml').is_file())
        self.assertTrue((directory / 'config.resolved.yaml').is_file())

    def test_live_metrics_equal_historical_step_log_reduction_with_or_without_debug_logs(self):
        baseline = deepcopy(dict(self.config))
        baseline.pop('evaluation')
        baseline['experiment'].update(mode='simulate', output_dir=str(self.root / 'baseline'))
        baseline['environment']['map_name'] = 'second'
        baseline['agents']['initial_states'] = self.states[0].tolist()
        original = run_simulation(ExperimentConfig(baseline, self.config.source, self.config.original_text))
        expected = _episode_summary(original, 2)
        expected.pop('run_dir')
        self.config['evaluation']['max_episodes'] = 1
        for debug in (False, True):
            self.config['evaluation']['save_step_logs'] = debug
            directory = run_evaluation(self.config)
            row = self.records(directory)[0]
            self.assertEqual(row['summary'], expected)
            logs = list(directory.rglob('*.jsonl'))
            self.assertEqual(len(logs), 2 if debug else 1)
            if debug:
                step_log = directory / row['step_log']
                self.assertEqual(step_log.parent.name, 'step_logs')
                self.assertEqual(step_log.read_text(), (original / 'steps.jsonl').read_text())
            self.assertFalse((directory / 'episodes').exists())

    def test_visualization_uses_one_flat_folder_per_episode(self):
        self.config['evaluation']['max_episodes'] = 1
        self.config['visualization'].update(enabled=True, save_on_reset=True, save_every_n_steps=2)
        directory = run_evaluation(self.config)
        row = self.records(directory)[0]
        visualizations = directory / 'visualizations/episode_000000_mapsecond'
        self.assertEqual(row['visualization_dir'], str(visualizations.relative_to(directory)))
        self.assertEqual({p.name for p in visualizations.iterdir()}, {'step_000000.png', 'step_000002.png'})
        self.assertFalse((directory / 'episodes').exists())
        self.assertEqual(row['summary']['frames'], 2)

    def test_evaluation_video_is_beside_flat_frames_and_has_the_same_frame_count(self):
        if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
            self.skipTest('optional ffmpeg/ffprobe are required')
        self.config['evaluation']['max_episodes'] = 1
        self.config['visualization'].update(enabled=True, save_on_reset=True, save_every_n_steps=2)
        self.config['visualization']['video'].update(enabled=True, fps=10.)
        directory = run_evaluation(self.config)
        row = self.records(directory)[0]
        self.assertEqual(row['status'], 'completed', row.get('error'))
        movie = directory / row['summary']['video']
        self.assertEqual(movie.parent, directory / row['visualization_dir'])
        self.assertEqual({p.name for p in movie.parent.iterdir()}, {
            'step_000000.png', 'step_000002.png', 'exploration.mp4'})
        probe = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                                '-show_entries', 'stream=nb_read_frames', '-of', 'json', str(movie)],
                               capture_output=True, text=True, check=True)
        self.assertEqual(int(json.loads(probe.stdout)['streams'][0]['nb_read_frames']), row['summary']['frames'])

    def test_consolidated_provenance_does_not_silently_replace_changed_map_hashes(self):
        np.savez(self.dataset, text_set=self.states, test_id=[0, 0])
        count = [0]

        def change_map_between_episodes(config, **kwargs):
            count[0] += 1
            if count[0] == 2:
                path = self.root / 'maps/maze/fixture_boundary.npy'
                np.save(path, np.concatenate([np.load(path), [[-1., -1., 0.]]]))
            return run_simulation(config, **kwargs)

        original = hashlib.sha256((self.root / 'maps/maze/fixture_boundary.npy').read_bytes()).hexdigest()
        with patch('maexp.runners.evaluation.run_simulation', side_effect=change_map_between_episodes):
            directory = run_evaluation(self.config)
        rows = self.records(directory)
        self.assertEqual([row['status'] for row in rows], ['completed', 'failed'])
        self.assertIn('changed', rows[1]['error'])
        metadata = json.loads((directory / 'metadata.json').read_text())
        self.assertEqual(metadata['maps']['fixture']['map_sha256'][str(self.root / 'maps/maze/fixture_boundary.npy')], original)

    def test_final_failure_is_flushed_and_interrupts_are_not_swallowed(self):
        self.config['evaluation'].update(max_episodes=1)
        with patch('maexp.runners.evaluation.run_simulation', side_effect=ValueError('last failure')):
            directory = run_evaluation(self.config)
        self.assertEqual(self.records(directory)[0]['status'], 'failed')
        summary = json.loads((directory / 'summary.json').read_text())
        self.assertEqual((summary['failed'], summary['processed'], summary['status']), (1, 1, 'completed'))
        with patch('maexp.runners.evaluation.run_simulation', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                run_evaluation(self.config)

    def test_metrics_use_actual_rewards_paths_and_strict_coverage_thresholds(self):
        run_dir = self.root / 'metric_fixture'
        run_dir.mkdir()
        (run_dir / 'summary.json').write_text(json.dumps({'coverage': .96, 'physical_steps': 3}))
        rows = [
            {'step': 0, 'states': [[0, 0, 0, 0], [1, 1, 0, 0]], 'rewards': [0, 0], 'coverage': .85},
            {'step': 1, 'states': [[3, 4, 0, 0], [1, 2, 0, 0]], 'rewards': [1, -2], 'coverage': .90},
            {'step': 2, 'states': [[3, 4, 0, 0], [1, 4, 0, 0]], 'rewards': [3, 1], 'coverage': .95},
            {'step': 3, 'states': [[3, 4, 0, 0], [1, 4, 0, 0]], 'rewards': [-1, 2], 'coverage': .96},
        ]
        (run_dir / 'steps.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        metrics = _episode_summary(run_dir, 2)
        self.assertEqual(metrics['reward_totals'], [3., 1.])
        self.assertEqual(metrics['total_reward'], 4.)
        self.assertEqual(metrics['path_length_per_agent'], [5., 3.])
        self.assertEqual(metrics['first_step_over_85'], 1)
        self.assertEqual(metrics['first_step_over_95'], 3)
        self.assertTrue(metrics['success_95'])

    def test_window_selects_dataset_indices_without_reseeding_from_zero(self):
        self.config['evaluation'].update(start_index=1, max_episodes=1)
        directory = run_evaluation(self.config)
        rows = self.records(directory)
        self.assertEqual([row['index'] for row in rows], [1])
        self.assertEqual(rows[0]['seed'], 5)

    def test_failure_continues_and_final_case_is_in_progress_summary(self):
        count = [0]

        def first_fails(config, **kwargs):
            count[0] += 1
            if count[0] == 1:
                raise RuntimeError('fixture failure')
            root = Path(config['experiment']['output_dir'])
            partial = json.loads((root / 'summary.json').read_text())
            self.assertEqual((partial['completed'], partial['failed']), (0, 1))
            return run_simulation(config, **kwargs)

        with patch('maexp.runners.evaluation.run_simulation', side_effect=first_fails):
            directory = run_evaluation(self.config)
        rows = self.records(directory)
        self.assertEqual([row['status'] for row in rows], ['failed', 'completed'])
        self.assertIn('fixture failure', rows[0]['error'])
        summary = json.loads((directory / 'summary.json').read_text())
        self.assertEqual((summary['completed'], summary['failed'], summary['processed']), (1, 1, 2))
        self.assertEqual(summary['status'], 'completed')

    def test_invalid_data_and_windows_create_no_output_directory(self):
        for changes in ({'start_index': 2}, {'start_index': -1}, {'max_episodes': 0}, {'max_episodes': 3}):
            with self.subTest(changes=changes):
                self.config['evaluation'].update(start_index=0, max_episodes=None)
                self.config['evaluation'].update(changes)
                with self.assertRaises(ValueError):
                    run_evaluation(self.config)
                self.assertFalse((self.root / 'results').exists())
        self.config['evaluation'].update(start_index=0, max_episodes=1)
        np.savez(self.dataset, text_set=self.states, test_id=[0, -1])
        with self.assertRaises(ValueError):
            run_evaluation(self.config)
        self.assertFalse((self.root / 'results').exists())


if __name__ == '__main__':
    unittest.main()
