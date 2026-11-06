import tempfile
import unittest
from pathlib import Path

from maexp.core.config import ConfigError, load_config


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.maps = self.root / 'maps' / 'maze'
        self.maps.mkdir(parents=True)
        import numpy as np
        for part in ['freespace', 'obstacles', 'boundary']:
            np.save(self.maps / ('fixture_' + part + '.npy'), [[0., 0., 0.]])

    def load(self, extra=''):
        config = self.root / 'experiment.yaml'
        config.write_text('experiment:\n  mode: simulate\n  output_dir: results\nenvironment:\n  map_root: maps\n  map_name: fixture\n' + extra)
        return load_config(config)

    def test_paths_are_relative_to_yaml_and_defaults_are_visible(self):
        config = self.load()
        self.assertEqual(config['environment']['map_root'], str(self.root / 'maps'))
        self.assertEqual(config['experiment']['output_dir'], str(self.root / 'results'))
        self.assertEqual(config['visualization']['save_every_n_steps'], 1)

    def test_cuda_environment_requires_raycast_and_valid_device(self):
        config = self.load('runtime:\n  simulation_device: cuda\nagents:\n  sensor:\n    name: raycast_2d\n')
        self.assertEqual(config['runtime']['simulation_device'], 'cuda')
        for extra in ['runtime:\n  simulation_device: invalid\n',
                      'runtime:\n  simulation_device: cuda\nagents:\n  sensor:\n    name: legacy\n']:
            with self.subTest(extra=extra), self.assertRaises(ConfigError):
                self.load(extra)

    def test_new_sensor_mode_and_video_are_explicit_and_validated(self):
        config = self.load('agents:\n  sensor:\n    name: raycast_2d\n    free_space: ray_cells\nvisualization:\n  video:\n    enabled: true\n    fps: 10\n')
        self.assertEqual(config['agents']['sensor']['free_space'], 'ray_cells')
        for text in ['agents:\n  sensor:\n    name: raycast_2d\n    free_space: fill_everything\n',
                     'visualization:\n  enabled: false\n  video:\n    enabled: true\n',
                     'visualization:\n  video:\n    fps: 0\n']:
            with self.subTest(text=text), self.assertRaises(ConfigError):
                self.load(text)

    def test_scene_families_and_path_traversal(self):
        import shutil
        for scene in ['random3', 'indoor', 'outdoor']:
            shutil.copytree(self.maps, self.maps.parent / scene)
            path = self.root / 'scene.yaml'
            path.write_text('environment:\n  scene: ' + scene + '\n  map_root: maps\n  map_name: fixture\n')
            self.assertEqual(load_config(path)['environment']['scene'], scene)
        path.write_text('environment:\n  scene: ../maze\n  map_root: maps\n  map_name: fixture\n')
        with self.assertRaises(ConfigError):
            load_config(path)

    def test_duplicate_keys_are_rejected(self):
        path = self.root / 'duplicate.yaml'
        path.write_text('experiment:\n  seed: 4\n  seed: 5\n')
        with self.assertRaises(ConfigError):
            load_config(path)

    def test_unknown_nested_fields_are_rejected(self):
        with self.assertRaisesRegex(ConfigError, 'visualization'):
            self.load('visualization:\n  save_every_n_step: 1\n')

    def test_nonfinite_values_and_boolean_counts_are_rejected(self):
        for text in ['agents:\n  count: true\n', 'agents:\n  lidar_range: .nan\n', 'visualization:\n  save_every_n_steps: 0\n']:
            with self.subTest(text=text), self.assertRaises(ConfigError):
                self.load(text)

    def test_missing_maps_fail_without_creating_output(self):
        (self.maps / 'fixture_boundary.npy').unlink()
        with self.assertRaises(ConfigError):
            self.load()
        self.assertFalse((self.root / 'results').exists())

    def test_unimplemented_training_mode_is_explicit(self):
        path = self.root / 'train.yaml'
        path.write_text('experiment:\n  mode: train_rl\n')
        with self.assertRaisesRegex(ConfigError, 'simulate'):
            load_config(path)
