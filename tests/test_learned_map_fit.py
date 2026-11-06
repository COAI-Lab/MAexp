from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from cloud_helpers import cloud_batch
from helpers import write_fixture
from maexp.core.config import ConfigError, LEARNED_DEFAULTS, load_config


CHECKPOINT = Path(__file__).resolve().parents[1] / 'checkpoints/checkpoint_random'
HAS_TORCH = importlib.util.find_spec('torch') is not None


@unittest.skipUnless(HAS_TORCH, 'optional PyTorch is not installed')
class FittedMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)

    def preprocessor(self):
        from maexp.policies.preprocessors.vit_crossatt import ViTCrossAttPreprocessor
        settings = deepcopy(LEARNED_DEFAULTS['preprocessor'])
        settings['fit_map'] = True
        return ViTCrossAttPreprocessor(settings, 3, map_geometry={
            'bounds': [-50., 150., -20., 80.], 'resolution': 1.})

    def observation(self, step=0, episode=0):
        return cloud_batch([[[-19.5, 5.5]], [[70.5, 50.5]], [[110.5, 30.5]]],
                           obstacle_sets=[[[-24.5, 5.5]], [[65.5, 50.5]], [[105.5, 30.5]]],
                           positions=[[-20., 5., 0., 0.], [70., 50., 0., 0.], [110., 30., 0., 0.]],
                           step=step, episode=episode)

    def test_rectangular_negative_origin_map_transform_roundtrips_and_decodes_world_goals(self):
        from maexp.policies.preprocessors.vit_crossatt import decode_goals
        prep = self.preprocessor()
        world = np.array([[-50., -20.], [150., 80.], [20., 30.], [180., -30.]])
        model = prep.world_to_model(world)
        np.testing.assert_allclose(model[:2], [[0., 0.], [125., 125.]])
        np.testing.assert_allclose(prep.model_to_world(model), world)
        logits = np.zeros((3, 68), dtype=np.float32)
        logits[:, 63] = 10.
        states = np.array([[20., 30., 0., 0.]] * 3, dtype=np.float32)
        goals, _ = decode_goals(logits, states, world_per_cell=prep.world_per_cell)
        expected = states[:, :2] + np.array([54.6875*1.6, 54.6875*.8])
        np.testing.assert_allclose(goals, expected)

    def test_resize_then_center_keeps_private_history_and_observation_coordinates(self):
        prep = self.preprocessor()
        observation = self.observation()
        before = observation['agents'][0].free_points.copy()
        result = prep.process(observation)
        self.assertEqual(prep.history.shape, (200, 100))
        self.assertEqual(result.images.shape, (3, 3, 128, 128))
        self.assertTrue(np.isfinite(result.images).all())
        raw = result.images * np.array([.4430, .3323, .7], dtype=np.float32)[None, :, None, None]
        raw += np.array([.0474, .171, .0007], dtype=np.float32)[None, :, None, None]
        # A one-cell wall survives horizontal reduction and vertical enlargement,
        # close to the centered vehicle, without filling the map with obstacles.
        self.assertGreater(float(raw[0, 1, 55:75, 55:75].max()), .2)
        self.assertLess(float(raw[0, 1, 55:75, 55:75].mean()), .2)
        self.assertTrue(prep.history.free[0, 30, 25])
        self.assertFalse(prep.history.free[0, 120, 70])
        np.testing.assert_array_equal(observation['agents'][0].free_points, before)
        np.testing.assert_array_equal(result.states, [f.state for f in observation['agents']])
        prep.process(self.observation(step=1))
        with self.assertRaisesRegex(ValueError, 'monotonically'):
            prep.process(self.observation(step=0))
        prep.process(cloud_batch([[], [], []], positions=[f.state.tolist() for f in observation['agents']], episode=1))
        self.assertFalse(prep.history.obstacles.any())

    def test_map_fit_requires_explicit_geometry(self):
        from maexp.policies.preprocessors.vit_crossatt import ViTCrossAttPreprocessor
        settings = deepcopy(LEARNED_DEFAULTS['preprocessor'])
        settings['fit_map'] = True
        with self.assertRaisesRegex(ValueError, 'geometry'):
            ViTCrossAttPreprocessor(settings, 3)

    def test_boundary_and_collided_outside_agents_keep_finite_images_and_world_states(self):
        prep = self.preprocessor()
        positions = [[150., 80., 0., 0.], [-50., -20., 0., 0.], [151., 81., 0., 0.]]
        observation = cloud_batch([[], [], []], positions=positions, collided=[True, False, True])
        result = prep.process(observation)
        self.assertEqual(result.images.shape, (3, 3, 128, 128))
        self.assertTrue(np.isfinite(result.images).all())
        np.testing.assert_array_equal(result.states, positions)
        self.assertFalse(prep.history.free[0].any())
        self.assertFalse(prep.history.free[2].any())

    def test_ray_cells_extra_boundary_strip_is_filtered_without_changing_observation(self):
        from maexp.policies.preprocessors.vit_crossatt import ViTCrossAttPreprocessor
        settings = deepcopy(LEARNED_DEFAULTS['preprocessor'])
        settings['fit_map'] = True
        # Float32-derived map edges can make the sensor allocate94 cells while
        # the known map's true native width is93. Its last centers are outside.
        prep = ViTCrossAttPreprocessor(settings, 3, map_geometry={
            'bounds': [-.050000000745, 9.25, -.050000000745, 9.25], 'resolution': .1})
        observation = cloud_batch([[[9.3, 4.6], [9.2, 4.6]], [], []],
                                  obstacle_sets=[[[9.3, 4.7]], [], []],
                                  positions=[[9.225, 4.6, 0., 0.], [2., 2., 0., 0.], [3., 3., 0., 0.]],
                                  collided=[True, False, False])
        before = observation['agents'][0].free_points.copy()
        result = prep.process(observation)
        self.assertTrue(np.isfinite(result.images).all())
        self.assertTrue(prep.history.free[0, 92, 46])
        self.assertFalse(prep.history.obstacles[0].any())
        np.testing.assert_array_equal(observation['agents'][0].free_points, before)

    def test_collided_sensor_outside_minimum_does_not_paint_a_phantom_vehicle_strip(self):
        from maexp.policies.preprocessors.vit_crossatt import ViTCrossAttPreprocessor
        settings = deepcopy(LEARNED_DEFAULTS['preprocessor'])
        settings['fit_map'] = True
        prep = ViTCrossAttPreprocessor(settings, 3, map_geometry={
            'bounds': [0., 10., 0., 10.], 'resolution': .1})
        result = prep.process(cloud_batch([[], [], []], positions=[[-1., 5., 0., 0.],
                                                                  [2., 2., 0., 0.], [3., 3., 0., 0.]],
                                          collided=[True, False, False]))
        raw_location = result.images[0, 2] * .7 + .0007
        self.assertLess(float(raw_location.max()), .1)

    def test_fixed_testset_cross_scene_batch_logs_model_and_per_map_transform(self):
        from maexp.runners.evaluation import run_evaluation
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_fixture(root, steps=2, visualize=False)
            maps = root / 'maps/indoor'
            maps.mkdir()
            for source in (root / 'maps/maze').glob('fixture_*.npy'):
                points = np.load(source)
                np.save(maps / source.name, points)
                np.save(maps / source.name.replace('fixture_', 'shifted_'), points + [100., 200., 0.])
            states = np.array([[5., 5., 0., 0.], [20., 20., 0., 0.], [5., 20., 0., 0.]])
            np.savez(root/'cases.npz', text_set=np.stack([states, states+[100., 200., 0., 0.]]), test_id=[0, 1])
            values = yaml.safe_load(path.read_text())
            values['environment'].update(scene='indoor')
            values['agents'].update(count=3, initial_states=None)
            values['policy'] = {'name': 'vit_crossatt', 'model': {'checkpoint': str(CHECKPOINT)},
                                'preprocessor': {'fit_map': True}}
            values['local_planner'] = {'name': 'dwa'}
            values['global_planner'] = {'name': 'astar'}
            values['experiment']['mode'] = 'evaluate'
            values['evaluation'] = {'testset': 'cases.npz', 'map_names': ['fixture', 'shifted']}
            path.write_text(yaml.safe_dump(values))
            config = load_config(path)
            console = io.StringIO()
            with redirect_stdout(console):
                output = run_evaluation(config)
            summary = json.loads((output/'summary.json').read_text())
            self.assertEqual((summary['completed'], summary['failed']), (2, 0))
            self.assertIn('training_scene=random3', console.getvalue())
            self.assertIn('runtime_scene=indoor', console.getvalue())
            self.assertIn('checkpoint-', console.getvalue())
            metadata = json.loads((output/'metadata.json').read_text())
            self.assertEqual(metadata['policy_model']['training_scene'], 'random3')
            self.assertTrue(metadata['maps']['fixture']['policy_input']['fit_map'])
            self.assertNotEqual(metadata['maps']['fixture']['policy_input']['world_bounds'],
                                metadata['maps']['shifted']['policy_input']['world_bounds'])
            native = metadata['maps']['shifted']['navigation_grid']
            self.assertEqual(native['shape'], [31, 31])
            self.assertEqual(native['resolution'], 1.)
            self.assertEqual(native['origin'], [99.5, 199.5])
            self.assertEqual(native['sharing'], 'none')
            self.assertFalse((output/'episodes').exists())


class FittedConfigTests(unittest.TestCase):
    def test_nonunit_indoor_grid_accepts_random_weights_and_rejects_bad_fit_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_fixture(directory, visualize=False)
            values = yaml.safe_load(path.read_text())
            values['agents'].update(count=3, initial_states=None)
            values['environment']['map_resolution'] = .1
            values['policy'] = {'name': 'vit_crossatt', 'model': {'checkpoint': str(CHECKPOINT)},
                                'preprocessor': {'fit_map': True}}
            values['local_planner'] = {'name': 'dwa'}
            path.write_text(yaml.safe_dump(values))
            self.assertTrue(load_config(path)['policy']['preprocessor']['fit_map'])
            values['policy']['preprocessor']['fit_map'] = 'true'
            path.write_text(yaml.safe_dump(values))
            with self.assertRaises(ConfigError):
                load_config(path)
