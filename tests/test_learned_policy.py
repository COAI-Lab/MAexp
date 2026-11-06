from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from cloud_helpers import cloud_batch
from helpers import write_fixture
from maexp.agents.vehicle import VehicleSpec
from maexp.core.config import ConfigError, load_config


CHECKPOINT = Path(__file__).resolve().parents[1] / 'checkpoints/checkpoint_maze'
RANDOM_CHECKPOINT = CHECKPOINT.parent / 'checkpoint_random'
HAS_TORCH = importlib.util.find_spec('torch') is not None


class CheckpointTests(unittest.TestCase):
    def test_random_checkpoint_reuses_actor_shapes_and_records_its_training_scene(self):
        from maexp.models.checkpoint import read_checkpoint
        maze, _ = read_checkpoint(CHECKPOINT)
        random, metadata = read_checkpoint(RANDOM_CHECKPOINT)
        self.assertEqual(metadata['training_scene'], 'random3')
        self.assertEqual({key: value.shape for key, value in random.items()},
                         {key: value.shape for key, value in maze.items()})
        self.assertFalse(np.array_equal(random['patch_embed.proj.weight'], maze['patch_embed.proj.weight']))

    def test_real_checkpoint_extracts_weights_without_loading_legacy_training_classes(self):
        from maexp.models.checkpoint import read_checkpoint
        weights, metadata = read_checkpoint(CHECKPOINT)
        self.assertEqual(len(weights), 188)
        self.assertEqual(weights['patch_embed.proj.weight'].shape, (128, 3, 16, 16))
        self.assertEqual(weights['pos_embed'].shape, (1, 67, 128))
        self.assertEqual(weights['to_local_point.2.weight'].shape, (4, 64))
        self.assertEqual(metadata['architecture'], 'vit_crossatt')
        self.assertEqual(metadata['training_num_agents'], 3)
        self.assertEqual(len(metadata['checkpoint_sha256']), 64)

    def test_checkpoint_directory_must_have_one_unambiguous_checkpoint(self):
        from maexp.models.checkpoint import resolve_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                resolve_checkpoint(root)
            (root / 'checkpoint-1').write_bytes(b'fixture')
            (root / 'checkpoint-2').write_bytes(b'fixture')
            with self.assertRaisesRegex(ValueError, 'one|ambiguous'):
                resolve_checkpoint(root)


class LearnedConfigTests(unittest.TestCase):
    def test_random_profile_allows_other_weights_and_keeps_reference_parameters(self):
        path = CHECKPOINT.parents[1] / 'configs/evaluation/vit_crossatt_random3_map71.yaml'
        config = load_config(path)
        self.assertEqual(config['environment']['scene'], 'random3')
        self.assertEqual(config['environment']['max_steps'], 900)
        self.assertEqual(config['environment']['communication_range'], 8000.)
        self.assertEqual(config['agents']['max_speed'], 6.)
        self.assertEqual(config['agents']['lidar_range'], 12.)
        self.assertEqual(config['policy']['params']['replan_interval'], 30)
        self.assertEqual(config['local_planner']['params']['multi_para'], 4.)
        self.assertEqual(config['local_planner']['params']['prediction_steps'], 5)
        self.assertEqual(config['global_planner']['name'], 'none')
        self.assertEqual(config['visualization']['save_every_n_steps'], 5)
        self.assertTrue(config['visualization']['video']['enabled'])
        self.assertEqual(config['evaluation']['map_names'], ['map'+str(i) for i in range(71, 81)])
        with tempfile.TemporaryDirectory() as directory:
            values = deepcopy(dict(config))
            values['policy']['model']['checkpoint'] = str(CHECKPOINT)
            other = Path(directory) / 'mismatched.yaml'
            other.write_text(yaml.safe_dump(values))
            transferred = load_config(other)
            self.assertEqual(transferred['environment']['scene'], 'random3')
            self.assertIn('checkpoint_maze', transferred['policy']['model']['checkpoint'])

    def test_profile_is_registered_and_paths_resolve_without_importing_torch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_fixture(directory, visualize=False)
            values = yaml.safe_load(path.read_text())
            values['agents'].update(count=3, initial_states=None)
            values['policy'] = {'name': 'vit_crossatt', 'model': {'checkpoint': str(CHECKPOINT)}}
            values['local_planner'] = {'name': 'dwa'}
            path.write_text(yaml.safe_dump(values))
            config = load_config(path)
            self.assertEqual(config['policy']['preprocessor']['sharing'], 'none')
            self.assertEqual(config['policy']['params']['replan_interval'], 20)
            self.assertTrue(Path(config['policy']['model']['checkpoint']).is_absolute())
            for changes in [('agents', 'count', 2),
                            ('policy.model', 'device', 'invalid'),
                            ('policy.preprocessor', 'sharing', 'connected'),
                            ('policy.preprocessor', 'shape', [124, 125]),
                            ('policy.preprocessor', 'resolution', .5)]:
                malformed = deepcopy(dict(config))
                section, key, value = changes
                target = malformed
                for part in section.split('.'):
                    target = target[part]
                target[key] = value
                path.write_text(yaml.safe_dump(malformed))
                with self.subTest(changes=changes), self.assertRaises(ConfigError):
                    load_config(path)


@unittest.skipUnless(HAS_TORCH, 'optional PyTorch is not installed')
class LearnedInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)

    def settings(self):
        from maexp.core.config import LEARNED_DEFAULTS
        return deepcopy(LEARNED_DEFAULTS)

    def test_random_actor_infers_finite_goals_with_existing_policy_and_preprocessor(self):
        from maexp.policies.factory import build_policy
        config = self.settings()
        config['model']['checkpoint'] = str(RANDOM_CHECKPOINT)
        policy = build_policy(config, 3, 4, vehicle_spec=VehicleSpec())
        decision = policy.act(self.observation())
        self.assertEqual(decision.values.shape, (3, 2))
        self.assertTrue(np.isfinite(decision.values).all())
        self.assertEqual(policy.provenance['training_scene'], 'random3')

    def observation(self, step=0, episode=0, links=None):
        return cloud_batch([[[21., 22.]], [[81., 82.]], [[51., 52.]]],
                           obstacle_sets=[[[18., 22.]], [[78., 82.]], [[48., 52.]]],
                           positions=[[20., 20., 0., 0.], [80., 80., 0., 0.], [50., 50., 0., 0.]],
                           links=links if links is not None else [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
                           step=step, episode=episode)

    def test_model_weights_are_complete_and_bad_keys_or_shapes_fail(self):
        from maexp.models.checkpoint import read_checkpoint, load_actor
        from maexp.models.vit_crossatt import ViTCrossAttModel
        weights, _ = read_checkpoint(CHECKPOINT)
        model, metadata = load_actor(CHECKPOINT, 'cpu')
        self.assertEqual(metadata['actor_tensor_count'], len(model.state_dict()))
        self.assertIn('mixer.hyper_w_1.weight', metadata['ignored_training_keys'])
        for bad in ('missing', 'shape', 'unexpected'):
            changed = dict(weights)
            if bad == 'missing':
                changed.pop('patch_embed.proj.weight')
            elif bad == 'shape':
                changed['patch_embed.proj.weight'] = np.zeros((1,), dtype=np.float32)
            else:
                changed['unknown.weight'] = np.zeros((1,), dtype=np.float32)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ViTCrossAttModel().load_actor_weights(changed)

    def test_adapter_keeps_own_history_and_centers_only_network_images(self):
        from maexp.policies.preprocessors.vit_crossatt import ViTCrossAttPreprocessor
        prep = ViTCrossAttPreprocessor(self.settings()['preprocessor'], 3, VehicleSpec())
        output = prep.process(self.observation())
        self.assertEqual(output.images.shape, (3, 3, 128, 128))
        self.assertEqual(output.images.dtype, np.float32)
        self.assertTrue(prep.history.free[0, 21, 22])
        self.assertFalse(prep.history.free[0, 81, 82])
        self.assertFalse(np.array_equal(output.images[0], output.images[1]))
        # Local crop is 124 cells and is centered on rear axle, not vehicle center.
        raw = output.images * np.array([.4430, .3323, .7], dtype=np.float32)[None, :, None, None]
        raw += np.array([.0474, .171, .0007], dtype=np.float32)[None, :, None, None]
        self.assertGreater(float(raw[0, 2, 64, 64]), .5)
        self.assertAlmostEqual(float(raw[0, 1, 0, 0]), .5, places=6)
        self.assertTrue(output.neighbor_valid.all())
        prep.process(cloud_batch([[], [], []], positions=[[20., 20., 0., 0.], [80., 80., 0., 0.],
                                                       [50., 50., 0., 0.]], step=1))
        self.assertTrue(prep.history.free[0, 21, 22])
        prep.process(cloud_batch([[], [], []], positions=[[20., 20., 0., 0.], [80., 80., 0., 0.],
                                                       [50., 50., 0., 0.]], episode=1))
        self.assertFalse(prep.history.free[0, 21, 22])

    def test_disconnected_neighbor_images_do_not_affect_own_actor_output(self):
        import torch
        from maexp.models.checkpoint import load_actor
        from maexp.policies.preprocessors.vit_crossatt import ViTCrossAttPreprocessor
        model, _ = load_actor(CHECKPOINT, 'cpu')
        prep = ViTCrossAttPreprocessor(self.settings()['preprocessor'], 3, VehicleSpec())
        output = prep.process(self.observation(links=np.zeros((3, 3), dtype=bool).tolist()))
        self.assertFalse(output.neighbor_valid.any())
        images = torch.tensor(output.images)
        indices, valid = torch.tensor(output.neighbor_indices), torch.tensor(output.neighbor_valid)
        with torch.no_grad():
            a = model(images, indices, valid)
            images[1:] = torch.randn_like(images[1:])
            b = model(images, indices, valid)
        self.assertTrue(torch.isfinite(a).all())
        np.testing.assert_array_equal(a[0].numpy(), b[0].numpy())

    def test_action_decode_matches_region_grid_clipping_and_rear_axle_translation(self):
        from maexp.policies.preprocessors.vit_crossatt import decode_goals
        logits = np.zeros((3, 68), dtype=np.float32)
        logits[0, 0], logits[1, 63], logits[2, 27] = 10., 10., 10.
        logits[:, 64:66] = [[0., 0.], [-2., 2.], [0., 0.]]
        states = np.array([[70., 80., 0., 0.], [70., 80., 0., 0.], [70., 80., 0., 2.]])
        goals, regions = decode_goals(logits, states)
        np.testing.assert_array_equal(regions, [0, 63, 27])
        np.testing.assert_allclose(goals, [[15.3125, 25.3125], [132.5, 126.875], [62.1875, 72.1875]])

    def test_policy_schedules_model_decisions_and_resets_all_episode_history(self):
        from maexp.policies.factory import build_policy
        settings = self.settings()
        settings['model']['checkpoint'] = str(CHECKPOINT)
        policy = build_policy(settings, 3, 4, vehicle_spec=VehicleSpec())
        a = policy.act(self.observation())
        b = policy.act(self.observation(step=1))
        self.assertEqual(a.kind, 'goals')
        self.assertEqual(a.revision, b.revision)
        np.testing.assert_array_equal(a.values, b.values)
        self.assertEqual(policy.act(self.observation(step=20)).revision, a.revision + 1)
        policy.act(cloud_batch([[], [], []], positions=[[20., 20., 0., 0.], [80., 80., 0., 0.],
                                                    [50., 50., 0., 0.]], episode=1))
        self.assertFalse(policy.preprocessor.history.free[0, 21, 22])


if __name__ == '__main__':
    unittest.main()
