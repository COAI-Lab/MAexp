"""Native Tune checkpoints use the same actor loader as exported .pt files."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np

from maexp.models.checkpoint import checkpoint_profile, read_checkpoint, resolve_checkpoint


def native_checkpoint(root, weights=None):
    trial = Path(root) / 'trial'
    directory = trial / 'checkpoint_000001'
    directory.mkdir(parents=True)
    path = directory / 'checkpoint-1'
    if weights is None:
        weights = {'actor.state_token': np.ones((1, 1, 128), np.float32),
                   'critic_norm.weight': np.ones(128, np.float32)}
    worker = pickle.dumps({'state': {'shared_policy': {'weights': weights}}}, protocol=5)
    path.write_bytes(pickle.dumps({'worker': worker}, protocol=5))
    params = {'model': {'custom_model_config': dict(algorithm='vda2c', num_agents=3,
        model_arch_args=dict(core_arch='vit_crossatt'), fit_map=True, region_threshold=125.,
        env_args=dict(config={'environment_config': {'environment': {'scene': 'maze'}}}))}}
    (trial / 'params.json').write_text(json.dumps(params))
    return path, params


class NativeCheckpointTests(unittest.TestCase):
    def test_native_layout_and_actor_prefix_are_normalized_without_ray(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = native_checkpoint(tmp)
            self.assertEqual(resolve_checkpoint(path.parent), path)
            weights, metadata = read_checkpoint(path)
            self.assertIn('state_token', weights)
            self.assertNotIn('actor.state_token', weights)
            self.assertEqual(metadata['format'], 'rllib_native')
            self.assertEqual(metadata['training_scene'], 'maze')
            self.assertEqual(metadata['input_contract']['fit_map'], True)
            self.assertEqual(metadata['region_threshold'], 125.)
            self.assertEqual(metadata['params_path'], str(path.parent.parent / 'params.json'))

    def test_invalid_native_input_contract_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, params = native_checkpoint(tmp)
            for key, value in [('fit_map', 'true'), ('region_threshold', -1), ('num_agents', 2)]:
                invalid = deepcopy(params)
                invalid['model']['custom_model_config'][key] = value
                (path.parent.parent / 'params.json').write_text(json.dumps(invalid))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    checkpoint_profile(path)

    def test_mixed_actor_names_cannot_overwrite_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = native_checkpoint(tmp, {'actor.state_token': np.ones(1, np.float32),
                                            'state_token': np.zeros(1, np.float32)})
            with self.assertRaisesRegex(ValueError, 'actor|duplicate'):
                read_checkpoint(path)

    def test_trial_directory_does_not_silently_choose_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = native_checkpoint(tmp)
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                resolve_checkpoint(path.parent.parent)
            (path.parent / 'checkpoint-2').write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError, 'unambiguous'):
                resolve_checkpoint(path.parent)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional PyTorch required')
    def test_full_native_actor_matches_exported_actor_and_runs_existing_policy(self):
        import torch
        from maexp.models.checkpoint import export_actor, load_actor
        from maexp.models.vit_crossatt import ViTCrossAttModel
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            actor = ViTCrossAttModel().eval()
            weights = {'actor.' + key: value.detach().numpy() for key, value in actor.state_dict().items()}
            weights['critic_norm.weight'] = np.ones(128, np.float32)
            path, _ = native_checkpoint(tmp, weights)
            exported = Path(tmp) / 'actor.pt'
            export_actor(exported, actor, dict(fit_map=True, training_scene='maze'))
            loaded, metadata = load_actor(path)
            expected, _ = load_actor(exported)
            for key, tensor in loaded.state_dict().items():
                torch.testing.assert_allclose(tensor, expected.state_dict()[key], rtol=0, atol=0)
            self.assertEqual(metadata['actor_tensor_count'], 120)
            # A malformed tensor must fail at the same strict actor-loading boundary.
            weights['actor.state_token'] = np.ones(1, np.float32)
            other, _ = native_checkpoint(Path(tmp) / 'invalid', weights)
            with self.assertRaisesRegex(ValueError, 'wrong_shape'):
                load_actor(other)
