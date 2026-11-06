"""Contracts of the native MARLlib entry, without starting an expensive experiment."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
from maexp.core.config import load_config
from test_rl_environment import fixture


def native_fixture(root, cuda=False):
    path = fixture(root)
    values = yaml.safe_load(path.read_text())
    values['rl'].update(backend='marllib', num_gpus=1 if cuda else 0,
                        num_gpus_per_worker=.25 if cuda else 0., num_workers=4,
                        local_steps=20, global_steps=30, batch_episode=2,
                        rollout_fragment_length=20, simulation_device='cuda' if cuda else 'cpu',
                        lr=.0001, entropy_coeff=.001)
    path.write_text(yaml.safe_dump(values))
    return path


class NativeConfigTests(unittest.TestCase):
    def test_native_batch_rounding_does_not_reject_legacy_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(native_fixture(tmp, cuda=True))
            self.assertEqual(config['rl']['train_batch_size'], 60)
            self.assertEqual(config['environment_config']['environment']['max_steps'], 600)
            self.assertEqual(config['rl']['num_gpus_per_worker'], .25)

    def test_removed_backend_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            values = yaml.safe_load(path.read_text())
            values['rl']['backend'] = 'platform'
            path.write_text(yaml.safe_dump(values))
            with self.assertRaisesRegex(ValueError, 'backend.*marllib'):
                load_config(path)

    def test_native_fit_rejects_options_the_library_would_silently_ignore(self):
        from maexp.rl.marllib_runner import validate_config
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(native_fixture(tmp))
            config['rl']['gamma'] = .9
            with self.assertRaisesRegex(ValueError, 'gamma'):
                validate_config(config)



class LauncherTests(unittest.TestCase):
    def test_check_creates_no_run_files(self):
        from maexp.rl.marllib_runner import main
        with tempfile.TemporaryDirectory() as tmp:
            source = native_fixture(tmp)
            before = set(Path(tmp).rglob('*'))
            with patch('sys.argv', ['marllib_runner', '--config', str(source), '--check']), \
                    patch('maexp.rl.marllib_runner.run_marllib') as run:
                main()
            run.assert_not_called()
            self.assertEqual(set(Path(tmp).rglob('*')), before)

    def test_generated_run_config_preserves_relative_resource_paths(self):
        from maexp.rl.marllib_runner import main
        with tempfile.TemporaryDirectory() as tmp:
            source = native_fixture(tmp)
            values = yaml.safe_load(source.read_text())
            environment = Path(values['environment_config'])
            values['environment_config'] = environment.name
            checkpoint = Path(tmp) / 'actor.pt'
            checkpoint.touch()
            values['rl']['init_checkpoint'] = checkpoint.name
            source.write_text(yaml.safe_dump(values))
            with patch('sys.argv', ['marllib_runner', '--config', str(source)]), \
                    patch('maexp.rl.marllib_runner.run_marllib') as run:
                main()
            submitted = run.call_args.args[0]
            generated = Path(submitted['source_config'])
            self.assertEqual(generated.parent, Path(tmp) / 'configs')
            self.assertEqual(source.read_text(), yaml.safe_dump(values))
            raw = yaml.safe_load(generated.read_text())
            self.assertEqual(Path(raw['environment_config']), environment)
            self.assertEqual(Path(raw['rl']['init_checkpoint']), checkpoint)
            self.assertEqual(submitted['environment_config']['environment']['map_root'],
                             load_config(environment)['environment']['map_root'])

    def test_generated_config_expands_home_relative_environment(self):
        import os
        from maexp.rl.marllib_runner import main
        with tempfile.TemporaryDirectory() as tmp:
            source = native_fixture(tmp)
            values = yaml.safe_load(source.read_text())
            environment = Path(values['environment_config'])
            values['environment_config'] = '~/' + os.path.relpath(environment, Path.home())
            source.write_text(yaml.safe_dump(values))
            with patch('sys.argv', ['marllib_runner', '--config', str(source)]), \
                    patch('maexp.rl.marllib_runner.run_marllib') as run:
                main()
            generated = Path(run.call_args.args[0]['source_config'])
            self.assertEqual(Path(yaml.safe_load(generated.read_text())['environment_config']), environment)

    def test_unified_cli_dispatches_to_native_fit(self):
        from maexp.__main__ import main
        with tempfile.TemporaryDirectory() as tmp:
            source = native_fixture(tmp)
            with patch('sys.argv', ['maexp', '--config', str(source)]), \
                    patch('maexp.rl.marllib_runner.run_marllib') as run:
                main()
            self.assertEqual(run.call_args.args[0]['rl']['backend'], 'marllib')


class AllocationTests(unittest.TestCase):
    def test_numeric_gpu_id_representations_cannot_bypass_isolation(self):
        from maexp.rl.marllib_runner import record_gpu_assignment
        with tempfile.TemporaryDirectory() as tmp:
            record_gpu_assignment(tmp, 0, [0.0], '0')
            with self.assertRaisesRegex(ValueError, 'GPU'):
                record_gpu_assignment(tmp, 1, [0], '0')

    def test_four_fractional_workers_share_one_gpu_distinct_from_learner(self):
        from maexp.rl.marllib_runner import record_gpu_assignment
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(1, 5):
                record_gpu_assignment(tmp, index, [1], '1')
            record_gpu_assignment(tmp, 0, [0], '0')
            data = json.loads((Path(tmp) / 'gpu_assignment.json').read_text())
            self.assertTrue(data['verified'])
            self.assertEqual(len(data['workers']), 5)

    def test_overlapping_or_split_sampler_assignments_fail_before_training(self):
        from maexp.rl.marllib_runner import record_gpu_assignment
        with tempfile.TemporaryDirectory() as tmp:
            record_gpu_assignment(tmp, 0, [0], '0')
            with self.assertRaisesRegex(ValueError, 'GPU'):
                record_gpu_assignment(tmp, 1, [0], '0')
        with tempfile.TemporaryDirectory() as tmp:
            record_gpu_assignment(tmp, 1, [0], '0')
            with self.assertRaisesRegex(ValueError, 'GPU'):
                record_gpu_assignment(tmp, 2, [1], '1')


@unittest.skipUnless(importlib.util.find_spec('marllib'), 'MARLlib environment required')
class NativeFitTests(unittest.TestCase):
    def test_learner_model_is_audited_without_a_local_or_evaluation_environment(self):
        from types import SimpleNamespace
        from maexp.rl.compat import apply
        apply()
        from maexp.rl.model import MARLViTModel
        from maexp.rl.backend import observation_space, action_space
        with tempfile.TemporaryDirectory() as tmp:
            custom = dict(init_checkpoint=None, region_threshold=125., fit_map=True,
                          num_agents=3, model_arch_args=dict(mixer_embedding=256),
                          global_state_flag=False, space_obs=observation_space(), gpu_assignment_dir=tmp)
            with patch('ray.rllib.evaluation.rollout_worker.get_global_worker',
                       return_value=SimpleNamespace(worker_index=0)), patch('ray.get_gpu_ids', return_value=[0]):
                MARLViTModel(observation_space(), action_space(), 68, dict(custom_model_config=custom), 'learner')
            self.assertTrue((Path(tmp) / 'gpu_assignment.json').exists())
            data = json.loads((Path(tmp) / 'gpu_assignment.json').read_text())
            self.assertEqual(data['workers']['0']['role'], 'learner')

    def test_real_fit_reaches_native_trainer_and_native_postprocessing(self):
        from maexp.rl.compat import apply
        apply()
        from maexp.rl.marllib_runner import fit
        from marllib.marl.algos.core.VD.vda2c import VDA2CTrainer
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(native_fixture(tmp, cuda=True))
            # The real fit/run_vd/run_vda2c chain executes. Only external cluster
            # startup and Tune scheduling are replaced at their boundary.
            with patch('ray.init'), patch('ray.shutdown'), patch('ray.tune.run') as launch:
                fit(config)
            trainer = launch.call_args.args[0]
            submitted = launch.call_args.kwargs['config']
            self.assertIs(trainer, VDA2CTrainer)
            self.assertEqual(submitted['num_gpus'], 1)
            self.assertEqual(submitted['num_gpus_per_worker'], .25)
            self.assertEqual(submitted['num_workers'], 4)
            self.assertEqual(submitted['train_batch_size'], 60)
            self.assertEqual(submitted['lr'], .0001)
            self.assertEqual(submitted['entropy_coeff'], .001)
            self.assertEqual(submitted['model']['custom_model_config']['region_threshold'], 125.)
            self.assertEqual(submitted['model']['custom_model_config']['model_arch_args']['mixer_embedding'], 256)
            resources = trainer.default_resource_request(submitted)
            self.assertEqual([b.get('GPU', 0) for b in resources._bundles], [1, .25, .25, .25, .25])

    def test_native_registry_preserves_worker_seeds_and_evaluation_maps(self):
        from types import SimpleNamespace
        from maexp.rl.compat import apply
        apply()
        from maexp.rl.backend import MARLlibExplorationEnv
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(native_fixture(tmp))
            config['rl']['evaluation_map_names'] = ['held_out']
            for index in (1, 2):
                worker = SimpleNamespace(worker_index=index, policy_config={})
                with patch('ray.rllib.evaluation.rollout_worker.get_global_worker', return_value=worker):
                    env = MARLlibExplorationEnv(dict(config=config))
                self.assertEqual(env.joint.base_seed, 4 + 100003 * index)
                self.assertEqual(env.get_env_info()['episode_limit'], 30)
            worker = SimpleNamespace(worker_index=0, policy_config={'in_evaluation': True})
            with patch('ray.rllib.evaluation.rollout_worker.get_global_worker', return_value=worker):
                env = MARLlibExplorationEnv(dict(config=config))
            self.assertEqual(env.joint.map_names, ['held_out'])


@unittest.skipUnless(__import__('os').environ.get('MAEXP_TEST_RL') == '1', 'Opt-in native Ray smoke test')
class NativeTrainingTests(unittest.TestCase):
    def test_native_fit_saves_a_real_tune_checkpoint(self):
        from maexp.rl.compat import prepare_subprocesses
        prepare_subprocesses()
        import ray
        from maexp.rl.marllib_runner import run_marllib
        with tempfile.TemporaryDirectory(prefix='maexp-native-fit-') as tmp:
            config = load_config(native_fixture(tmp))
            config['rl'].update(num_workers=0, max_iterations=1, checkpoint_interval=1)
            # Keep this CPU smoke bounded; production still uses native ray.init.
            original_init = ray.init
            def initialize(**kwargs):
                return original_init(num_cpus=2, num_gpus=0, include_dashboard=False,
                                     object_store_memory=128 * 1024 ** 2, **kwargs)
            with patch('ray.init', side_effect=initialize):
                output = run_marllib(config)
            checkpoints = list(output.glob('**/checkpoint-1'))
            self.assertEqual(len(checkpoints), 1)
            result = json.loads(next(output.glob('**/result.json')).read_text().splitlines()[-1])
            self.assertGreater(result['timesteps_total'], 0)
            self.assertEqual(result['training_iteration'], 1)
