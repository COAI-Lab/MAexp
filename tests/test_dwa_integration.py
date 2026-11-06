from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from maexp.core.config import ConfigError, load_config
from maexp.runners.simulation import run_simulation
from test_planning_run import planning_fixture
from test_rl_environment import fixture as rl_fixture


class DWAIntegrationTests(unittest.TestCase):
    def test_simulation_selects_dwa_and_records_scored_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = planning_fixture(tmp, visualize=False)
            values = yaml.safe_load(path.read_text())
            values['local_planner'] = dict(name='dwa')
            path.write_text(yaml.safe_dump(values))
            config = load_config(path)
            directory = run_simulation(config)
            records = [json.loads(line) for line in (directory / 'steps.jsonl').read_text().splitlines()]
            self.assertEqual(records[-1]['step'], 3)
            self.assertTrue(any(agent['score'] is not None for record in records[1:]
                                for agent in record['local_planner']))
            self.assertEqual(yaml.safe_load((directory / 'config.resolved.yaml').read_text())
                             ['local_planner']['name'], 'dwa')

    def test_rl_uses_selected_planner_and_preserves_decision_horizon(self):
        from maexp.rl.environment import JointExploration
        from maexp.local_planners.dwa import DWAPlanner
        with tempfile.TemporaryDirectory() as tmp:
            path = rl_fixture(tmp)
            environment_path = Path(yaml.safe_load(path.read_text())['environment_config'])
            values = yaml.safe_load(environment_path.read_text())
            values['local_planner'] = dict(name='dwa')
            environment_path.write_text(yaml.safe_dump(values))
            environment = JointExploration(load_config(path))
            environment.reset()
            self.assertIsInstance(environment.planner, DWAPlanner)
            actions = {'agent_' + str(index): (36, np.zeros(2, np.float32)) for index in range(3)}
            _, rewards, dones, _ = environment.step(actions)
            self.assertEqual(environment.environment.step_number, 3)
            self.assertFalse(dones['__all__'])
            self.assertTrue(np.isfinite(list(rewards.values())).all())
            self.assertTrue(environment.step(actions)[2]['__all__'])
            environment.close()

    def test_dwa_parameters_are_strict_and_astar_is_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = planning_fixture(tmp, visualize=False)
            values = yaml.safe_load(path.read_text())
            values['local_planner'] = dict(name='dwa')
            path.write_text(yaml.safe_dump(values))
            self.assertEqual(load_config(path)['local_planner']['params']['prediction_steps'], 3)
            for key, value in [('multi_para', 0), ('prediction_steps', 0), ('obstacle_weight', -1),
                               ('acceleration_samples', 4), ('steering_samples', 2), ('speed_limit', 2.)]:
                with self.subTest(parameter=key):
                    invalid = deepcopy(values)
                    invalid['local_planner']['params'] = {key: value}
                    path.write_text(yaml.safe_dump(invalid))
                    with self.assertRaisesRegex(ConfigError, key):
                        load_config(path)
            values['global_planner'] = dict(name='astar')
            path.write_text(yaml.safe_dump(values))
            config = load_config(path)
            directory = run_simulation(config)
            records = [json.loads(line) for line in (directory / 'steps.jsonl').read_text().splitlines()]
            self.assertTrue(any(agent['score'] is not None for record in records[1:]
                                for agent in record['local_planner']))

    def test_training_uses_the_verified_dwa_parameters(self):
        config = load_config(Path(__file__).resolve().parents[1] / 'configs/rl/vda2c_maze.yaml')
        self.assertEqual(config['rl']['backend'], 'marllib')
        self.assertEqual(config['environment_config']['local_planner'], dict(name='dwa', params=dict(
            acceleration_samples=3, steering_samples=25, prediction_steps=3, multi_para=4., obstacle_weight=100.)))
