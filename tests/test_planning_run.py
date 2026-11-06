import json
from pathlib import Path
import tempfile
import unittest

import yaml

from maexp.core.config import ConfigError, load_config
from maexp.runners.simulation import run_simulation
from helpers import write_fixture


def planning_fixture(root, visualize=True):
    path = write_fixture(root, steps=3, visualize=visualize)
    values = yaml.safe_load(path.read_text())
    values['policy'] = {'name': 'voronoi', 'preprocessor': {'origin': [0., 0.], 'shape': [31, 31]},
                        'params': {'clear_radius': .5, 'cluster_radius': 1., 'min_cluster_size': 1}}
    values['local_planner'] = {'name': 'dwa', 'params': {'steering_samples': 9}}
    path.write_text(yaml.safe_dump(values), encoding='utf-8')
    return path


def events(directory):
    return [json.loads(line) for line in (directory / 'steps.jsonl').read_text().splitlines()]


class PlanningRunTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_single_yaml_runs_goals_and_controls_with_step_frames(self):
        config = load_config(planning_fixture(self.root))
        directory = run_simulation(config)
        log = events(directory)
        self.assertEqual(len(log), 4)
        self.assertEqual(len(list(directory.rglob('*.png'))), 4)
        self.assertEqual(log[0]['policy']['kind'], 'goals')
        self.assertTrue(all(log[0]['policy']['valid']))
        self.assertEqual(len(log[1]['policy']['goals']), 2)
        self.assertEqual(log[1]['policy']['observation_step'], 0)
        self.assertEqual(log[2]['policy']['observation_step'], 1)
        self.assertEqual(log[1]['local_planner'][0]['status'], 'tracking')
        self.assertEqual(len(log[1]['controls']), 2)

    def test_astar_is_optional_and_records_path_and_actual_dwa_waypoint(self):
        path = planning_fixture(self.root)
        values = yaml.safe_load(path.read_text())
        values['global_planner'] = {'name': 'astar', 'params': {'allow_unknown': True}}
        path.write_text(yaml.safe_dump(values))
        config = load_config(path)
        first = run_simulation(config)
        log = events(first)
        self.assertTrue(all('global_planner' in row for row in log))
        self.assertEqual(log[1]['global_planner']['observation_step'], 0)
        self.assertTrue(any(agent['path'] for agent in log[0]['global_planner']['agents']))
        self.assertIn('waypoint', log[1]['global_planner']['agents'][0])
        config['visualization']['enabled'] = False
        self.assertEqual(log, events(run_simulation(config)))
        config['global_planner'] = {'name': 'none'}
        self.assertNotIn('global_planner', events(run_simulation(config))[0])

    def test_global_planner_config_and_combinations_are_validated(self):
        path = planning_fixture(self.root)
        valid = yaml.safe_load(path.read_text())
        for selected in [{'name': 'magic'}, {'name': 'astar', 'params': {'allow_unknown': 'yes'}},
                         {'name': 'astar', 'params': {'lookahead_distance': 0}},
                         {'name': 'astar', 'params': {'obstacle_inflation_radius': -1}},
                         {'name': 'astar', 'params': {'replan_interval': True}}]:
            values = dict(valid, global_planner=selected)
            path.write_text(yaml.safe_dump(values))
            with self.subTest(selected=selected), self.assertRaises(ConfigError):
                load_config(path)
        path = write_fixture(self.root)
        values = yaml.safe_load(path.read_text())
        values['global_planner'] = {'name': 'astar'}
        path.write_text(yaml.safe_dump(values))
        with self.assertRaisesRegex(ConfigError, 'global_planner'):
            load_config(path)

    def test_global_lookahead_must_reach_a_grid_center(self):
        path = planning_fixture(self.root)
        values = yaml.safe_load(path.read_text())
        values['policy']['preprocessor']['resolution'] = 10.
        values['global_planner'] = {'name': 'astar', 'params': {'lookahead_distance': 5.}}
        path.write_text(yaml.safe_dump(values))
        with self.assertRaisesRegex(ConfigError, 'lookahead.*resolution'):
            load_config(path)

    def test_rendering_does_not_change_policy_rng_goals_controls_or_rewards(self):
        config = load_config(planning_fixture(self.root))
        # Exercise random fallback by suppressing all ordinary frontier clusters.
        config['policy']['params'].update(min_cluster_size=1000, random_goal=True)
        first = run_simulation(config)
        config['visualization']['enabled'] = False
        second = run_simulation(config)
        self.assertEqual(events(first), events(second))
        self.assertEqual(list(second.rglob('*.png')), [])

    def test_incompatible_policy_and_planner_are_rejected(self):
        path = planning_fixture(self.root)
        values = yaml.safe_load(path.read_text())
        values['local_planner'] = {'name': 'none'}
        path.write_text(yaml.safe_dump(values))
        with self.assertRaisesRegex(ConfigError, 'voronoi.*dwa'):
            load_config(path)

    def test_invalid_grid_fails_before_creating_output(self):
        config = load_config(planning_fixture(self.root))
        config['policy']['preprocessor']['shape'] = [2, 2]
        with self.assertRaisesRegex(ValueError, 'grid'):
            run_simulation(config)
        self.assertFalse((self.root / 'results').exists())

    def test_planning_parameter_types_ranges_and_unknowns_are_checked(self):
        path = planning_fixture(self.root)
        valid = yaml.safe_load(path.read_text())
        mutations = [('policy', 'preprocessor', 'shape', [0, 31]),
                     ('policy', 'params', 'random_goal', 'true'),
                     ('policy', 'params', 'replan_interval', 0),
                     ('local_planner', 'params', 'steering_samples', 2),
                     ('local_planner', 'params', 'prediction_steps', 0),
                     ('local_planner', 'params', 'multi_para', 0),
                     ('local_planner', 'params', 'speed_limit', 100.),
                     ('local_planner', 'params', 'safety_margin', -1.),
                     ('local_planner', 'params', 'hidden_flag', True)]
        for section, block, key, value in mutations:
            with self.subTest(key=key):
                values = yaml.safe_load(yaml.safe_dump(valid))
                values[section].setdefault(block, {})[key] = value
                path.write_text(yaml.safe_dump(values))
                with self.assertRaises(ConfigError):
                    load_config(path)
