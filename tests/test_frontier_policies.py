"""Integration contracts shared by the two additional exploration policies."""

from copy import deepcopy
import tempfile
from pathlib import Path
import unittest

import numpy as np
import yaml

from maexp.core.config import ConfigError, load_config
from maexp.policies.factory import build_policy
from maexp.policies.planning.frontier_policy import FrontierPolicy
from cloud_helpers import cloud_batch
from test_voronoi import policy_config
from test_planning_run import planning_fixture, events
from maexp.runners.simulation import run_simulation


class FirstFrontierPolicy(FrontierPolicy):
    """Deterministic chooser isolates lifecycle from algorithm-specific search."""

    def _choose(self, grid, states, active, index, eligible, feasible, distances):
        points = np.argwhere(eligible)
        return (points[0] if len(points) else None), {'status': 'fixture'}


class FrontierLifecycleTests(unittest.TestCase):
    def observation(self, step=0, episode=0, collided=None):
        points = [[x, y] for x in range(1, 10) for y in range(1, 8)]
        return cloud_batch([points, points], positions=[[2., 4., 0., 0.], [8., 4., 0., 0.]],
                           links=[[0, 1], [1, 0]], step=step, episode=episode, collided=collided)

    def test_group_deduplicates_holds_and_releases_collided_agent_goals(self):
        policy = FirstFrontierPolicy(policy_config(), 2, 4)
        first = policy.act(self.observation())
        self.assertTrue(first.valid.all())
        self.assertFalse(np.array_equal(*first.values))
        self.assertFalse(first.values.flags.writeable)
        second = policy.act(self.observation(step=1))
        np.testing.assert_array_equal(first.values, second.values)
        self.assertEqual(first.revision, second.revision)
        third = policy.act(self.observation(step=2, collided=[True, False]))
        np.testing.assert_array_equal(third.valid, [False, True])

    def test_new_episode_drops_old_goals_and_measurement_history(self):
        policy = FirstFrontierPolicy(policy_config(), 2, 4)
        policy.act(self.observation())
        empty = cloud_batch([[], []], positions=[[5., 5., 0., 0.], [5., 6., 0., 0.]], episode=1)
        decision = policy.act(empty)
        # Only rear-axle cells from the new episode are now known.
        self.assertEqual(int(policy.preprocessor.free.sum()), 2)
        self.assertTrue(np.isfinite(decision.values).all())
        self.assertFalse(np.any(decision.values[:, 0] < 5.))


class AdditionalPolicyRunTests(unittest.TestCase):
    def test_apf_can_disable_nearby_frontier_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = planning_fixture(Path(tmp), visualize=False)
            values = yaml.safe_load(path.read_text())
            values['policy']['name'] = 'apf'
            values['policy']['params']['clear_radius'] = 0.
            path.write_text(yaml.safe_dump(values))
            config = load_config(path)
            self.assertEqual(config['policy']['params']['clear_radius'], 0.)

    def test_both_algorithms_run_with_optional_astar_and_render_invariant(self):
        for name in ('apf', 'rrt'):
            for global_name in ('none', 'astar'):
                with self.subTest(name=name, global_name=global_name), tempfile.TemporaryDirectory() as tmp:
                    path = planning_fixture(Path(tmp), visualize=True)
                    values = yaml.safe_load(path.read_text())
                    values['policy']['name'] = name
                    values['global_planner'] = {'name': global_name}
                    path.write_text(yaml.safe_dump(values))
                    config = load_config(path)
                    policy = build_policy(config['policy'], 2, 4)
                    self.assertEqual(policy.action_type, 'goals')
                    log = events(run_simulation(config))
                    self.assertTrue(any(row['policy']['valid'][0] for row in log))
                    self.assertTrue(all(row['policy']['kind'] == 'goals' for row in log))
                    self.assertEqual('global_planner' in log[0], global_name == 'astar')
                    config['visualization']['enabled'] = False
                    self.assertEqual(log, events(run_simulation(config)))

    def test_algorithm_parameters_are_strictly_validated(self):
        cases = [('apf', 'clear_radius', -1), ('apf', 'k_attract', 0), ('apf', 'k_agents', -1),
                 ('apf', 'agent_influence_radius', 0), ('apf', 'num_iters', True),
                 ('apf', 'repeat_penalty', float('nan')), ('apf', 'max_clusters', 0),
                 ('rrt', 'expand_distance', 0), ('rrt', 'max_iterations', 0),
                 ('rrt', 'frontier_sample_probability', 1.1), ('rrt', 'max_candidates', True),
                 ('rrt', 'k_attract', 1)]
        with tempfile.TemporaryDirectory() as tmp:
            path = planning_fixture(Path(tmp), visualize=False)
            original = yaml.safe_load(path.read_text())
            for name, key, value in cases:
                values = deepcopy(original)
                values['policy']['name'] = name
                values['policy']['params'][key] = value
                path.write_text(yaml.safe_dump(values))
                with self.subTest(name=name, key=key), self.assertRaises(ConfigError):
                    load_config(path)
