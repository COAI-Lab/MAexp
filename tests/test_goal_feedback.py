"""Failures invalidate exploration goals without changing the measured map."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from cloud_helpers import cloud_batch
from test_frontier_policies import FirstFrontierPolicy
from test_voronoi import policy_config
from test_planning_run import planning_fixture
from maexp.core.config import APF_DEFAULTS, RRT_DEFAULTS, VORONOI_DEFAULTS, ConfigError, load_config
from maexp.global_planners.astar import AStarPlanner, NavigationPlan
from maexp.policies.base import PolicyDecision
from maexp.policies.factory import build_policy
from maexp.runners.simulation import _plan_decision


def config_for(name):
    config = deepcopy({'voronoi': VORONOI_DEFAULTS, 'apf': APF_DEFAULTS, 'rrt': RRT_DEFAULTS}[name])
    config['preprocessor'].update(shape=[12, 10], resolution=1., origin=[0., 0.])
    config['params'].update(reached_radius=.5, clear_radius=.5, cluster_radius=1.,
                            min_cluster_size=1, utility_radius=2., goal_rejection_steps=12)
    return config


def observation(step=0, episode=0):
    points = [[x, y] for x in range(1, 10) for y in range(1, 8)]
    return cloud_batch([points, points], positions=[[2.5, 4.5, 0., 0.], [8.5, 4.5, 0., 0.]],
                       links=[[0, 1], [1, 0]], step=step, episode=episode)


class GoalFeedbackTests(unittest.TestCase):
    def test_voronoi_exclusions_preserve_source_cells_at_fractional_resolutions(self):
        for resolution in (.1, .2, .3):
            for origin in ([0., 0.], [4.7, -2.3]):
                with self.subTest(resolution=resolution, origin=origin):
                    config = policy_config()
                    config['preprocessor'].update(shape=[25, 25], resolution=resolution, origin=origin)
                    config['params'].update(clear_radius=.01, reached_radius=.01,
                                            cluster_radius=resolution, utility_radius=2 * resolution)
                    points = [[origin[0] + (x + .5) * resolution, origin[1] + (y + .5) * resolution]
                              for x in range(1, 23) for y in range(1, 23)]
                    obs = cloud_batch([points], positions=[[origin[0] + 12.5 * resolution,
                                                            origin[1] + 12.5 * resolution, 0., 0.]])
                    policy = build_policy(config, 1, 4)
                    seen = set()
                    for _ in range(8):
                        decision = policy.act(obs)
                        self.assertTrue(decision.valid[0])
                        goal = tuple(decision.values[0])
                        self.assertNotIn(goal, seen)
                        seen.add(goal)
                        policy.report_navigation_result(obs, decision, ['goal_blocked'])

    def test_all_three_algorithms_replace_rejected_goal_and_hold_other_agent_goal(self):
        for name in ('voronoi', 'apf', 'rrt'):
            with self.subTest(name=name):
                policy = build_policy(config_for(name), 2, 4)
                obs = observation()
                first = policy.act(obs)
                self.assertTrue(first.valid.all())
                free, obstacles = policy.preprocessor.free.copy(), policy.preprocessor.obstacles.copy()
                rejected = policy.report_navigation_result(obs, first, ['goal_blocked', 'tracking'])
                self.assertEqual(len(rejected), 1)
                self.assertEqual(rejected[0]['agent_id'], 0)
                self.assertEqual(rejected[0]['excluded_until_step'], 12)
                second = policy.act(obs)
                self.assertTrue(second.valid.all())
                self.assertFalse(np.array_equal(first.values[0], second.values[0]))
                np.testing.assert_array_equal(first.values[1], second.values[1])
                np.testing.assert_array_equal(policy.preprocessor.free, free)
                np.testing.assert_array_equal(policy.preprocessor.obstacles, obstacles)
                # Force periodic replanning while the rejection is still active.
                policy.parameters['replan_interval'] = 2
                for step in range(1, 12):
                    decision = policy.act(observation(step=step))
                    if decision.valid[0]:
                        self.assertFalse(np.array_equal(first.values[0], decision.values[0]))

    def test_no_path_rejects_but_start_blocked_does_not_blacklist_a_goal(self):
        for status, expected in [('no_path', 1), ('start_blocked', 0), ('tracking', 0), ('no_goal', 0)]:
            with self.subTest(status=status):
                policy = build_policy(config_for('voronoi'), 2, 4)
                obs = observation()
                first = policy.act(obs)
                rejected = policy.report_navigation_result(obs, first, [status, 'tracking'])
                self.assertEqual(len(rejected), expected)
                self.assertEqual(bool(policy.valid[0]), not expected)

    def test_stale_observation_revision_and_episode_cannot_invalidate_new_goal(self):
        policy = build_policy(config_for('apf'), 2, 4)
        obs = observation()
        first = policy.act(obs)
        self.assertEqual(policy.report_navigation_result(observation(step=1), first, ['goal_blocked'] * 2), [])
        self.assertEqual(policy.report_navigation_result(observation(episode=1), first, ['goal_blocked'] * 2), [])
        policy.report_navigation_result(obs, first, ['goal_blocked', 'tracking'])
        second = policy.act(obs)
        self.assertEqual(policy.report_navigation_result(obs, first, ['goal_blocked'] * 2), [])
        self.assertTrue(policy.valid.all())
        np.testing.assert_array_equal(policy.goals, second.values)

    def test_new_episode_and_explicit_reset_clear_rejections_for_each_algorithm(self):
        for name in ('voronoi', 'apf', 'rrt'):
            with self.subTest(name=name):
                policy = build_policy(config_for(name), 2, 4)
                first = policy.act(observation())
                policy.report_navigation_result(observation(), first, ['goal_blocked'] * 2)
                policy.act(observation())
                repeated = policy.act(observation(episode=1))
                np.testing.assert_array_equal(first.values, repeated.values)
                policy.report_navigation_result(observation(episode=1), repeated, ['goal_blocked'] * 2)
                policy.reset()
                np.testing.assert_array_equal(policy.act(observation()).values, first.values)

    def test_rejections_use_global_agent_ids_across_noncontiguous_groups(self):
        config = policy_config()
        config['params']['goal_rejection_steps'] = 12
        policy = FirstFrontierPolicy(config, 3, 4)
        points = [[x, y] for x in range(1, 10) for y in range(1, 8)]
        obs = cloud_batch([points] * 3, positions=[[2.5, 4.5, 0., 0.], [2.5, 4.5, 0., 0.], [8.5, 4.5, 0., 0.]],
                          links=[[0, 0, 1], [0, 0, 0], [1, 0, 0]])
        first = policy.act(obs)
        policy.report_navigation_result(obs, first, ['tracking', 'tracking', 'goal_blocked'])
        second = policy.act(obs)
        self.assertTrue(second.valid.all())
        np.testing.assert_array_equal(second.values[:2], first.values[:2])
        self.assertFalse(np.array_equal(second.values[2], first.values[2]))

    def test_all_targets_rejected_returns_finite_invalid_hold_without_changing_free_space(self):
        config = policy_config()
        config['params'].update(clear_radius=.1, reached_radius=.05, goal_rejection_steps=10)
        policy = FirstFrontierPolicy(config, 1, 4)
        obs = cloud_batch([[[1., 2.], [2., 2.]]], positions=[[1.1, 2.1, 0., 0.]])
        first = policy.act(obs)
        self.assertTrue(first.valid[0])
        free = policy.preprocessor.free.copy()
        current = first
        for _ in range(2):
            policy.report_navigation_result(obs, current, ['goal_blocked'])
            current = policy.act(obs)
        self.assertFalse(current.valid[0])
        self.assertTrue(np.isfinite(current.values).all())
        np.testing.assert_array_equal(policy.preprocessor.free, free)
        expired = dict(obs, step=10)
        current = policy.act(expired)
        self.assertTrue(current.valid[0])


class GoalFeedbackIntegrationTests(unittest.TestCase):
    def test_real_astar_rejects_unsafe_frontier_then_routes_another_in_same_observation(self):
        policy = FirstFrontierPolicy(policy_config(), 1, 4)
        points = [[x, y] for x in range(1, 10) for y in range(1, 8)]
        obs = cloud_batch([points], obstacle_sets=[[[0., 0.]]], positions=[[5.5, 5.5, 0., 0.]])
        planner = AStarPlanner({'params': {'allow_unknown': True, 'replan_interval': 20,
                                          'lookahead_distance': 5., 'obstacle_inflation_radius': None}},
                              policy_config()['preprocessor'], 1, 2.3, goal_radius=.5, waypoint_tolerance=.25)
        decision, navigation = _plan_decision(policy, obs, planner)
        self.assertTrue(decision.valid[0])
        self.assertTrue(navigation.decision.valid[0])
        self.assertEqual(navigation.diagnostics[0]['status'], 'tracking')
        rejected = decision.diagnostics['goal_rejections']
        self.assertGreaterEqual(len(rejected), 1)
        self.assertEqual(rejected[0]['goal'], [1.5, 1.5])
        self.assertEqual(rejected[0]['reason'], 'goal_blocked')
        self.assertFalse(np.array_equal(decision.values[0], rejected[0]['goal']))

    def test_retry_budget_bounds_work_and_rejected_goals_are_not_repeated(self):
        class RejectAllPlanner:
            def __init__(self):
                self.goals = []

            def plan(self, obs, decision):
                self.goals.append(decision.values[0].tolist())
                invalid = PolicyDecision('goals', decision.values, [False], decision.revision)
                return NavigationPlan(invalid, (np.empty((0, 2)),), ({'status': 'goal_blocked'},))

        policy = FirstFrontierPolicy(policy_config(), 1, 4)
        points = [[x, y] for x in range(1, 10) for y in range(1, 8)]
        obs = cloud_batch([points], positions=[[5.5, 5.5, 0., 0.]])
        planner = RejectAllPlanner()
        decision, navigation = _plan_decision(policy, obs, planner, retry_limit=2)
        self.assertEqual(len(planner.goals), 3)
        self.assertEqual(len({tuple(goal) for goal in planner.goals}), 3)
        self.assertFalse(navigation.decision.valid[0])
        self.assertFalse(policy.valid[0])
        self.assertFalse(decision.valid[0])
        self.assertTrue(decision.diagnostics['goal_retry_exhausted'])
        self.assertEqual(len(decision.diagnostics['goal_rejections']), 3)

    def test_rejection_cooldown_config_is_positive_integer(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = planning_fixture(Path(temporary), visualize=False)
            values = yaml.safe_load(path.read_text())
            for bad in (0, -1, True, 1.5):
                values['policy']['params']['goal_rejection_steps'] = bad
                path.write_text(yaml.safe_dump(values))
                with self.subTest(bad=bad), self.assertRaisesRegex(ConfigError, 'goal_rejection_steps'):
                    load_config(path)
