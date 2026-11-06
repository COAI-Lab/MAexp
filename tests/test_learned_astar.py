"""World navigation and bounded goal feedback for the pretrained actor."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from cloud_helpers import cloud_batch
from helpers import write_fixture
from maexp.core.config import LEARNED_DEFAULTS, load_config
from maexp.global_planners.astar import AStarPlanner
from maexp.policies.base import PolicyDecision


CHECKPOINT = Path(__file__).resolve().parents[1] / 'checkpoints/checkpoint_random'


class WorldNavigationTests(unittest.TestCase):
    def test_learned_astar_validates_lookahead_against_world_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_fixture(directory, visualize=False)
            values = yaml.safe_load(path.read_text())
            values['agents'].update(count=3, initial_states=None)
            values['environment']['map_resolution'] = .1
            values['policy'] = {'name': 'vit_crossatt', 'model': {'checkpoint': str(CHECKPOINT)},
                                'preprocessor': {'fit_map': True}}
            values['local_planner'] = {'name': 'dwa'}
            values['global_planner'] = {'name': 'astar', 'params': {'lookahead_distance': .5}}
            path.write_text(yaml.safe_dump(values))
            self.assertEqual(load_config(path)['global_planner']['name'], 'astar')

    def test_outside_goal_holds_only_affected_agent_and_clears_cached_route(self):
        engine = AStarPlanner({'params': {'allow_unknown': True, 'replan_interval': 40,
                                          'lookahead_distance': 5., 'obstacle_inflation_radius': None}},
                              {'origin': [-10., -5.], 'shape': [40, 20], 'resolution': .5, 'sharing': 'none'},
                              2, clearance=.1, goal_radius=1.)
        obs = cloud_batch([[], []], positions=[[-7., -2., 0., 0.], [5., 1., 0., 0.]])
        engine.plan(obs, PolicyDecision('goals', [[0., 0.], [6., 2.]], [True, True]))
        result = engine.plan(obs, PolicyDecision('goals', [[50., 50.], [6., 2.]], [True, True]))
        self.assertEqual(result.diagnostics[0]['status'], 'goal_outside_map')
        self.assertFalse(result.decision.valid[0])
        self.assertEqual(len(result.paths[0]), 0)
        self.assertTrue(result.decision.valid[1])
        self.assertIsNone(engine.paths[0])

    def test_world_bounds_filter_ray_strip_and_ignore_collided_outside_position(self):
        engine = AStarPlanner({'params': {'allow_unknown': True, 'replan_interval': 40,
                                          'lookahead_distance': .5, 'obstacle_inflation_radius': None}},
                              {'origin': [-.05, -.05], 'shape': [93, 93], 'resolution': .1, 'sharing': 'none'},
                              2, clearance=.06, map_bounds=[-.05, 9.25, -.05, 9.25])
        obs = cloud_batch([[[9.3, 4.6]], []], obstacle_sets=[[[9.3, 4.7]], []],
                          positions=[[9.4, 4.6, 0., 0.], [2., 2., 0., 0.]], collided=[True, False])
        result = engine.plan(obs, PolicyDecision('goals', [[8., 4.], [3., 3.]], [True, True]))
        self.assertEqual(result.diagnostics[0]['status'], 'collided')
        self.assertTrue(result.decision.valid[1])
        self.assertFalse(engine.preprocessor.obstacles.any())
        self.assertEqual(len(engine.static_points[0]), 0)
        np.testing.assert_array_equal(obs['agents'][0].state[:2], np.float32([9.4, 4.6]))

    def test_negative_origin_boundary_does_not_round_collided_history_outside_grid(self):
        engine = AStarPlanner({'params': {'allow_unknown': True, 'replan_interval': 40,
                                          'lookahead_distance': 5., 'obstacle_inflation_radius': None}},
                              {'origin': [-62.5, -62.5], 'shape': [125, 125], 'resolution': 1., 'sharing': 'none'},
                              2, clearance=.1, map_bounds=[-62.5, 62.5, -62.5, 62.5])
        edge = float(np.nextafter(np.float32(62.5), np.float32(0)))
        obs = cloud_batch([[[edge, 2.]], []], positions=[[63., 0., 0., 0.], [0., 0., 0., 0.]],
                          collided=[True, False])
        result = engine.plan(obs, PolicyDecision('goals', [[60., 0.], [4., 4.]], [True, True]))
        self.assertEqual(result.diagnostics[0]['status'], 'collided')
        self.assertTrue(result.decision.valid[1])
        self.assertTrue(engine.preprocessor.free[0, 124, 64])


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
class LearnedGoalFeedbackTests(unittest.TestCase):
    def policy_and_observation(self):
        import torch
        from maexp.policies.factory import build_policy
        torch.set_num_threads(1)
        settings = deepcopy(LEARNED_DEFAULTS)
        settings['model']['checkpoint'] = str(CHECKPOINT)
        settings['params']['replan_interval'] = 40
        policy = build_policy(settings, 3, 4)
        obs = cloud_batch([[[21., 22.]], [[81., 82.]], [[51., 52.]]],
                          positions=[[20., 20., 0., 0.], [80., 80., 0., 0.], [50., 50., 0., 0.]])
        return policy, obs

    def test_rejected_regions_are_not_repeated_and_other_agents_keep_targets(self):
        policy, obs = self.policy_and_observation()
        forwards = []
        hook = policy.model.register_forward_hook(lambda *_: forwards.append(True))
        self.addCleanup(hook.remove)
        first = policy.act(obs)
        self.assertTrue(first.valid[0])
        seen = set()
        decision = first
        for _ in range(first.diagnostics['allowed_regions'][0]):
            region = decision.diagnostics['regions'][0]
            self.assertNotIn(region, seen)
            seen.add(region)
            rejected = policy.report_navigation_result(obs, decision, ['no_path', 'start_blocked', 'tracking'])
            self.assertEqual([r['agent_id'] for r in rejected], [0])
            decision = policy.act(obs)
            np.testing.assert_array_equal(decision.values[1:], first.values[1:])
            np.testing.assert_array_equal(decision.valid[1:], first.valid[1:])
            self.assertEqual(decision.diagnostics['model_observation_step'], 0)
        self.assertFalse(decision.valid[0])
        self.assertFalse(policy.act(dict(obs, step=1)).valid[0])
        self.assertEqual(len(forwards), 1)
        refreshed = policy.act(dict(obs, step=40))
        self.assertEqual(len(forwards), 2)
        self.assertTrue(refreshed.valid[0])
        self.assertEqual(refreshed.diagnostics['model_observation_step'], 40)
        np.testing.assert_array_equal(refreshed.values, first.values)

    def test_delayed_feedback_is_ignored_and_reselection_keeps_original_world_anchor(self):
        policy, obs = self.policy_and_observation()
        first = policy.act(obs)
        self.assertEqual(policy.report_navigation_result(dict(obs, step=1), first, ['no_path']*3), [])
        self.assertEqual(policy.report_navigation_result(obs, first, ['start_blocked']*3), [])
        policy.report_navigation_result(obs, first, ['goal_outside_map', 'tracking', 'tracking'])
        second = policy.act(obs)
        self.assertEqual(policy.report_navigation_result(obs, first, ['no_path']*3), [])
        # Move between actor updates, then reject a second region. The cached
        # neural offsets still reference the positions of the original input.
        moved = cloud_batch([[], [], []], positions=[[21., 20., 0., 0.], [81., 80., 0., 0.], [51., 50., 0., 0.]], step=1)
        current = policy.act(moved)
        policy.report_navigation_result(moved, current, ['no_path', 'tracking', 'tracking'])
        moved_third = policy.act(moved)
        policy.reset()
        baseline = policy.act(obs)
        policy.report_navigation_result(obs, baseline, ['no_path', 'tracking', 'tracking'])
        baseline = policy.act(obs)
        policy.report_navigation_result(obs, baseline, ['no_path', 'tracking', 'tracking'])
        third = policy.act(obs)
        np.testing.assert_array_equal(moved_third.values, third.values)
        self.assertNotEqual(second.diagnostics['regions'][0], third.diagnostics['regions'][0])


if __name__ == '__main__':
    unittest.main()
