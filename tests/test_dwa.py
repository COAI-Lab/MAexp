import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from maexp.agents.vehicle import VehicleSpec
from maexp.policies.base import PolicyDecision
from cloud_helpers import cloud_batch


PARAMS = dict(acceleration_samples=3, steering_samples=25, prediction_steps=3,
              multi_para=4., obstacle_weight=100.)


def planner(count=1):
    from maexp.local_planners.dwa import DWAPlanner
    return DWAPlanner({'params': PARAMS}, VehicleSpec(), count, .1, 2., np.pi / 3, .75, False)


def goals(points, valid=None):
    return PolicyDecision('goals', np.asarray(points, np.float32),
                          np.ones(len(points), bool) if valid is None else np.asarray(valid, bool))


class DWATests(unittest.TestCase):
    def test_prediction_preserves_original_unclipped_speed_and_unwrapped_heading(self):
        engine = planner()
        actual = engine.predict([1., 2., 8.1, 3.13], [2., 0.])
        expected_x = 1. + np.cos(3.13) * np.array([.81, 1.64, 2.49])
        expected_y = 2. + np.sin(3.13) * np.array([.81, 1.64, 2.49])
        np.testing.assert_allclose(actual[:, :2], np.column_stack((expected_x, expected_y)), atol=2e-6)
        np.testing.assert_allclose(actual[:, 2], [8.3, 8.5, 8.7], atol=2e-6)
        turning = engine.predict([1., 2., 1., 3.13], [0., np.pi / 4])
        np.testing.assert_allclose(turning[:, 3], [3.23, 3.33, 3.43], atol=2e-6)

    def test_final_vehicle_center_distance_and_first_maximum_choose_original_control(self):
        engine = planner()
        # At rest, the 3-step rear-axle displacement is .06 m; center adds .75 m.
        controls, diagnostics = engine.plan(cloud_batch([[]]), goals([[10., 1.]]))
        np.testing.assert_allclose(controls, [[2., 0.]], atol=1e-6)
        self.assertAlmostEqual(diagnostics[0]['score'], -8.19, places=5)
        # No goal tolerance or hard safety rejection is added to legacy scoring.
        controls, _ = engine.plan(cloud_batch([[]]), goals([[1., 1.]]))
        np.testing.assert_allclose(controls, [[-2., 0.]], atol=1e-6)

    def test_obstacles_change_action_and_use_log_penalty_at_final_center(self):
        controls, diagnostics = planner().plan(
            cloud_batch([[]], obstacle_sets=[[[1., 1.]]]), goals([[0., 1.]]))
        np.testing.assert_allclose(controls, [[2., 0.]], atol=1e-6)
        expected = -1.81 + 100. * np.log(.81 / 3.)
        self.assertAlmostEqual(diagnostics[0]['score'], expected, places=3)

    def test_static_history_resets_by_episode_and_dynamic_points_do_not_persist(self):
        engine = planner()
        decision = goals([[10., 1.]])
        engine.plan(cloud_batch([[]], obstacle_sets=[[[2., 1.]]], dynamic_sets=[[[4., 1.]]]), decision)
        _, info = engine.plan(cloud_batch([[]], step=1), decision)
        self.assertEqual(info[0]['static_obstacles'], 1)
        self.assertEqual(info[0]['dynamic_obstacles'], 0)
        controls, info = engine.plan(cloud_batch([[]], episode=1), decision)
        self.assertEqual(info[0]['static_obstacles'], 0)
        np.testing.assert_allclose(controls, [[2., 0.]], atol=1e-6)

    def test_invalid_goals_brake_and_collided_vehicles_stay_inactive(self):
        observation = cloud_batch([[], []], positions=[[1., 1., 1., 0.], [4., 4., 1., 0.]],
                                  collided=[False, True])
        controls, info = planner(2).plan(observation, goals([[10., 1.], [10., 4.]], [False, True]))
        np.testing.assert_allclose(controls, [[-2., 0.], [0., 0.]])
        self.assertEqual([record['status'] for record in info], ['no_goal', 'collided'])

    def test_nonworld_and_unordered_frames_are_rejected(self):
        observation = cloud_batch([[], []])
        observation['agents'] = tuple(reversed(observation['agents']))
        with self.assertRaisesRegex(ValueError, 'ordered world'):
            planner(2).plan(observation, goals([[10., 1.], [10., 1.]]))

    def test_exact_contact_retains_first_candidate_and_serializable_diagnostics(self):
        # One prediction step from rest leaves every candidate center at (1.75,1).
        for weight in (100., 0.):
            with self.subTest(weight=weight):
                engine = planner()
                engine.parameters.update(prediction_steps=1, obstacle_weight=weight)
                controls, info = engine.plan(cloud_batch([[]], obstacle_sets=[[[1.75, 1.]]]),
                                             goals([[10., 1.]]))
                np.testing.assert_allclose(controls, [[-2., -np.pi / 3]], atol=1e-6)
                self.assertEqual(info[0]['score'], None if weight else -8.25)
                json.dumps(info, allow_nan=False)

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('einops'),
                         'Original DWA parity requires optional torch/einops')
    def test_controls_and_scores_match_actual_env_v8_dwa(self):
        import torch
        from einops import rearrange
        source = Path(__file__).resolve().parents[2] / 'env_v8.py'
        if not source.is_file():
            self.skipTest('Original source is absent from a standalone checkout')
        tree = ast.parse(source.read_text())
        original = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                        and node.name == 'Multiagent_exploration')
        methods = [node for node in original.body if isinstance(node, ast.FunctionDef)
                   and node.name in ('get_agents_linear_matrix', 'DWA')]
        namespace = dict(torch=torch, rearrange=rearrange)
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), 'exec'), namespace)
        rng = np.random.default_rng(7)
        states = np.column_stack((rng.uniform(5, 20, (12, 2)), rng.uniform(-3, 9, 12),
                                  rng.uniform(-3.1, 3.1, 12))).astype(np.float32)
        targets = rng.uniform(0, 25, (12, 2)).astype(np.float32)
        obstacles = states[:, None, :2] + rng.uniform(-3, 3, (12, 10, 2)).astype(np.float32)
        acceleration = torch.linspace(-2., 2., 3)
        steering = torch.linspace(-np.pi / 3, np.pi / 3, 25)
        choices = torch.cartesian_prod(acceleration, steering)
        context = SimpleNamespace(config=dict(num_agent=12, device='cpu', DT=.1, agent_wide=1.,
                                             agent_length=1.5, multi_para=4., collision_threshold=.75),
                                  env_vision={'all_agent_state': torch.tensor(states)},
                                  DWA_choice=choices[None].repeat(12, 1, 1))
        context.get_agents_linear_matrix = lambda *args: namespace['get_agents_linear_matrix'](context, *args)
        scores, expected = namespace['DWA'](context, torch.tensor(targets), torch.tensor(obstacles))
        observation = cloud_batch([[] for _ in states], obstacle_sets=obstacles.tolist(), positions=states.tolist())
        actual, diagnostics = planner(12).plan(observation, goals(targets))
        np.testing.assert_allclose(actual, expected.numpy(), atol=2e-6)
        np.testing.assert_allclose([entry['score'] for entry in diagnostics], scores.numpy(), rtol=2e-5, atol=1e-3)
