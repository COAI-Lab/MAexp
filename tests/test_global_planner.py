import math
import unittest

import numpy as np

from maexp.global_planners.astar import AStarPlanner, astar_path, segment_is_free
from maexp.policies.base import PolicyDecision
from cloud_helpers import cloud_batch


def target(xy=(9.5, 4.5), valid=True):
    return PolicyDecision('goals', [xy], [valid])


def planner(allow_unknown=True, inflation=0.):
    return AStarPlanner({'params': {'allow_unknown': allow_unknown, 'replan_interval': 20,
                                   'lookahead_distance': 4., 'obstacle_inflation_radius': inflation}},
                        {'origin': [0., 0.], 'shape': [12, 12], 'resolution': 1., 'sharing': 'connected'},
                        1, clearance=0.)


class AStarTests(unittest.TestCase):
    def test_line_of_sight_blocks_closed_corners_and_parallel_wall_edges(self):
        grid = np.ones((6, 6), bool)
        grid[2, 1] = False
        self.assertFalse(segment_is_free([1.5, 1.5], [3.5, 3.5], grid, np.zeros(2), 1.))
        self.assertFalse(segment_is_free([1., 2.], [4., 2.], grid, np.zeros(2), 1.))
        self.assertTrue(segment_is_free([1.5, 3.5], [4.5, 3.5], grid, np.zeros(2), 1.))

    def test_shortest_eight_neighbor_route_and_no_corner_cutting(self):
        grid = np.ones((8, 8), bool)
        path = astar_path(grid, (1, 1), (5, 4))
        self.assertEqual(path[0], (1, 1))
        self.assertEqual(path[-1], (5, 4))
        self.assertAlmostEqual(sum(math.hypot(b[0]-a[0], b[1]-a[1]) for a, b in zip(path, path[1:])), 1+3*math.sqrt(2))
        grid = np.array([[True, False], [False, True]])
        self.assertIsNone(astar_path(grid, (0, 0), (1, 1)))

    def test_wall_requires_a_detour_and_blocked_or_outside_endpoints_fail(self):
        grid = np.ones((12, 12), bool)
        grid[5, :9] = False
        path = astar_path(grid, (2, 4), (9, 4))
        self.assertGreaterEqual(max(y for x, y in path), 9)
        self.assertTrue(all(grid[cell] for cell in path))
        for start, goal in [((5, 1), (9, 4)), ((2, 4), (5, 1)), ((-1, 0), (9, 4))]:
            self.assertIsNone(astar_path(grid, start, goal))


class GlobalNavigationTests(unittest.TestCase):
    def test_connector_clearance_uses_actual_obstacle_points(self):
        obs = cloud_batch([[]], obstacle_sets=[[[3.01, 2.01]]], positions=[[2.01, 2.01, 0., 0.]])
        result = planner(inflation=1.5).plan(obs, target((9.5, 4.5)))
        self.assertFalse(result.decision.valid[0])
        self.assertEqual(result.diagnostics[0]['status'], 'start_blocked')

    def test_continuous_goal_connector_uses_actual_clearance_at_cell_corner(self):
        observation = cloud_batch([[]], obstacle_sets=[[[5.5, 5.5]]], positions=[[1.5, 8.5, 0., 0.]])
        result = planner(inflation=1.5).plan(observation, target((7., 6.)))
        self.assertTrue(result.decision.valid[0])
        np.testing.assert_allclose(result.paths[0][-1], [7., 6.])

    def test_safe_proxy_is_inside_policy_arrival_radius_including_local_tolerance(self):
        engine = AStarPlanner({'params': {'allow_unknown': True, 'replan_interval': 20,
                                         'lookahead_distance': 4., 'obstacle_inflation_radius': 1.5}},
                              {'origin': [0., 0.], 'shape': [12, 12], 'resolution': 1., 'sharing': 'connected'},
                              1, clearance=0., goal_radius=1.5, waypoint_tolerance=.25)
        obs = cloud_batch([[]], obstacle_sets=[[[5.5, 5.5]]], positions=[[9.5, 5.5, 0., 0.]])
        result = engine.plan(obs, target((6.5, 5.5)))
        self.assertTrue(result.decision.valid[0])
        endpoint = result.paths[0][-1]
        self.assertGreaterEqual(np.linalg.norm(endpoint-[5.5, 5.5]), 1.5)
        self.assertLessEqual(np.linalg.norm(endpoint-[6.5, 5.5])+.25, 1.5)

    def test_safe_start_connector_can_leave_a_conservatively_blocked_start_cell(self):
        obs = cloud_batch([[]], obstacle_sets=[[[5.5, 5.5]]], positions=[[6.99, 5.9, 0., 0.]])
        result = planner(inflation=1.5).plan(obs, target((9.5, 5.5)))
        self.assertTrue(result.decision.valid[0])

    def test_new_corner_obstacle_replans_even_when_path_nodes_are_still_free(self):
        engine = planner()
        positions = [[2.5, 2.5, 0., 0.]]
        goal = target((7.5, 7.5))
        engine.plan(cloud_batch([[]], positions=positions), goal)
        result = engine.plan(cloud_batch([[]], obstacle_sets=[[[3.5, 2.5]]], positions=positions, step=1), goal)
        self.assertTrue(result.diagnostics[0]['replanned'])
        self.assertTrue(result.decision.valid[0])
        self.assertGreater(np.linalg.norm(result.decision.values[0]-[2.5, 2.5]), .5)

    def test_unknown_is_allowed_without_reading_a_truth_map(self):
        observation = cloud_batch([[]], positions=[[2.5, 4.5, 0., 0.]])
        allowed = planner().plan(observation, target())
        self.assertTrue(allowed.decision.valid[0])
        self.assertGreater(allowed.diagnostics[0]['unknown_cells'], 0)
        blocked = planner(False).plan(observation, target())
        self.assertFalse(blocked.decision.valid[0])
        self.assertIn(blocked.diagnostics[0]['status'], ['goal_blocked', 'no_path'])

    def test_waypoint_follows_detour_and_new_obstacle_invalidates_cached_path(self):
        engine = planner()
        observation = cloud_batch([[]], obstacle_sets=[[[5.5, y+.5] for y in range(9)]], positions=[[2.5, 4.5, 0., 0.]])
        first = engine.plan(observation, target())
        self.assertTrue(first.decision.valid[0])
        self.assertGreaterEqual(first.paths[0][:, 1].max(), 9.5)
        self.assertLess(first.decision.values[0, 0], 5.)
        second = engine.plan(cloud_batch([[]], step=1, positions=[[2.5, 4.5, 0., 0.]]), target())
        self.assertFalse(second.diagnostics[0]['replanned'])
        closed = engine.plan(cloud_batch([[]], obstacle_sets=[[[5.5, y+.5] for y in range(9, 12)]],
                                         positions=[[2.5, 4.5, 0., 0.]], step=2), target())
        self.assertTrue(closed.diagnostics[0]['replanned'])
        self.assertFalse(closed.decision.valid[0])
        self.assertEqual(closed.diagnostics[0]['status'], 'no_path')

    def test_inflated_wall_and_invalid_goal_do_not_fall_back_to_direct_drive(self):
        obs = cloud_batch([[]], obstacle_sets=[[[5.5, 4.5]]], positions=[[2.5, 4.5, 0., 0.]])
        result = planner(inflation=1.5).plan(obs, target())
        self.assertTrue(result.decision.valid[0])
        self.assertTrue(np.all(np.linalg.norm(result.paths[0]-[5.5, 4.5], axis=1) > 1.5))
        result = planner().plan(obs, target((5.5, 4.5)))
        self.assertFalse(result.decision.valid[0])
        self.assertEqual(result.diagnostics[0]['status'], 'goal_blocked')

    def test_new_episode_and_missing_goal_clear_old_paths(self):
        engine = planner()
        engine.plan(cloud_batch([[]], obstacle_sets=[[[5.5, 4.5]]], positions=[[2.5, 4.5, 0., 0.]]), target())
        result = engine.plan(cloud_batch([[]], positions=[[2.5, 4.5, 0., 0.]], episode=1), target((5.5, 4.5)))
        self.assertTrue(result.decision.valid[0])
        result = engine.plan(cloud_batch([[]], episode=1, step=1), target(valid=False))
        self.assertEqual(len(result.paths[0]), 0)
        self.assertFalse(result.decision.valid[0])

    def test_disconnected_agents_keep_separate_obstacle_maps(self):
        engine = AStarPlanner({'params': {'allow_unknown': True, 'replan_interval': 20,
                                         'lookahead_distance': 4., 'obstacle_inflation_radius': 0.}},
                              {'origin': [0., 0.], 'shape': [12, 12], 'resolution': 1., 'sharing': 'connected'}, 2, clearance=0.)
        positions = [[2.5, 4.5, 0., 0.], [2.5, 6.5, 0., 0.]]
        wall = [[5.5, y+.5] for y in range(12)]
        goals = PolicyDecision('goals', [[9.5, 4.5], [9.5, 6.5]], [True, True])
        result = engine.plan(cloud_batch([[], []], obstacle_sets=[wall, []], positions=positions), goals)
        np.testing.assert_array_equal(result.decision.valid, [False, True])
        result = engine.plan(cloud_batch([[], []], positions=positions, links=[[0, 1], [1, 0]], step=1), goals)
        self.assertFalse(result.decision.valid.any())
