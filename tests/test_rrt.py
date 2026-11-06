import unittest

import numpy as np

from cloud_helpers import cloud_batch
from maexp.policies.planning.frontier import bfs_distances, frontier_mask
from maexp.policies.preprocessors.pointcloud_grid import GridMap

from maexp.policies.planning.rrt import RRTPolicy


def policy_config(**parameters):
    params = {'replan_interval': 20, 'reached_radius': .5, 'clear_radius': .5,
              'cluster_radius': 1., 'min_cluster_size': 1, 'utility_radius': 3.,
              'random_goal': False, 'expand_distance': 2., 'max_iterations': 500,
              'frontier_sample_probability': .5, 'max_candidates': 8}
    params.update(parameters)
    return {'name': 'rrt', 'preprocessor': {
        'name': 'pointcloud_grid', 'origin': [0., 0.], 'shape': [24, 12],
        'resolution': 1., 'sharing': 'connected'}, 'params': params}


class RRTTests(unittest.TestCase):
    def choose(self, policy, free, start, obstacles=None, eligible=None):
        obstacles = np.zeros_like(free) if obstacles is None else obstacles
        grid = GridMap(free, obstacles, np.zeros(2), 1.)
        distances = bfs_distances(free & ~obstacles, np.floor(start).astype(int))
        if eligible is None:
            eligible = frontier_mask(free, obstacles) & np.isfinite(distances)
        states = np.array([[start[0], start[1], 0., 0.]])
        return policy._choose(grid, states, np.array([True]), 0, eligible,
                              ~free & ~obstacles, distances)

    def test_tree_must_grow_to_reach_distant_frontier_without_random_fallback(self):
        free = np.zeros((24, 12), dtype=bool)
        free[:20, :] = True
        policy = RRTPolicy(policy_config(), 1, seed=13)
        selected, diagnostics = self.choose(policy, free, [2.5, 6.5])
        self.assertIsNotNone(selected)
        self.assertEqual(selected[0], 19)
        self.assertGreater(diagnostics['nodes'], 3)
        self.assertGreater(diagnostics['iterations'], 3)
        self.assertGreater(diagnostics['candidates'], 0)
        self.assertLessEqual(diagnostics['candidates'], 8)
        self.assertLessEqual(diagnostics['iterations'], 500)

    def test_one_bounded_expansion_cannot_return_a_far_sample(self):
        free = np.zeros((24, 12), dtype=bool)
        free[:20, :] = True
        policy = RRTPolicy(policy_config(max_iterations=1, frontier_sample_probability=1.), 1, seed=13)
        selected, diagnostics = self.choose(policy, free, [2.5, 6.5])
        self.assertIsNone(selected)
        self.assertEqual(diagnostics['nodes'], 2)
        self.assertEqual(diagnostics['iterations'], 1)

    def test_uniform_workspace_sampling_also_finds_a_frontier(self):
        free = np.zeros((24, 12), dtype=bool)
        free[:20, :] = True
        policy = RRTPolicy(policy_config(frontier_sample_probability=0.), 1, seed=13)
        selected, diagnostics = self.choose(policy, free, [2.5, 6.5])
        self.assertIsNotNone(selected)
        self.assertEqual(selected[0], 19)
        self.assertGreater(diagnostics['nodes'], 3)

    def test_unknown_hit_returns_known_free_boundary_without_crossing_gap(self):
        free = np.zeros((10, 5), dtype=bool)
        free[:3, :] = True
        free[5:8, :] = True
        policy = RRTPolicy(policy_config(expand_distance=20., frontier_sample_probability=0.), 1, seed=4)
        # Include the disconnected frontiers to verify that tree edges themselves
        # cannot cross unknown space, even before the allocation reachability gate.
        selected, diagnostics = self.choose(policy, free, [1.5, 2.5], eligible=frontier_mask(free, np.zeros_like(free)))
        self.assertIsNotNone(selected)
        self.assertEqual(selected[0], 2)
        self.assertGreater(diagnostics['candidates'], 0)

    def test_static_wall_prevents_tree_from_reaching_frontiers_beyond_it(self):
        free = np.ones((10, 5), dtype=bool)
        free[8:, :] = False
        obstacles = np.zeros_like(free)
        obstacles[3, :] = True
        free[obstacles] = False
        policy = RRTPolicy(policy_config(expand_distance=20., max_iterations=25,
                                        frontier_sample_probability=1.), 1, seed=4)
        selected, diagnostics = self.choose(policy, free, [1.5, 2.5], obstacles,
                                             frontier_mask(free, obstacles))
        self.assertIsNone(selected)
        self.assertEqual(diagnostics['iterations'], 25)
        self.assertEqual(diagnostics['nodes'], 1)

    def test_tree_rejects_diagonal_corner_cutting(self):
        free = np.zeros((5, 5), dtype=bool)
        free[1, 1] = free[2, 2] = True
        obstacles = np.zeros_like(free)
        obstacles[1, 2] = obstacles[2, 1] = True
        eligible = np.zeros_like(free)
        eligible[2, 2] = True
        policy = RRTPolicy(policy_config(frontier_sample_probability=1., max_iterations=7), 1, seed=4)
        selected, diagnostics = self.choose(policy, free, [1.5, 1.5], obstacles, eligible)
        self.assertIsNone(selected)
        self.assertEqual(diagnostics['nodes'], 1)
        self.assertEqual(diagnostics['iterations'], 7)

    def test_no_frontier_has_finite_hold_target_and_no_search(self):
        config = policy_config()
        config['preprocessor']['shape'] = [4, 4]
        policy = RRTPolicy(config, 1, seed=4)
        decision = policy.act(cloud_batch([[[x, y] for x in range(4) for y in range(4)]]))
        self.assertFalse(decision.valid[0])
        self.assertTrue(np.isfinite(decision.values).all())
        search = decision.diagnostics['search'][0]
        self.assertEqual(search['status'], 'no_frontier')
        self.assertEqual(search['iterations'], 0)
        self.assertEqual(search['candidates'], 0)

    def test_seed_reset_and_episode_reset_reproduce_goals_and_search(self):
        points = [[x, y] for x in range(20) for y in range(12)]
        observation = cloud_batch([points], positions=[[2.5, 6.5, 0., 0.]])
        policy = RRTPolicy(policy_config(), 1, seed=13)
        first = policy.act(observation)
        self.assertTrue(first.valid[0])
        self.assertEqual(first.values[0, 0], 19.5)
        self.assertFalse(first.diagnostics['search'][0]['fallback'])
        first_values = first.values.copy()
        first_search = first.diagnostics['search']
        policy.reset()
        repeated = policy.act(observation)
        np.testing.assert_array_equal(first_values, repeated.values)
        self.assertEqual(first_search, repeated.diagnostics['search'])
        next_episode = dict(observation, episode=1)
        repeated = policy.act(next_episode)
        np.testing.assert_array_equal(first_values, repeated.values)
        self.assertEqual(first_search, repeated.diagnostics['search'])

    def test_tree_routes_around_wall_instead_of_sampling_through_it(self):
        free = np.zeros((24, 12), dtype=bool)
        free[:20, :] = True
        obstacles = np.zeros_like(free)
        obstacles[10, :8] = True
        free[obstacles] = False
        policy = RRTPolicy(policy_config(max_iterations=1500), 1, seed=13)
        selected, diagnostics = self.choose(policy, free, [2.5, 4.5], obstacles)
        self.assertIsNotNone(selected)
        self.assertEqual(selected[0], 19)
        self.assertGreater(diagnostics['nodes'], 10)

    def test_grid_boundary_start_can_grow_into_its_observed_cell(self):
        policy = RRTPolicy(policy_config(clear_radius=.1, frontier_sample_probability=1.), 1, seed=4)
        decision = policy.act(cloud_batch([[[2., 2.]]], positions=[[2., 2., 0., 0.]]))
        self.assertTrue(decision.valid[0])
        np.testing.assert_array_equal(decision.values[0], [2.5, 2.5])

    def test_metric_expansion_and_translated_grid_return_inside_cell_centers(self):
        config = policy_config(expand_distance=.25, max_iterations=30,
                               frontier_sample_probability=1.)
        config['preprocessor'].update(origin=[-10., 20.], resolution=.25)
        points = [[-10. + x * .25, 20. + y * .25] for x in range(20) for y in range(12)]
        policy = RRTPolicy(config, 1, seed=13)
        decision = policy.act(cloud_batch([points], positions=[[-9.375, 21.625, 0., 0.]]))
        self.assertTrue(decision.valid[0])
        self.assertEqual(decision.values[0, 0], -5.125)
        self.assertGreaterEqual(decision.values[0, 1], 20.125)
        self.assertLessEqual(decision.values[0, 1], 22.875)
        self.assertFalse(decision.diagnostics['search'][0]['fallback'])


if __name__ == '__main__':
    unittest.main()
