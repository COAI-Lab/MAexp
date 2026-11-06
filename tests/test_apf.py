import unittest

import numpy as np

from cloud_helpers import cloud_batch
from maexp.policies.planning.apf import APFPolicy
from maexp.policies.planning.frontier import bfs_distances
from maexp.policies.preprocessors.pointcloud_grid import GridMap


def policy_config(**parameters):
    params = {'replan_interval': 20, 'reached_radius': .25, 'clear_radius': .25,
              'cluster_radius': 0., 'min_cluster_size': 1, 'utility_radius': 2.,
              'random_goal': False, 'k_attract': 1., 'k_agents': 1.,
              'agent_influence_radius': 5., 'num_iters': 100,
              'repeat_penalty': .5, 'max_clusters': 16}
    params.update(parameters)
    return {'name': 'apf',
            'preprocessor': {'name': 'pointcloud_grid', 'origin': [0., 0.],
                             'shape': [12, 12], 'resolution': 1., 'sharing': 'connected'},
            'params': params}


def choose(policy, free, targets, states, active=None, obstacles=None):
    grid = GridMap(free, np.zeros_like(free) if obstacles is None else obstacles,
                   np.zeros(2), 1.)
    states = np.asarray(states, dtype=np.float32)
    eligible = np.zeros_like(free)
    for cell in targets:
        eligible[cell] = True
    if active is None:
        active = np.ones(len(states), dtype=bool)
    return policy._choose(grid, states, np.asarray(active), 0, eligible,
                          ~free & ~grid.obstacles,
                          bfs_distances(free, grid.world_to_cells(states[0])))


class APFTests(unittest.TestCase):
    def test_zero_clear_radius_keeps_nearby_frontiers_available(self):
        points = [[x, y] for x in range(2, 10) for y in range(2, 10)]
        observation = cloud_batch([points], positions=[[5.5, 5.5, 0., 0.]])
        filtered = APFPolicy(policy_config(clear_radius=15.), 1, seed=7)
        self.assertFalse(filtered.act(observation).valid[0])
        unfiltered = APFPolicy(policy_config(clear_radius=0.), 1, seed=7)
        self.assertTrue(unfiltered.act(observation).valid[0])

    def test_geodesic_field_reaches_frontier_around_obstacle_detour(self):
        free = np.zeros((7, 7), dtype=bool)
        free[1, 1:6] = True
        free[1:6, 5] = True
        free[5, 1:6] = True
        original = free.copy()
        obstacles = ~free
        policy = APFPolicy(policy_config(), 1, seed=7)
        target, diagnostics = choose(policy, free, [(5, 1)], [[1.5, 1.5]], obstacles=obstacles)
        self.assertEqual(tuple(target), (5, 1))
        self.assertGreaterEqual(diagnostics['iterations'], 11)
        self.assertEqual(diagnostics['status'], 'frontier_reached')
        np.testing.assert_array_equal(free, original)
        np.testing.assert_array_equal(obstacles, ~original)

    def test_active_agent_repulsion_changes_frontier_choice(self):
        free = np.ones((11, 11), dtype=bool)
        states = [[5.5, 5.5], [1.5, 5.5]]
        policy = APFPolicy(policy_config(k_agents=10.), 2, seed=2)
        target, _ = choose(policy, free, [(1, 5), (9, 5)], states)
        self.assertEqual(tuple(target), (9, 5))
        policy.reset()
        inactive_target, _ = choose(policy, free, [(1, 5), (9, 5)], states, [True, False])
        unrepelled = APFPolicy(policy_config(k_agents=0.), 2, seed=2)
        baseline, _ = choose(unrepelled, free, [(1, 5), (9, 5)], states)
        np.testing.assert_array_equal(inactive_target, baseline)

    def test_iteration_bound_never_returns_intermediate_free_cell(self):
        policy = APFPolicy(policy_config(num_iters=1), 1, seed=7)
        target, diagnostics = choose(policy, np.ones((12, 12), dtype=bool),
                                     [(10, 1)], [[1.5, 1.5]])
        self.assertIsNone(target)
        self.assertEqual(diagnostics['iterations'], 1)
        self.assertEqual(diagnostics['status'], 'iteration_limit')

    def test_small_clusters_are_rejected_and_cluster_count_is_bounded(self):
        free = np.ones((12, 12), dtype=bool)
        target, diagnostics = choose(APFPolicy(policy_config(min_cluster_size=2), 1, 7),
                                     free, [(2, 2), (9, 9)], [[5.5, 5.5]])
        self.assertIsNone(target)
        self.assertEqual(diagnostics['clusters'], 0)
        _, diagnostics = choose(APFPolicy(policy_config(max_clusters=1), 1, 7),
                                free, [(2, 2), (9, 9)], [[5.5, 5.5]])
        self.assertEqual(diagnostics['clusters'], 1)

    def test_cluster_weight_outweighs_distance_when_capping_the_field(self):
        policy = APFPolicy(policy_config(cluster_radius=1., max_clusters=1), 1, seed=7)
        target, diagnostics = choose(policy, np.ones((12, 12), dtype=bool),
                                     [(2, 6), (10, 5), (10, 6)], [[6.5, 6.5]])
        self.assertIn(tuple(target), [(10, 5), (10, 6)])
        self.assertEqual(diagnostics['clusters'], 1)

    def test_goals_are_cell_centers_held_and_reproduced_after_reset(self):
        points = [[x, y] for x in range(2, 10) for y in range(2, 10)]
        observation = cloud_batch([points], positions=[[5.5, 5.5, 0., 0.]])
        policy = APFPolicy(policy_config(), 1, seed=7)
        first = policy.act(observation)
        self.assertTrue(first.valid[0])
        initial_goal = first.values.copy()
        np.testing.assert_array_equal(initial_goal % 1., .5)
        second = policy.act(cloud_batch([points], positions=[[5.5, 5.5, 0., 0.]], step=1))
        np.testing.assert_array_equal(second.values, initial_goal)
        self.assertEqual(first.revision, second.revision)
        policy.reset()
        repeated = policy.act(observation)
        np.testing.assert_array_equal(repeated.values, initial_goal)

    def test_no_frontier_and_inactive_agents_hold_finite_invalid_goals(self):
        points = [[x, y] for x in range(12) for y in range(12)]
        policy = APFPolicy(policy_config(), 1, seed=7)
        for observation in (cloud_batch([points]), cloud_batch([[]], collided=[True], step=1)):
            decision = policy.act(observation)
            self.assertFalse(decision.valid[0])
            self.assertTrue(np.isfinite(decision.values).all())


if __name__ == '__main__':
    unittest.main()
