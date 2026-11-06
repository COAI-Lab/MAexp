import unittest

import numpy as np

from maexp.policies.planning.frontier import bfs_distances, frontier_mask
from maexp.policies.planning.voronoi import VoronoiPolicy
from cloud_helpers import cloud_batch


def policy_config():
    return {'name': 'voronoi',
            'preprocessor': {'name': 'pointcloud_grid', 'origin': [0., 0.], 'shape': [12, 10], 'resolution': 1., 'sharing': 'connected'},
            'params': {'replan_interval': 20, 'reached_radius': .5, 'clear_radius': .5,
                       'cluster_radius': 1., 'min_cluster_size': 1, 'utility_radius': 2., 'random_goal': False}}


class FrontierTests(unittest.TestCase):
    def test_bfs_uses_known_free_space_instead_of_unknown_shortcuts(self):
        free = np.array([[1, 0, 0], [1, 0, 1], [1, 1, 1]], dtype=bool)
        distance = bfs_distances(free, (0, 0))
        self.assertEqual(distance[1, 2], 5.)
        self.assertTrue(np.isinf(distance[0, 2]))

    def test_frontiers_are_known_free_cells_beside_unknown_and_away_from_walls(self):
        free = np.zeros((5, 5), dtype=bool)
        free[1:4, 1:4] = True
        obstacles = np.zeros_like(free)
        obstacles[0, 2] = True
        frontier = frontier_mask(free, obstacles)
        self.assertTrue(frontier[3, 2])
        self.assertFalse(frontier[1, 2])
        self.assertFalse(frontier[2, 2])


class VoronoiTests(unittest.TestCase):
    def observation(self, step=0):
        points = [[x, y] for x in range(1, 10) for y in range(1, 8)]
        return cloud_batch([points, points], positions=[[2., 4., 0., 0.], [8., 4., 0., 0.]], links=[[0, 1], [1, 0]], step=step)

    def test_agents_receive_distinct_reachable_goals_in_their_voronoi_regions(self):
        policy = VoronoiPolicy(policy_config(), 2, seed=4)
        decision = policy.act(self.observation())
        self.assertEqual(decision.kind, 'goals')
        np.testing.assert_array_equal(decision.valid, [True, True])
        self.assertLess(decision.values[0, 0], 5.)
        self.assertGreater(decision.values[1, 0], 5.)
        self.assertFalse(np.array_equal(decision.values[0], decision.values[1]))

    def test_goals_are_held_between_replans_and_policy_resets(self):
        policy = VoronoiPolicy(policy_config(), 2, seed=4)
        first = policy.act(self.observation())
        second = policy.act(self.observation(step=1))
        np.testing.assert_array_equal(first.values, second.values)
        self.assertEqual(first.revision, second.revision)
        policy.reset()
        repeated = policy.act(self.observation())
        np.testing.assert_array_equal(first.values, repeated.values)

    def test_reconnection_reallocates_duplicate_locked_goals_immediately(self):
        policy = VoronoiPolicy(policy_config(), 2, seed=4)
        points = [[x, y] for x in range(1, 10) for y in range(1, 8)]
        positions = [[6., 6., 0., 0.], [8., 4., 0., 0.]]
        first = policy.act(cloud_batch([points, points], positions=positions))
        self.assertTrue(first.valid.all())
        np.testing.assert_array_equal(first.values[0], first.values[1])
        second = policy.act(cloud_batch([points, points], positions=positions, links=[[0, 1], [1, 0]], step=1))
        self.assertGreater(second.revision, first.revision)
        self.assertTrue(second.valid.all())
        np.testing.assert_array_equal(second.values[0], first.values[0])
        self.assertFalse(np.array_equal(second.values[0], second.values[1]))

    def test_no_frontier_and_collided_agents_have_invalid_finite_hold_targets(self):
        config = policy_config()
        config['preprocessor']['shape'] = [4, 4]
        policy = VoronoiPolicy(config, 1, seed=4)
        points = [[x, y] for x in range(4) for y in range(4)]
        decision = policy.act(cloud_batch([points]))
        self.assertFalse(decision.valid[0])
        self.assertTrue(np.isfinite(decision.values).all())
        policy.reset()
        decision = policy.act(cloud_batch([[[1., 1.]]], collided=[True]))
        self.assertFalse(decision.valid[0])
