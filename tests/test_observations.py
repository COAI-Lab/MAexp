import tempfile
import unittest

import numpy as np

from maexp.core.config import load_config
from maexp.envs.exploration import ExplorationEnv
from maexp.envs.maps import PointCloudMap
from helpers import write_fixture


class PointCloudObservationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.config = load_config(write_fixture(self.temporary.name))
        self.map = PointCloudMap.load(self.config['environment']['map_root'], 'maze', 'fixture', 1.)
        self.environment = ExplorationEnv(self.map, self.config)
        self.environment.reset()

    def test_observation_is_current_world_cloud_with_time_and_sensor_origin(self):
        observation = self.environment.observation()
        self.assertNotIn('known_free', observation)
        self.assertNotIn('known_obstacles', observation)
        self.assertNotIn('coverage', observation)
        self.assertNotIn('map', observation)
        frame = observation['agents'][0]
        self.assertEqual(frame.frame, 'world')
        self.assertEqual(frame.agent_id, 0)
        self.assertEqual(frame.timestamp, 0.)
        np.testing.assert_allclose(frame.origin, [5.75, 5., 0.])
        self.assertEqual(frame.free_points.shape[1], 3)
        self.assertEqual(frame.obstacle_points.shape[1], 3)
        np.testing.assert_allclose(frame.free_points[:, 2], 0.)

    def test_old_explored_points_do_not_appear_in_current_sensor_range(self):
        first = self.environment.observation()['agents'][0].free_points.copy()
        self.environment.vehicles[0].state[:2] = [12., 5.]
        self.environment._sense()
        current = self.environment.observation()['agents'][0]
        self.assertTrue(np.all(np.linalg.norm(current.free_points[:, :2] - current.origin[:2], axis=1) <= 3. + 1e-6))
        self.assertFalse(any(np.all(point == first[0]) for point in current.free_points))
        self.assertGreater(len(self.environment.snapshot().explored), 0)

    def test_returned_arrays_cannot_modify_simulation_or_other_frames(self):
        frame = self.environment.observation()['agents'][0]
        before = self.environment.snapshot().states.copy()
        with self.assertRaises(ValueError):
            frame.state[0] = -100.
        np.testing.assert_array_equal(self.environment.snapshot().states, before)

    def test_empty_cloud_is_well_formed_and_time_advances(self):
        self.environment.sensor.range = .001
        self.environment.step([[0., 0.], [0., 0.]])
        observation = self.environment.observation()
        frame = observation['agents'][0]
        self.assertEqual(frame.free_points.shape, (0, 3))
        self.assertEqual(frame.obstacle_points.shape, (0, 3))
        self.assertEqual(frame.dynamic_points.shape, (0, 3))
        self.assertEqual(observation['step'], 1)
        self.assertAlmostEqual(observation['timestamp'], .1)
        self.assertAlmostEqual(frame.timestamp, .1)
