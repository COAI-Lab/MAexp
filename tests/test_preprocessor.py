from dataclasses import replace
import unittest

import numpy as np

from maexp.policies.preprocessors.pointcloud_grid import PointCloudGridPreprocessor
from cloud_helpers import cloud_batch


class GridPreprocessorTests(unittest.TestCase):
    def create(self, count=1):
        return PointCloudGridPreprocessor({'origin': [0., 0.], 'shape': [8, 8], 'resolution': 1., 'sharing': 'connected'}, count)

    def test_world_points_become_xy_cells_without_dynamic_obstacle_memory(self):
        processor = self.create()
        prepared = processor.process(cloud_batch([[[2., 3.]]], [[[4., 1.]]], [[[3., 3.]]]))
        self.assertTrue(prepared.maps[0].free[2, 3])
        self.assertTrue(prepared.maps[0].obstacles[4, 1])
        self.assertFalse(prepared.maps[0].obstacles[3, 3])

    def test_history_accumulates_inside_policy_and_reset_clears_it(self):
        processor = self.create()
        processor.process(cloud_batch([[[2., 3.]]]))
        prepared = processor.process(cloud_batch([[[3., 4.]]], step=1))
        self.assertTrue(prepared.maps[0].free[2, 3])
        self.assertTrue(prepared.maps[0].free[3, 4])
        processor.reset()
        prepared = processor.process(cloud_batch([[[3., 4.]]]))
        self.assertFalse(prepared.maps[0].free[2, 3])

    def test_new_episode_also_clears_old_measurements(self):
        processor = self.create()
        processor.process(cloud_batch([[[2., 3.]]]))
        prepared = processor.process(cloud_batch([[]], episode=1))
        self.assertFalse(prepared.maps[0].free[2, 3])

    def test_disconnected_agents_do_not_receive_new_measurements(self):
        processor = self.create(count=2)
        positions = [[1., 1., 0., 0.], [6., 6., 0., 0.]]
        first = processor.process(cloud_batch([[[2., 2.]], [[5., 5.]]], positions=positions))
        self.assertFalse(first.maps[0].free[5, 5])
        connected = processor.process(cloud_batch([[], []], positions=positions, links=[[0, 1], [1, 0]], step=1))
        self.assertTrue(connected.maps[0].free[5, 5])
        disconnected = processor.process(cloud_batch([[], [[5., 6.]]], positions=positions, step=2))
        self.assertTrue(disconnected.maps[0].free[5, 5])
        self.assertFalse(disconnected.maps[0].free[5, 6])

    def test_coordinate_frame_and_grid_extent_are_explicit(self):
        processor = self.create()
        observation = cloud_batch([[[2., 2.]]])
        observation['agents'] = (replace(observation['agents'][0], frame='sensor'),)
        with self.assertRaisesRegex(ValueError, 'world'):
            processor.process(observation)
        with self.assertRaisesRegex(ValueError, 'grid'):
            processor.process(cloud_batch([[[8., 2.]]]))

    def test_returned_grid_does_not_expose_mutable_policy_memory(self):
        prepared = self.create().process(cloud_batch([[[2., 3.]]]))
        with self.assertRaises(ValueError):
            prepared.maps[0].free[2, 3] = False
