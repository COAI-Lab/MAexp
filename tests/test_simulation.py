import ast
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from maexp.agents.vehicle import Vehicle, VehicleSpec
from maexp.agents.sensors import PointCloudLidar, RaycastLidar, DynamicBody
from maexp.core.config import load_config
from maexp.envs.maps import MapError, PointCloudMap
from maexp.envs.exploration import ExplorationEnv
from helpers import write_fixture


class VehicleTests(unittest.TestCase):
    def test_motion_uses_old_velocity_and_rear_axle_reference(self):
        vehicle = Vehicle([1., 2., 3., math.pi / 2], VehicleSpec())
        control = np.array([1., .2])
        vehicle.advance(control, .1)
        np.testing.assert_allclose(vehicle.state, [1., 2.3, 3.1, math.pi / 2 + .3 * math.tan(.2)], atol=1e-6)
        np.testing.assert_array_equal(control, [1., .2])

    def test_destroyed_vehicle_does_not_move(self):
        vehicle = Vehicle([1., 2., 3., 0.], VehicleSpec())
        vehicle.destroyed = True
        vehicle.advance([1., .2], .1)
        np.testing.assert_array_equal(vehicle.state, [1., 2., 3., 0.])

    def test_motion_matches_original_numpy_matrix_branch(self):
        path = Path(__file__).resolve().parents[2] / 'env_utils/agent_ft_v2.py'
        if not path.exists():
            self.skipTest('Original source is not present in a standalone checkout')
        tree = ast.parse(path.read_text())
        legacy_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Agent_explorer')
        function = next(node for node in legacy_class.body if isinstance(node, ast.FunctionDef) and node.name == 'get_linear_model_matrix')
        namespace = {'np': np}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
        original = SimpleNamespace(DT=.1, car_wide=1., is_destroy=False)
        for state, action in [([2., 3., 1., .5], [.4, -.3]), ([4., 8., -2., -.8], [-1., .2]), ([1., 1., 0., 3.1], [1., .5])]:
            with self.subTest(state=state):
                matrix, control_matrix, offset = namespace['get_linear_model_matrix'](original, state[2], state[3], action[1], is_tensor=False)
                expected = matrix @ np.asarray(state) + control_matrix @ np.asarray(action) + offset
                expected[3] = (expected[3] + math.pi) % (2 * math.pi) - math.pi
                vehicle = Vehicle(state, VehicleSpec())
                vehicle.advance(action, .1)
                np.testing.assert_allclose(vehicle.state, expected, atol=1e-6)


class SensorTests(unittest.TestCase):
    def sparse_map(self):
        return PointCloudMap('sparse', np.array([[1., 0.], [5., 0.]]),
                             np.array([[3., 0.]]), np.array([[3., 2.]]),
                             1., (-.5, 6.5, -.5, 3.5), ())

    def test_ray_cells_fill_sparse_samples_only_before_first_wall(self):
        sensor = RaycastLidar(self.sparse_map(), 6., 4, free_space='ray_cells')
        reading = sensor.observe([0., 0.])
        self.assertIn([2., 0.], reading.free_points.tolist())
        self.assertNotIn([4., 0.], reading.free_points.tolist())
        self.assertIn([3., 0.], reading.obstacle_points.tolist())
        np.testing.assert_array_equal(reading.visible_free, [True, False])

    def test_dynamic_hit_cuts_off_ray_cell_free_space(self):
        body = DynamicBody(np.empty((0, 2)), np.array([[1.5, -.4], [2.5, -.4], [2.5, .4], [1.5, .4]]))
        reading = RaycastLidar(self.sparse_map(), 6., 4, free_space='ray_cells').observe([0., 0.], [body])
        self.assertNotIn([2., 0.], reading.free_points.tolist())
        self.assertNotIn([3., 0.], reading.obstacle_points.tolist())
        np.testing.assert_allclose(reading.dynamic_points, [[1.5, 0.]])

    def test_original_sample_mode_remains_available(self):
        reading = RaycastLidar(self.sparse_map(), 6., 4).observe([0., 0.])
        self.assertIsNone(reading.free_points)
        np.testing.assert_array_equal(reading.visible_free, [True, False])

    def test_first_hit_cell_is_reported_when_entry_is_inside_range(self):
        reading = RaycastLidar(self.sparse_map(), 2.8, 4, free_space='ray_cells').observe([0., 0.])
        # Wall cell enters at 2.5 m; its representative center is at 3 m.
        self.assertIn([3., 0.], reading.obstacle_points.tolist())

    def test_wall_occludes_free_space_behind_it(self):
        free = np.array([[1., 0.], [3., 0.], [0., 3.]])
        wall = np.array([[2., 0.]])
        reading = PointCloudLidar(5., .989).observe([0., 0.], free, wall, np.empty((0, 2)))
        np.testing.assert_array_equal(reading.visible_free, [True, False, True])
        np.testing.assert_array_equal(reading.visible_boundary, [True])

    def test_other_robot_can_occlude_without_becoming_a_static_wall(self):
        reading = PointCloudLidar(5., .989).observe([0., 0.], np.array([[1., 0.]]), np.empty((0, 2)), np.array([[.5, 0.]]))
        np.testing.assert_array_equal(reading.visible_free, [False])
        self.assertEqual(len(reading.visible_boundary), 0)


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = write_fixture(self.temporary.name)
        self.config = load_config(self.path)
        self.map = PointCloudMap.load(self.config['environment']['map_root'], 'maze', 'fixture', 1.)

    def create(self):
        environment = ExplorationEnv(self.map, self.config)
        environment.reset()
        return environment

    def test_indoor_placeholder_is_removed_without_deleting_real_origin(self):
        directory = Path(self.temporary.name) / 'maps/indoor'
        directory.mkdir()
        original = {}
        for part in ['freespace', 'obstacles', 'boundary']:
            rows = [[0., 0., 0.], [2., 2., 0.]]
            if part != 'freespace':
                rows.append([0., 0., 0.])
            path = directory / ('fixture_' + part + '.npy')
            np.save(path, rows)
            original[path] = path.read_bytes()
        loaded = PointCloudMap.load(directory.parent, 'indoor', 'fixture', 1.)
        np.testing.assert_array_equal(loaded.freespace, [[2., 2.]])
        self.assertEqual(np.count_nonzero(np.all(loaded.obstacles == 0, axis=1)), 1)
        self.assertEqual(np.count_nonzero(np.all(loaded.boundary == 0, axis=1)), 1)
        for path, data in original.items():
            self.assertEqual(path.read_bytes(), data)

    def test_ray_measurements_reach_observation_and_snapshot_without_changing_packet(self):
        self.config['agents']['sensor'] = {'name': 'raycast_2d', 'num_beams': 360, 'free_space': 'ray_cells'}
        environment = self.create()
        frame = environment.observation()['agents'][0]
        self.assertEqual(frame.free_points.shape[1], 3)
        self.assertFalse(frame.free_points.flags.writeable)
        initial = environment.snapshot().explored.copy()
        self.assertEqual(len(initial), len(np.unique(np.concatenate([r.free_points for r in environment.readings]), axis=0)))
        environment.vehicles[0].state[:2] = [10., 10.]
        environment._sense()
        current = environment.observation()['agents'][0].free_points[:, :2]
        old_point = frame.free_points[0, :2]
        self.assertFalse(np.any(np.all(current == old_point, axis=1)))
        self.assertTrue(np.any(np.all(environment.snapshot().explored == old_point, axis=1)))
        environment.reset()
        self.assertEqual(environment.step_number, 0)
        np.testing.assert_array_equal(environment.snapshot().explored, initial)

    def test_snapshot_matches_post_step_state_and_exploration(self):
        environment = self.create()
        initial = environment.snapshot()
        environment.step([[1., 0.], [1., 0.]])
        environment.step([[1., 0.], [1., 0.]])
        scene = environment.snapshot()
        self.assertEqual(scene.step, 2)
        self.assertAlmostEqual(scene.elapsed, .2)
        self.assertAlmostEqual(scene.states[0, 0], 5.01, places=5)
        self.assertGreaterEqual(scene.coverage, initial.coverage)
        self.assertEqual(len(scene.trajectories[0]), 3)

    def test_invalid_joint_action_does_not_partially_advance_agents(self):
        environment = self.create()
        before = environment.snapshot()
        for controls in [[[1., 0.]], [[1., 0.], [float('nan'), 0.]], [[1., 0.], [3., 0.]]]:
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                environment.step(controls)
            np.testing.assert_array_equal(environment.snapshot().states, before.states)
            self.assertEqual(environment.snapshot().step, 0)

    def test_terminal_step_is_observable_and_cannot_be_advanced_again(self):
        environment = self.create()
        for _ in range(4):
            environment.step([[0., 0.], [0., 0.]])
        scene = environment.snapshot()
        self.assertTrue(scene.terminated)
        self.assertEqual(scene.termination_reason, 'max_steps')
        with self.assertRaises(RuntimeError):
            environment.step([[0., 0.], [0., 0.]])

    def test_collision_is_detected_and_destroyed_agent_freezes(self):
        self.config['agents']['initial_states'] = [[1., 10., -4., 0.], [20., 20., 0., 0.]]
        self.config['environment']['collision_threshold'] = .1
        self.config['environment']['dt'] = .25
        environment = self.create()
        environment.step([[0., 0.], [0., 0.]])
        first = environment.snapshot()
        self.assertTrue(first.collisions[0])
        environment.step([[0., 0.], [0., 0.]])
        np.testing.assert_array_equal(environment.snapshot().states[0], first.states[0])

    def test_invalid_map_data_and_initial_positions_fail(self):
        self.config['agents']['initial_states'][0][:2] = [-10., -10.]
        with self.assertRaises(ValueError):
            self.create()
        np.save(Path(self.temporary.name) / 'maps/maze/fixture_boundary.npy', [[float('nan'), 0., 0.]])
        with self.assertRaises(MapError):
            PointCloudMap.load(self.config['environment']['map_root'], 'maze', 'fixture', 1.)

    def test_communication_range_controls_observation_links(self):
        self.config['environment']['communication_range'] = 1.
        environment = self.create()
        np.testing.assert_array_equal(environment.observation()['communication_mask'], [[False, False], [False, False]])
        self.config['environment']['communication_range'] = 100.
        environment = self.create()
        np.testing.assert_array_equal(environment.observation()['communication_mask'], [[False, True], [True, False]])

    def test_failed_reset_preserves_the_previous_episode(self):
        environment = self.create()
        environment.step([[1., 0.], [1., 0.]])
        before = environment.snapshot()
        self.config['agents']['initial_states'] = [[5., 5., 0., 0.], [6., 5., 0., 0.]]
        with self.assertRaises(ValueError):
            environment.reset()
        after = environment.snapshot()
        np.testing.assert_array_equal(after.states, before.states)
        np.testing.assert_array_equal(after.collisions, before.collisions)
        self.assertEqual(after.step, before.step)
        self.assertEqual(after.episode, before.episode)
        self.assertEqual(after.coverage, before.coverage)
        environment.step([[1., 0.], [1., 0.]])
        self.assertEqual(environment.snapshot().step, 2)

    def test_random_initialization_uses_the_configured_collision_geometry(self):
        self.config['agents']['initial_states'] = None
        self.config['environment']['use_all_points_collision'] = True
        for seed in [1, 17, 18, 28]:
            with self.subTest(seed=seed):
                self.config['experiment']['seed'] = seed
                environment = self.create()
                self.assertFalse(environment.snapshot().collisions.any())
