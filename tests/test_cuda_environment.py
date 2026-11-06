"""Real CUDA regression checks; run outside the sandbox on a GPU host."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

try:
    import torch
    CUDA = torch.cuda.is_available()
except ImportError:
    CUDA = False

from maexp.agents.sensors import RaycastLidar, DynamicBody, build_sensor
from maexp.agents.vehicle import Vehicle, VehicleSpec
from maexp.core.config import load_config
from maexp.envs.exploration import ExplorationEnv
from maexp.envs.maps import PointCloudMap
from helpers import write_fixture


@unittest.skipUnless(CUDA, 'CUDA device unavailable')
class CUDAEnvironmentTests(unittest.TestCase):
    def compare_readings(self, expected, actual):
        for key in ['visible_free', 'visible_boundary', 'free_points', 'obstacle_points']:
            left, right = getattr(expected, key), getattr(actual, key)
            if left is None:
                self.assertIsNone(right)
            else:
                np.testing.assert_array_equal(left, right, err_msg=key)
        np.testing.assert_allclose(expected.dynamic_points, actual.dynamic_points, atol=1e-6, rtol=0)

    def test_sparse_edge_corner_dynamic_and_outside_rays_match_cpu(self):
        free = np.array([[1., 0.], [5., 0.], [0., 2.], [2., 2.]], np.float32)
        obstacles = np.array([[3., 0.], [1., 2.]], np.float32)
        scene = PointCloudMap('sparse', free, obstacles, obstacles, 1., (-.5,6.5,-.5,3.5), ())
        body = DynamicBody(np.empty((0,2)), np.array([[1.5,-.4],[2.5,-.4],[2.5,.4],[1.5,.4]]))
        for mode in ['map_points', 'ray_cells']:
            for beams in [4, 8, 360]:
                for distance in [2.8, 6.]:
                    settings = {'lidar_range':distance, 'sensor':{'name':'raycast_2d','num_beams':beams,'free_space':mode}}
                    gpu = build_sensor(settings, scene, device='cuda')
                    cpu = RaycastLidar(scene, distance, beams, mode)
                    for center in [[0.,0.], [.5,.5], [1.5,.5], [2.5,-.5], [-2.,0.]]:
                        for bodies in [[], [body]]:
                            with self.subTest(mode=mode,beams=beams,distance=distance,center=center,bodies=len(bodies)):
                                self.compare_readings(cpu.observe(center,bodies), gpu.observe(center,bodies))
                    self.assertEqual(gpu.device.type, 'cuda')

    def test_random_rotated_vehicles_and_noncontiguous_map_points_match_cpu(self):
        rng = np.random.default_rng(123)
        grid = np.indices((20,20)).reshape(2,-1).T.astype(np.float32)
        occupied = rng.random(len(grid)) < .15
        obstacles = np.asfortranarray(grid[occupied])
        scene = PointCloudMap('random', np.asfortranarray(grid[~occupied]), obstacles, obstacles,
                              1., (-.5,19.5,-.5,19.5), ())
        for mode in ['map_points', 'ray_cells']:
            settings = {'lidar_range':8., 'sensor':{'name':'raycast_2d','num_beams':360,'free_space':mode}}
            cpu, gpu = RaycastLidar(scene,8.,360,mode), build_sensor(settings,scene,device='cuda')
            for _ in range(20):
                center = rng.uniform(0,19,2)
                vehicles = [Vehicle([*rng.uniform(0,19,2),0.,rng.uniform(-np.pi,np.pi)],VehicleSpec()) for _ in range(3)]
                bodies = [DynamicBody(v.body_points(),v.footprint()) for v in vehicles]
                self.compare_readings(cpu.observe(center,bodies),gpu.observe(center,bodies))

    def test_batched_environment_observations_rewards_and_collisions_match_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_fixture(tmp, steps=20, visualize=False))
            config['agents']['sensor'] = {'name':'raycast_2d','num_beams':360,'free_space':'map_points'}
            scene = PointCloudMap.load(config['environment']['map_root'], 'maze', 'fixture', 1.)
            for body_collision in [False, True]:
                config['environment']['use_all_points_collision'] = body_collision
                cpu = ExplorationEnv(scene, config)
                options = deepcopy(dict(config)); options['runtime']['simulation_device'] = 'cuda'
                gpu = ExplorationEnv(scene, options)
                self.assertEqual(gpu.sensor.device.type, 'cuda')
                for repetition in range(2):
                    cpu.reset(); gpu.reset()
                    for _ in range(10):
                        a, ar, ad = cpu.step([[.5,.1],[.3,-.2]])
                        b, br, bd = gpu.step([[.5,.1],[.3,-.2]])
                        np.testing.assert_array_equal(ar,br)
                        self.assertEqual(ad,bd)
                        self.assertEqual(cpu.coverage,gpu.coverage)
                        for left,right in zip(a['agents'],b['agents']):
                            for key in ['free_points','obstacle_points','dynamic_points','state']:
                                np.testing.assert_array_equal(getattr(left,key),getattr(right,key))
                    for positions in [[[.2,10.],[20.,20.]], [[5.,5.],[5.1,5.]], [[-1.,5.],[20.,20.]]]:
                        for env in [cpu,gpu]:
                            for vehicle,position in zip(env.vehicles,positions):vehicle.state[:2]=position
                        np.testing.assert_array_equal(cpu._collision_flags(cpu.vehicles),gpu._collision_flags(gpu.vehicles))

    def test_collision_threshold_preserves_numpy_scalar_precision(self):
        boundary = np.array([[0.,0.]],np.float32)
        scene = PointCloudMap('threshold',np.array([[2.,2.]],np.float32),boundary,boundary,
                              1.,(-10.,10.,-10.,10.),())
        gpu = build_sensor({'lidar_range':3.,'sensor':{'name':'raycast_2d','num_beams':4}},scene,device='cuda')
        for threshold in [.7,.75,1.1,2.25]:
            for x in [np.nextafter(np.float32(threshold),np.float32(-np.inf)),np.float32(threshold),
                      np.nextafter(np.float32(threshold),np.float32(np.inf))]:
                points = np.array([[x,0.]],np.float32)
                expected = np.linalg.norm(points[:,None,:]-boundary[None,:,:],axis=2).min() < threshold
                with self.subTest(threshold=threshold,x=x):
                    self.assertEqual(bool(gpu.collision_flags([points],threshold,False)[0]),bool(expected))

    def test_collection_writes_identical_samples_and_one_final_frame(self):
        from maexp.runners.batch import run_batch
        with tempfile.TemporaryDirectory() as tmp:
            path = write_fixture(tmp,steps=12,visualize=True)
            values = yaml.safe_load(path.read_text())
            values['agents']['sensor'] = {'name':'raycast_2d','num_beams':360}
            values['policy'] = {'name':'voronoi'}
            values['local_planner'] = {'name':'dwa'}
            # A small format-equivalence fixture, independent of production acceptance.
            values['collection'] = {'sample_every_n_steps':2,'min_episode_coverage':0.,
                                    'min_return':-1.e6,'preview_samples':0}
            values['visualization'].update(save_on_reset=False,save_every_n_steps=13)
            runs = []
            for device in ['cpu','cuda']:
                values['runtime']['simulation_device'] = device
                values['experiment']['output_dir'] = str(Path(tmp)/device)
                path.write_text(yaml.safe_dump(values))
                directory = run_batch(load_config(path)); runs.append(directory)
                self.assertEqual(len(list((directory/'visualizations').rglob('*.png'))),1)
            cpu = sorted((runs[0]/'episodes').rglob('step_*.npz'))
            gpu = sorted((runs[1]/'episodes').rglob('step_*.npz'))
            self.assertGreater(len(cpu),0)
            self.assertEqual(len(cpu),len(gpu))
            for a,b in zip(cpu,gpu):
                with np.load(a) as left,np.load(b) as right:
                    self.assertEqual(set(left.files),set(right.files))
                    for key in left.files:np.testing.assert_array_equal(left[key],right[key],err_msg=key)


if __name__ == '__main__': unittest.main()
