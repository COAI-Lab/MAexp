"""Fixed evaluation cadence and optional event-driven collection decisions."""
from copy import deepcopy
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import yaml
from cloud_helpers import cloud_batch
from maexp.core.config import ConfigError, load_config
from maexp.policies.factory import build_policy
from test_planning_run import planning_fixture
from test_voronoi import policy_config


class PolicyTimingTests(unittest.TestCase):
    def test_off_tick_astar_rejection_disables_without_allocating_again(self):
        from maexp.runners.simulation import _plan_decision
        config=policy_config();config['params']['async_replan']=False
        policy=build_policy(config,1,4)
        points=[[x,y] for x in range(1,10) for y in range(1,8)]
        first=policy.act(cloud_batch([points],positions=[[5.,4.,0.,0.]]))
        self.assertTrue(first.valid[0])
        class RejectPlanner:
            def plan(self, observation, decision):
                return SimpleNamespace(diagnostics=[dict(status='no_path' if decision.valid[0] else 'inactive')])
        decision,_=_plan_decision(policy,cloud_batch([points],positions=[[5.,4.,0.,0.]],step=1),RejectPlanner())
        self.assertFalse(decision.valid[0])
        self.assertEqual(decision.revision,first.revision)
        self.assertEqual(policy.last_decision_step,0)

    def test_fixed_ticks_hold_reached_goals_but_receive_new_neighbor_information(self):
        for name, interval in product(('voronoi', 'apf', 'rrt'), (15, 20)):
            with self.subTest(name=name, interval=interval):
                config = policy_config();config['name'] = name
                config['params']['async_replan'] = False
                config['params']['replan_interval'] = interval
                policy = build_policy(config, 2, 4)
                seen = []
                def allocate(grid, states, active, previous, locked, excluded=None):
                    seen.append((grid.free.copy(), states.copy()))
                    n = len(states)
                    return states[:, :2].copy(), active.copy(), 0, grid.world_to_cells(states[:, :2])
                policy._allocate = allocate
                first = policy.act(cloud_batch([[[2, 2]], [[8, 4]]], positions=[[2.,2.,0.,0.],[8.,4.,0.,0.]]))
                for step in range(1,interval):
                    current = policy.act(cloud_batch([[], [[9,5]]], positions=[[2.,2.,0.,0.],[9.,4.,0.,0.]],
                                                    links=[[0,1],[1,0]], step=step))
                    self.assertEqual(current.revision, first.revision)
                    np.testing.assert_array_equal(current.values, first.values)
                self.assertEqual(len(seen), 2)  # Initial disconnected groups only.
                self.assertTrue(policy.preprocessor.free[0,9,5])
                policy.act(cloud_batch([[], []],positions=[[2.,2.,0.,0.],[9.,4.,0.,0.]],links=[[0,1],[1,0]],step=interval))
                self.assertEqual(len(seen), 3)
                self.assertTrue(seen[-1][0][9,5])
                np.testing.assert_array_equal(seen[-1][1][1,:2], [9.,4.])

    def test_fixed_ticks_do_not_retry_invalid_or_blocked_goals_and_collision_still_disables(self):
        config=policy_config();config['params']['async_replan']=False
        policy=build_policy(config,1,4)
        count=[]
        def allocate(grid,states,active,previous,locked,excluded=None):
            count.append(1)
            return states[:,:2].copy(), active.copy(), 0, grid.world_to_cells(states[:,:2])
        policy._allocate=allocate
        first=policy.act(cloud_batch([[[2,2]]],positions=[[2.,2.,0.,0.]]))
        policy.report_navigation_result(cloud_batch([[[2,2]]],positions=[[2.,2.,0.,0.]]),first,['no_path'])
        decision=policy.act(cloud_batch([[]],positions=[[2.,2.,0.,0.]],obstacle_sets=[[[2,2]]],step=1))
        self.assertFalse(decision.valid[0]);self.assertEqual(len(count),1)
        policy.act(cloud_batch([[]],positions=[[2.,2.,0.,0.]],step=20))
        self.assertEqual(len(count),2)
        decision=policy.act(cloud_batch([[]],positions=[[2.,2.,0.,0.]],collided=[True],step=21))
        self.assertFalse(decision.valid[0]);self.assertEqual(len(count),2)

    def test_evaluation_default_and_collection_override_are_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=planning_fixture(Path(tmp),visualize=False)
            values=yaml.safe_load(path.read_text())
            values['experiment']['mode']='evaluate'
            np.savez(Path(tmp)/'cases.npz', text_set=np.zeros((1,2,4)), test_id=[0])
            values['evaluation']=dict(testset='cases.npz',map_names=['fixture'])
            for name in ('voronoi','apf','rrt'):
                values['policy']['name']=name
                path.write_text(yaml.safe_dump(values))
                self.assertFalse(load_config(path)['policy']['params']['async_replan'])
            values.pop('evaluation');values['experiment']['mode']='simulate'
            values['collection']={}
            path.write_text(yaml.safe_dump(values))
            self.assertTrue(load_config(path)['policy']['params']['async_replan'])
            values['policy']['params']['async_replan']=False
            path.write_text(yaml.safe_dump(values))
            self.assertFalse(load_config(path)['policy']['params']['async_replan'])
            values['policy']['params']['async_replan']='false'
            path.write_text(yaml.safe_dump(values))
            with self.assertRaises(ConfigError): load_config(path)
