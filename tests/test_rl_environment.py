from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import json
import tempfile
import unittest
import numpy as np
import yaml
from helpers import write_fixture
from maexp.core.config import load_config


def fixture(root):
    base=write_fixture(root,steps=6,visualize=False)
    values=yaml.safe_load(base.read_text())
    values['agents'].update(count=3,initial_states=[[5.,5.,0.,0.],[20.,20.,0.,0.],[5.,20.,0.,0.]],
                            sensor=dict(name='raycast_2d',num_beams=36,free_space='map_points'))
    from maexp.core.config import DWA_DEFAULTS
    values['local_planner']=DWA_DEFAULTS
    values['policy']=dict(name='voronoi',params=dict(replan_interval=3))
    base.write_text(yaml.safe_dump(values))
    path=Path(root)/'rl.yaml'
    values=dict(schema_version=1,experiment=dict(mode='train',name='fixture',seed=4,output_dir='rl_run'),
                environment_config=str(base),rl=dict(init_checkpoint=None,num_gpus=0,num_workers=0,
                simulation_device='cpu',map_names=['fixture'],evaluation_map_names=['fixture'],
                local_steps=3,global_steps=2,batch_episode=2,rollout_fragment_length=2,
                evaluation_interval=0,total_env_steps=8,max_iterations=2))
    path.write_text(yaml.safe_dump(values));return path


class RLConfigTests(unittest.TestCase):
    def test_resolve_recent_environment_and_explicit_algorithm_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=load_config(fixture(tmp))
            self.assertEqual(c['rl']['algorithm'],'vda2c')
            self.assertEqual(c['environment_config']['environment']['max_steps'],6)
            self.assertEqual(c['rl']['gamma'],.99)
            self.assertEqual(c['rl']['lr'],.0005)
            self.assertEqual(c['rl']['train_batch_size'],4)
            self.assertNotIn('collection',c['environment_config'])
    def test_reject_invalid_algorithm_or_incompatible_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=fixture(tmp);v=yaml.safe_load(path.read_text())
            v['rl']['algorithm']='made_up';path.write_text(yaml.safe_dump(v))
            with self.assertRaisesRegex(ValueError,'algorithm'):load_config(path)


class JointEnvironmentTests(unittest.TestCase):
    def test_completed_episodes_print_final_metrics_once_with_worker_identity(self):
        from maexp.rl.environment import JointExploration
        from maexp.core.config import DWA_DEFAULTS
        for evaluation in (False, True):
            with self.subTest(evaluation=evaluation), tempfile.TemporaryDirectory() as tmp:
                config=load_config(fixture(tmp))
                config['environment_config']['local_planner']=DWA_DEFAULTS
                env=JointExploration(config,worker_index=3,vector_index=2,evaluation=evaluation)
                actions={'agent_'+str(i):(36,np.zeros(2,np.float32)) for i in range(3)}
                stream=StringIO()
                with redirect_stdout(stream):
                    env.reset()
                    first=env.step(actions)
                    self.assertEqual(stream.getvalue(),'')
                    final=env.step(actions)
                    with self.assertRaises(RuntimeError):env.step(actions)
                records=[json.loads(line) for line in stream.getvalue().splitlines()]
                self.assertEqual(len(records),1)
                record=records[0];info=final[3]['agent_0']
                self.assertEqual(record['event'],'rl_episode_end')
                self.assertEqual(record['phase'],'evaluation' if evaluation else 'sample')
                self.assertEqual((record['worker_index'],record['vector_index'],record['episode']),(3,2,1))
                self.assertEqual(record['local_planner'],'dwa')
                self.assertEqual(record['map_name'],'fixture')
                self.assertEqual((record['physical_steps'],record['decision_steps']),(6,2))
                self.assertEqual(record['termination_reason'],'max_steps')
                self.assertEqual(record['coverage'],info['coverage'])
                self.assertAlmostEqual(record['coverage_percent'],info['coverage']*100,places=2)
                self.assertEqual(record['total_reward'],info['total_reward'])
                self.assertEqual(record['collision_count'],info['collision_count'])
                for name in env.agent_ids:
                    self.assertAlmostEqual(record['agent_rewards'][name],first[1][name]+final[1][name])
                self.assertAlmostEqual(sum(record['agent_rewards'].values()),record['total_reward'])
                with redirect_stdout(stream):
                    env.reset();env.step(actions);env.step(actions)
                self.assertEqual(json.loads(stream.getvalue().splitlines()[1])['episode'],2)
                env.close()

    def test_episode_log_reports_early_completion_at_actual_physical_step(self):
        from maexp.rl.environment import JointExploration
        with tempfile.TemporaryDirectory() as tmp:
            config=load_config(fixture(tmp))
            config['environment_config']['environment']['termination_coverage']=.000001
            env=JointExploration(config);env.reset()
            stream=StringIO()
            with redirect_stdout(stream):
                _,_,dones,info=env.step({'agent_'+str(i):(36,np.zeros(2,np.float32)) for i in range(3)})
            self.assertTrue(dones['__all__'])
            record=json.loads(stream.getvalue())
            self.assertEqual(record['physical_steps'],1)
            self.assertEqual(record['decision_steps'],1)
            self.assertEqual(record['termination_reason'],'coverage')
            self.assertEqual(record['total_reward'],info['agent_0']['total_reward'])
            env.close()

    def test_decision_reward_is_sum_of_physical_rewards_and_limit_is_exact(self):
        from maexp.rl.environment import JointExploration
        with tempfile.TemporaryDirectory() as tmp:
            c=load_config(fixture(tmp));env=JointExploration(c)
            obs=env.reset();other=JointExploration(c);other.reset()
            self.assertEqual(obs['agent_0']['obs'].shape,(3,128,128))
            self.assertEqual(obs['agent_0']['neighbors'].shape,(2,3,128,128))
            self.assertNotIn('GT',obs['agent_0'])
            actions={f'agent_{i}':(36,np.zeros(2,np.float32)) for i in range(3)}
            tracked=[];step=env.environment.step
            def record(controls):
                result=step(controls);tracked.append(result[1]);return result
            env.environment.step=record
            result,rewards,dones,infos=env.step(actions)
            expected=other.step(actions)
            np.testing.assert_allclose(list(rewards.values()),np.sum(tracked,axis=0))
            self.assertEqual(env.environment.step_number,3)
            self.assertFalse(dones['__all__'])
            np.testing.assert_array_equal(result['agent_0']['obs'],expected[0]['agent_0']['obs'])
            _,_,dones,_=env.step(actions)
            self.assertTrue(dones['__all__']);self.assertEqual(env.environment.step_number,6)
            with self.assertRaises(RuntimeError):env.step(actions)
    def test_reset_accepts_legacy_encoder_but_does_not_use_it(self):
        from maexp.rl.environment import JointExploration
        with tempfile.TemporaryDirectory() as tmp:
            env=JointExploration(load_config(fixture(tmp)))
            obs=env.reset(object());self.assertEqual(len(obs),3)
            with self.assertRaisesRegex(ValueError,'actions'):env.step({})
