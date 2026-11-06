import importlib.util
import unittest
if importlib.util.find_spec('ray') is None:
    raise unittest.SkipTest('MARLlib environment required')
import numpy as np
import torch
from maexp.models.taskexp import TaskExpModel


class RLModelTests(unittest.TestCase):
    def test_pretrained_actor_uses_rl_threshold_and_exports_it(self):
        import tempfile
        from pathlib import Path
        from maexp.rl.model import MARLViTModel
        from maexp.rl.backend import observation_space,action_space
        from maexp.models.checkpoint import load_actor
        custom=dict(init_checkpoint=None,region_threshold=100.,fit_map=True,num_agents=3,
            model_arch_args=dict(mixer_embedding=256),global_state_flag=False,space_obs=observation_space())
        source=MARLViTModel(observation_space(),action_space(),68,dict(custom_model_config=custom),'source')
        images=torch.zeros(1,3,128,128)
        images[:,1]=(110./256.-.171)/.3323
        self.assertFalse(source.actor.region_mask(images).any())
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint=Path(tmp)/'pretrained.pt';source.export_native_actor(checkpoint)
            custom=dict(custom,init_checkpoint=str(checkpoint),region_threshold=125.)
            model=MARLViTModel(observation_space(),action_space(),68,dict(custom_model_config=custom),'test')
            self.assertTrue(model.actor.region_mask(images).all())
            for key,value in source.actor.state_dict().items():
                self.assertTrue(torch.equal(value,model.actor.state_dict()[key]),key)
            exported=Path(tmp)/'actor.pt';model.export_native_actor(exported)
            actor,metadata=load_actor(exported)
            self.assertEqual(metadata['region_threshold'],125.)
            self.assertTrue(actor.region_mask(images).all())
            custom=dict(custom,fit_map=False)
            with self.assertRaisesRegex(ValueError,'fit_map'):
                MARLViTModel(observation_space(),action_space(),68,dict(custom_model_config=custom),'invalid')

    def test_actor_matches_native_and_mixer_has_gradients(self):
        from maexp.rl.model import MARLViTModel
        from maexp.rl.backend import observation_space,action_space
        obs_space=observation_space();act_space=action_space()
        model=MARLViTModel(obs_space,act_space,68,dict(custom_model_config=dict(init_checkpoint=None,
            region_threshold=100.,fit_map=True,num_agents=3,model_arch_args=dict(mixer_embedding=256),
            global_state_flag=False,space_obs=obs_space)), 'test')
        images=torch.randn(3,3,128,128)*.05
        ids=torch.tensor([[1,2],[0,2],[0,1]])
        valid=torch.tensor([[True,False],[True,True],[False,False]])
        obs=dict(obs=images,neighbors=images[ids],neighbor_valid=valid.float(),active=torch.ones(3,1))
        actual,_=model.forward({'obs':obs},[],None)
        expected=model.actor(images,ids,valid)
        torch.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-6)
        values=model.value_function();self.assertEqual(tuple(values.shape),(3,))
        flat=torch.cat([obs[key].reshape(3,-1) for key in obs_space.spaces],dim=1)
        state=flat.unsqueeze(0).repeat(2,1,1)
        v=torch.randn(2,3,requires_grad=True)
        total=model.mixing_value(v,state)
        total.sum().backward()
        self.assertTrue(torch.isfinite(total).all());self.assertTrue((v.grad>=0).all())
        self.assertIsNotNone(model.fc_group[0].weight.grad)
        self.assertFalse(model.actor.mask_conv.weight.requires_grad)
    def test_inactive_or_blocked_actor_preserves_offset_output_and_gradients(self):
        from maexp.rl.model import MARLViTModel
        from maexp.rl.backend import observation_space,action_space
        model=MARLViTModel(observation_space(),action_space(),68,dict(custom_model_config=dict(init_checkpoint=None,
            region_threshold=100.,fit_map=True,num_agents=3,model_arch_args=dict(mixer_embedding=256),
            global_state_flag=False,space_obs=observation_space())), 'test')
        head=model.actor.to_local_point[-1]
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_(torch.tensor([.25,-.5,9.,-12.]))
        for active,blocked in ((False,False),(True,True)):
            with self.subTest(active=active,blocked=blocked):
                model.zero_grad()
                images=torch.zeros(1,3,128,128)
                if blocked:images[:,1]=(.5-.171)/.3323
                data=dict(obs=images,neighbors=torch.zeros(1,2,3,128,128),
                          neighbor_valid=torch.zeros(1,2),active=torch.tensor([[float(active)]]))
                logits,_=model.forward({'obs':data},[],None)
                # Both cases keep the learned offset head; scale clipping remains.
                torch.testing.assert_allclose(logits[:,64:],torch.tensor([[.25,-.5,5.,-10.]]))
                if blocked:
                    self.assertTrue(torch.equal(logits[:,:64],torch.full((1,64),-1e4)))
                logits[:,64:66].sum().backward()
                torch.testing.assert_allclose(head.bias.grad[:2],torch.ones(2))

    def test_actor_export_loads_in_native_policy(self):
        from maexp.rl.model import MARLViTModel
        from maexp.rl.backend import observation_space,action_space
        model=MARLViTModel(observation_space(),action_space(),68,dict(custom_model_config=dict(init_checkpoint=None,
            region_threshold=100.,fit_map=True,num_agents=3,model_arch_args=dict(mixer_embedding=256),
            global_state_flag=False,space_obs=observation_space())), 'test')
        import tempfile
        from pathlib import Path
        from test_rl_environment import fixture
        from maexp.core.config import load_config
        from maexp.rl.environment import JointExploration
        from maexp.policies.learned.vit_crossatt import ViTCrossAttPolicy
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'actor.pt';model.export_native_actor(path)
            env=JointExploration(load_config(fixture(tmp)));env.reset()
            policy=ViTCrossAttPolicy(dict(model=dict(checkpoint=str(path),device='cpu'),
                params=dict(replan_interval=3),preprocessor=dict(fit_map=True,origin=[0.,0.],shape=[125,125],resolution=1.)),
                3,4,env.environment.spec,dict(bounds=env._map.bounds,resolution=env._map.resolution))
            decision=policy.act(env.observation)
            self.assertEqual(decision.values.shape,(3,2))
            self.assertTrue(np.isfinite(decision.values).all())
            self.assertEqual(policy.provenance['training_algorithm'],'vda2c')
