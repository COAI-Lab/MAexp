"""RLlib adapter for the native actor and the original Crossat_vd critic design."""
import numpy as np
import torch
from torch import nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from marllib.marl.models.zoo.mixer.monotonic_mixer import QMixer
from maexp.models.vit_crossatt import ViTCrossAttModel,Block
from maexp.models.taskexp import position_embedding,TaskExpModel
from maexp.models.checkpoint import read_checkpoint,atomic_torch_save,actor_metadata


class MARLViTModel(TorchModelV2,nn.Module):
    critic_family = 'VD'
    def __init__(self,obs_space,action_space,num_outputs,model_config,name,**kwargs):
        nn.Module.__init__(self)
        TorchModelV2.__init__(self,obs_space,action_space,num_outputs,model_config,name)
        if num_outputs!=68:raise ValueError('Expected Tuple(Discrete(64), Box(2)) distribution')
        self.custom_config=model_config['custom_model_config'];c=self.custom_config
        if c.get('gpu_assignment_dir'):
            # The native learner may have no env (evaluation disabled). Its model
            # always exists, so audit allocations here rather than in env.reset.
            import os
            import ray
            from ray.rllib.evaluation.rollout_worker import get_global_worker
            from maexp.rl.marllib_runner import record_gpu_assignment
            worker=get_global_worker()
            if worker is None:raise ValueError('GPU allocation audit requires a Ray rollout worker')
            record_gpu_assignment(c['gpu_assignment_dir'],worker.worker_index,ray.get_gpu_ids(),
                                  os.environ.get('CUDA_VISIBLE_DEVICES',''),
                                  node_id=ray.get_runtime_context().node_id.hex()
                                  if c.get('gpu_assignment_learner_gpus',1)>1 else None,
                                  learner_gpus=c.get('gpu_assignment_learner_gpus',1),
                                  num_workers=c.get('gpu_assignment_num_workers',4))
        self.actor=ViTCrossAttModel(c['region_threshold'])
        self.critic_blocks=nn.ModuleList([Block() for _ in range(4)])
        self.critic_norm=nn.LayerNorm(128)
        self.to_value=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        if self.critic_family == 'VD':
            self.fc_group=nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,128))
            mixer=c.get('algorithm_params',c.get('algo_args',{})).get('mixer','qmix')
            if mixer == 'qmix':
                self.mixer=QMixer(dict(num_agents=3,global_state_flag=False,model_arch_args=c['model_arch_args']),(128,3))
            elif mixer == 'vdn':
                from marllib.marl.models.zoo.mixer import VDNMixer
                self.mixer=VDNMixer()
            else:
                raise ValueError('Unknown mixer: '+str(mixer))
        elif self.critic_family == 'CC':
            self.central_head=nn.Sequential(nn.Linear(3*128,128),nn.GELU(),nn.Linear(128,1))
        self.apply(TaskExpModel._initialize)
        with torch.no_grad():
            self.actor.pos_embed.copy_(position_embedding());self.actor.mask_conv.weight.fill_(1.)
        if c.get('init_checkpoint'):
            weights,metadata=read_checkpoint(c['init_checkpoint'])
            if metadata.get('input_contract',{}).get('fit_map')!=c['fit_map']:
                raise ValueError('Pretrained actor fit_map differs from RL')
            # Weight initialization may use a different action mask from
            # pretraining. The RL config owns this non-learned threshold;
            # full RL resume still enforces the original training contract.
            self.actor.load_actor_weights(weights)
        self.actor.mask_conv.weight.requires_grad_(False)
        # Pretraining's state regression head does not participate in RL goals.
        self.actor.to_local_state.requires_grad_(False)
        if self.critic_family == 'CC':
            # Sampling queries this placeholder; centralized postprocessing
            # replaces its predictions. It is not part of the trained critic.
            self.to_value.requires_grad_(False)
        self.feature=None
        space=c['space_obs'];self.slices={};offset=0
        for key,box in space.spaces.items():
            length=int(np.prod(box.shape));self.slices[key]=(offset,offset+length,box.shape);offset+=length
        self.observation_size=offset

    def self_tokens(self,images):
        a=self.actor;count=len(images)
        x=torch.cat(((a.action_token+a.pos_embed[:,:2]).expand(count,-1,-1),
                     (a.state_token+a.pos_embed[:,2]).expand(count,-1,-1),a.patch_embed(images)),dim=1)
        for block in a.blocks:x=block(x)
        return x

    def forward(self,input_dict,state,seq_lens):
        obs=input_dict['obs'];images=obs['obs'].float();n=len(images)
        joint=torch.cat((images[:,None],obs['neighbors'].float()),dim=1).reshape(-1,3,128,128)
        tokens=self.self_tokens(joint).reshape(n,3,67,128)
        self.feature=tokens[:,0]
        x=self.feature;others=self.actor.others_norm(tokens[:,1:].reshape(n,134,128))
        valid=obs['neighbor_valid'].bool().repeat_interleave(67,dim=1)
        for block in self.actor.ca_blocks:x=block(x,others,valid)
        output=self.actor.action_head(self.actor.norm(x),images)
        # Match TaskExp's bounded Gaussian scale, avoiding exp overflow during RL.
        output=torch.cat((output[:,:66],output[:,66:].clamp(-10,5)),dim=1)
        return output,[]

    def critic_tokens(self,x):
        for block in self.critic_blocks:x=block(x)
        return self.critic_norm(x)

    def value_function(self):
        if self.feature is None:raise RuntimeError('forward required before value_function')
        feature=self.feature.detach() if self.is_trpo else self.feature
        return self.to_value(self.critic_tokens(feature)[:,0]).reshape(-1)

    @property
    def is_trpo(self):
        return self.custom_config.get('algorithm') in ('itrpo','matrpo')

    def actor_parameters(self):
        return [p for p in self.actor.parameters() if p.requires_grad]

    def critic_parameters(self):
        actor_ids={id(p) for p in self.actor.parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in actor_ids]

    def unpack(self,flat):
        return {key:flat[...,start:end].reshape(-1,*shape) for key,(start,end,shape) in self.slices.items()}

    def mixing_value(self,all_agents_vf,state):
        state=state.to(next(self.parameters()).device).float()
        images=self.unpack(state.reshape(-1,self.observation_size))['obs']
        tokens=self.critic_tokens(self.self_tokens(images))
        features=self.fc_group(tokens[:,1]).reshape(-1,3,128)
        return self.mixer(all_agents_vf.reshape(-1,1,3),features).reshape(-1)

    def joint_value_function(self, state):
        """VDPPO learns all shared local values and the mixer from joint state."""
        state=state.to(next(self.parameters()).device).float()
        if state.ndim != 3 or tuple(state.shape[1:]) != (3,self.observation_size):
            raise ValueError('Joint state must have shape [batch,3,observation_size]')
        images=self.unpack(state.reshape(-1,self.observation_size))['obs']
        tokens=self.critic_tokens(self.self_tokens(images))
        values=self.to_value(tokens[:,0]).reshape(-1,1,3)
        features=self.fc_group(tokens[:,1]).reshape(-1,3,128)
        return self.mixer(values,features).reshape(-1)

    def export_native_actor(self,path):
        scenes=self.custom_config.get('training_scenes',['maze'])
        metadata=actor_metadata(self.actor,dict(fit_map=self.custom_config['fit_map'],
            training_scene=scenes[0] if len(scenes)==1 else 'mixed',training_scenes=scenes))
        metadata['training_algorithm']=self.custom_config.get('algorithm','vda2c')
        atomic_torch_save(path,dict(format='maexp_actor_v1',metadata=metadata,
            actor={k:v.detach().cpu() for k,v in self.actor.state_dict().items()}))


class IndependentViTModel(MARLViTModel):
    """Communicating actor with a local value function (IPPO / ITRPO)."""
    critic_family = 'IL'


class CentralizedViTModel(MARLViTModel):
    """Training-only joint critic; actor observations remain decentralized."""
    critic_family = 'CC'

    def central_value_function(self, state, opponent_actions=None):
        state=state.to(next(self.parameters()).device).float()
        if state.ndim != 3 or tuple(state.shape[1:]) != (3,self.observation_size):
            raise ValueError('Central state must have shape [batch,3,observation_size]')
        obs=self.unpack(state.reshape(-1,self.observation_size))
        tokens=self.self_tokens(obs['obs'])
        if self.is_trpo:
            tokens=tokens.detach()
        features=self.critic_tokens(tokens)[:,0]*obs['active']
        return self.central_head(features.reshape(-1,3*128)).reshape(-1)

    def joint_value_function(self, state):
        return self.central_value_function(state)
