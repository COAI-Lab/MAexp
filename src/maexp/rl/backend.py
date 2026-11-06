"""MARLlib/RLlib boundary. Algorithms and their losses remain library owned."""
from collections import OrderedDict
import numpy as np
from gym import spaces
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from maexp.rl.environment import JointExploration
from maexp.rl.compat import apply as apply_runtime_compatibility
apply_runtime_compatibility()


def observation_space():
    return spaces.Dict(OrderedDict(obs=spaces.Box(-np.inf,np.inf,(3,128,128),np.float32),
        neighbors=spaces.Box(-np.inf,np.inf,(2,3,128,128),np.float32),
        neighbor_valid=spaces.Box(0.,1.,(2,),np.float32),active=spaces.Box(0.,1.,(1,),np.float32)))


def action_space():
    return spaces.Tuple((spaces.Discrete(64),spaces.Box(-1.,1.,(2,),np.float32)))


class MARLExplorationEnv(MultiAgentEnv):
    def __init__(self,env_config):
        super().__init__()
        self.joint=JointExploration(env_config['config'],getattr(env_config,'worker_index',0),
            getattr(env_config,'vector_index',0),env_config.get('evaluation',False))
        offset=env_config.get('seed_offset',0)
        if offset:self.joint.rng=np.random.default_rng((self.joint.base_seed+offset)%(2**32))
        self.observation_space=observation_space();self.action_space=action_space()
        self.agents=list(self.joint.agent_ids);self.num_agents=3
    def reset(self,encoder=None):return self.joint.reset(encoder)
    def step(self,actions,encoder=None):return self.joint.step(actions,encoder)
    def close(self):self.joint.close()
    def get_env_info(self):
        return dict(space_obs=self.observation_space,space_act=self.action_space,num_agents=3,
                    episode_limit=self.joint.options['global_steps'],policy_mapping_info={
                        'all_scenario':dict(description='Three shared exploration agents',team_prefix=('agent_',),
                                            all_agents_one_policy=True,one_agent_one_policy=False)})


class MARLlibExplorationEnv(MARLExplorationEnv):
    """Adapt the native MARLlib registry, which discards RLlib's EnvContext."""
    def __init__(self,env_config):
        from ray.rllib.evaluation.rollout_worker import get_global_worker
        from ray.rllib.env.env_context import EnvContext
        worker=get_global_worker()
        context=EnvContext(dict(env_config),worker_index=worker.worker_index if worker else 0)
        # The existing platform worker seeds must remain distinct through fit().
        if worker:
            context['evaluation']=bool(worker.policy_config.get('in_evaluation',False))
        super().__init__(context)
