"""Joint decision-step adapter, with no dependency on Ray or an actor encoder."""
from collections import OrderedDict
from copy import deepcopy
import json
import numpy as np
from maexp.envs.maps import PointCloudMap
from maexp.envs.exploration import ExplorationEnv
from maexp.local_planners.factory import build_local_planner
from maexp.policies.base import PolicyDecision
from maexp.policies.preprocessors.vit_crossatt import ViTCrossAttPreprocessor,decode_goals


class JointExploration:
    def __init__(self,config,worker_index=0,vector_index=0,evaluation=False):
        self.config=deepcopy(config);self.options=config['rl'];self.evaluation=evaluation
        self.worker_index=worker_index;self.vector_index=vector_index
        self.agent_ids=['agent_'+str(i) for i in range(3)]
        self.base_seed=(config['experiment']['seed']+100003*worker_index+1009*vector_index+(1000000000 if evaluation else 0))%(2**32)
        self.rng=np.random.default_rng(self.base_seed);self.episode=-1;self.environment=None
        self.map_names=self.options['evaluation_map_names' if evaluation else 'map_names']
        self._map=None;self._map_key=None
        self.scenarios=config.get('environment_configs')
        if self.scenarios:
            weights=np.asarray([x['weight'] for x in self.scenarios],dtype=float)
            self.scene_probabilities=weights/weights.sum()

    def reset(self,encoder=None):
        # encoder is ignored: the original repo's patched sampler passes it.
        self.episode+=1
        self.local_steps=self.options['local_steps']
        if self.scenarios:
            count=len(self.scenarios)
            index=self.episode%count if self.evaluation else int(self.rng.choice(count,p=self.scene_probabilities))
            scenario=self.scenarios[index]
            self.local_steps=scenario.get('local_steps',self.options['local_steps'])
            config=deepcopy(scenario['config'])
            names=scenario['evaluation_map_names' if self.evaluation else 'map_names']
            name=names[(self.episode//count)%len(names)] if self.evaluation else self.rng.choice(names)
            if self.evaluation:config['environment']['map_split']=scenario['evaluation_map_split']
        else:
            name=self.map_names[self.episode%len(self.map_names)] if self.evaluation else self.rng.choice(self.map_names)
            config=deepcopy(self.config['environment_config'])
        config['environment']['map_name']=str(name)
        config['experiment']['seed']=int(self.rng.integers(0,2**32))
        settings=config['environment'];self.scene=settings['scene'];self.episode_config=config
        key=(settings['map_root'],self.scene,settings.get('map_split'),str(name),settings['map_resolution'])
        if self._map is None or self._map_key!=key:
            self._map=PointCloudMap.load(settings['map_root'],self.scene,str(name),settings['map_resolution'],
                                         split=settings.get('map_split'))
            self._map_key=key
        self.environment=ExplorationEnv(self._map,config)
        self.observation=self.environment.reset();self.decisions=0
        self.preprocessor=ViTCrossAttPreprocessor(dict(fit_map=self.options['fit_map'],origin=[0.,0.],shape=[125,125],resolution=1.),
            3,self.environment.spec,dict(bounds=self._map.bounds,resolution=self._map.resolution))
        a=config['agents']
        self.planner=build_local_planner(config['local_planner'],self.environment.spec,3,settings['dt'],a['max_acceleration'],
                               a['max_steering_angle'],settings['collision_threshold'],settings['use_all_points_collision'])
        self.global_planner=None;self.navigation=None
        if config['global_planner']['name']=='astar':
            from maexp.global_planners.astar import AStarPlanner
            from maexp.runners.simulation import _navigation_grid
            grid,bounds=_navigation_grid(config,self._map)
            if bounds is None:
                # Scene templates describe one canvas, but training maps vary in
                # size. Extend on the same lattice; never drop observed points.
                origin=np.asarray(grid['origin'],dtype=np.float64)
                extent=np.asarray(self._map.bounds,dtype=np.float64)
                lower=extent[[0,2]]+self._map.resolution/2
                upper=extent[[1,3]]-self._map.resolution/2
                first=np.minimum(0,np.floor((lower-origin)/grid['resolution']).astype(np.int64))
                last=np.maximum(grid['shape'],np.floor((upper-origin)/grid['resolution']).astype(np.int64)+1)
                grid=dict(grid,origin=(origin+first*grid['resolution']).tolist(),shape=(last-first).tolist())
            clearance=settings['collision_threshold']
            if settings['use_all_points_collision']:clearance+=np.hypot(a['length'],a['width']/2)
            radius=config['policy']['params']['reached_radius']
            self.global_planner=AStarPlanner(config['global_planner'],grid,3,float(clearance),
                goal_radius=radius,waypoint_tolerance=min(radius,grid['resolution']/4),map_bounds=bounds)
        self.total_rewards=np.zeros(3);self.first_95=None
        return self._observations()

    def _observations(self):
        self.prepared=self.preprocessor.process(self.observation)
        result={}
        for i,name in enumerate(self.agent_ids):
            neighbors=self.prepared.images[self.prepared.neighbor_indices[i]].copy()
            neighbors[~self.prepared.neighbor_valid[i]]=0
            result[name]=OrderedDict(obs=self.prepared.images[i].astype(np.float32),neighbors=neighbors.astype(np.float32),
                neighbor_valid=self.prepared.neighbor_valid[i].astype(np.float32),
                active=np.array([self.prepared.active[i]],np.float32))
        return result

    def step(self,actions,encoder=None):
        if self.environment is None or self.environment.terminated:raise RuntimeError('reset required before step')
        if set(actions)!=set(self.agent_ids):raise ValueError('actions must contain all three agent IDs')
        logits=np.zeros((3,68),np.float32)
        for i,name in enumerate(self.agent_ids):
            region,offset=actions[name]
            if not np.isscalar(region) or int(region)!=region or not 0<=int(region)<64:raise ValueError('Invalid action region')
            offset=np.asarray(offset,dtype=np.float32)
            if offset.shape!=(2,) or not np.isfinite(offset).all():raise ValueError('Invalid action offset')
            logits[i,int(region)]=1.;logits[i,64:66]=np.clip(offset,-1,1)
        goals,_=decode_goals(logits,self.prepared.states,self.preprocessor.world_per_cell)
        # If every region is blocked, brake instead of executing a fallback draw.
        boundary=self.prepared.images[:,1]*.3323+.171
        sums=boundary.reshape(3,8,16,8,16).sum(axis=(2,4)).reshape(3,64)
        valid=self.prepared.active & (sums<self.options['region_threshold']).any(axis=1)
        rewards=np.zeros(3);self.decisions+=1
        for _ in range(self.local_steps):
            decision=PolicyDecision('goals',goals,valid & ~self.environment.collisions,self.decisions,{})
            if self.global_planner is not None:
                self.navigation=self.global_planner.plan(self.observation,decision)
                decision=self.navigation.decision
            controls,_=self.planner.plan(self.observation,decision)
            self.observation,reward,done=self.environment.step(controls);rewards+=reward
            if done:break
            self.preprocessor.process(self.observation,make_images=False)
        self.total_rewards+=rewards
        obs=self._observations();done=self.environment.terminated
        info=dict(coverage=float(self.environment.coverage),physical_steps=self.environment.step_number,
                  decision_steps=self.decisions,collision_count=int(self.environment.collisions.sum()),
                  scene=self.scene,local_steps=self.local_steps,map_split=self.episode_config['environment'].get('map_split'),
                  success=bool(self.environment.coverage>.95),map_name=self._map.name,
                  termination_reason=self.environment.termination_reason or '',total_reward=float(self.total_rewards.sum()))
        if done:
            summary=dict(info,event='rl_episode_end',phase='evaluation' if self.evaluation else 'sample',
                         worker_index=self.worker_index,vector_index=self.vector_index,episode=self.episode+1,
                         local_planner=self.episode_config['local_planner']['name'],
                         global_planner=self.episode_config['global_planner']['name'],
                         coverage_percent=round(info['coverage']*100,2),
                         agent_rewards=dict(zip(self.agent_ids,map(float,self.total_rewards))))
            print(json.dumps(summary,allow_nan=False),flush=True)
        # Collided agents remain until team termination, keeping joint rows aligned.
        return obs,dict(zip(self.agent_ids,map(float,rewards))),dict({name:done for name in self.agent_ids},__all__=done),{name:dict(info) for name in self.agent_ids}

    def close(self):
        self.environment=None;self._map=None
