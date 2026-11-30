"""Resolve episode scene catalogs without changing the legacy single-scene schema."""
from copy import deepcopy
import math
from pathlib import Path


def resolve_scenes(entries, source, options, seed):
    from maexp.core.config import load_config, resolve_config
    from maexp.envs.maps import available_map_names, canonical_scene, map_files
    if not entries:raise ValueError('environment_config list must not be empty')
    if len(entries)>1 and not options['fit_map']:raise ValueError('Mixed scenes require rl.fit_map: true')
    result=[]
    for entry in entries:
        if not isinstance(entry,dict) or set(entry)-{'config','weight','map_names','evaluation_map_names','evaluation_map_split','local_steps'}:
            raise ValueError('Invalid environment_config scene entry')
        supplied = entry.get('config')
        if isinstance(supplied, str):
            config = load_config((source.parent/Path(supplied).expanduser()).resolve())
        elif isinstance(supplied, dict):
            if supplied.get('experiment', {}).get('mode', 'simulate') != 'simulate':
                raise ValueError('Inline scene config must select simulate mode')
            config = resolve_config(supplied, source)
            if config['experiment']['mode'] != 'simulate':
                raise ValueError('Inline scene config must select simulate mode')
        else:
            raise ValueError('Scene config must name a YAML file or contain a simulation mapping')
        config=deepcopy(dict(config))
        env=config['environment'];scene=env['scene']
        if scene not in ('maze','random','random3','room','dungeon'):raise ValueError('Unsupported RL scene: '+scene)
        if config['agents']['count']!=3 or config['local_planner']['name']!='dwa':
            raise ValueError('RL requires three agents and DWA')
        local_steps=entry.get('local_steps',options['local_steps'])
        if type(local_steps) is not int or local_steps<1:raise ValueError('Scene local_steps must be a positive integer')
        weight=entry.get('weight',1.)
        if type(weight) not in (int,float) or not math.isfinite(weight) or weight<=0:raise ValueError('Scene weight must be finite and positive')
        split=entry.get('evaluation_map_split',env.get('map_split'))
        if split not in (None,'seen','unseen','train','test'):raise ValueError('Invalid evaluation_map_split')
        def available(split):
            return set(available_map_names(env['map_root'],scene,split))
        def names(value,available,label):
            if value=='all':return sorted(available)
            if not isinstance(value,list) or not value or any(not isinstance(v,str) or v not in available for v in value):
                raise ValueError('Invalid or missing maps in '+label)
            if len(set(value))!=len(value):raise ValueError('Duplicate maps in '+label)
            return list(value)
        evaluation=names(entry.get('evaluation_map_names'),available(split),'evaluation_map_names')
        training=names(entry.get('map_names','all'),available(env.get('map_split')),'map_names')
        shared = set(training) & set(evaluation)
        overlap = {name for name in shared
                   if tuple(p.resolve() for p in map_files(env['map_root'], scene, name, env.get('map_split')))
                   == tuple(p.resolve() for p in map_files(env['map_root'], scene, name, split))}
        if overlap:
            if entry.get('map_names','all')=='all':training=[n for n in training if n not in overlap]
            else:raise ValueError('Training/evaluation maps overlap in '+scene)
        if not training or not evaluation:raise ValueError('Scene requires nonempty training and evaluation maps')
        config.pop('collection',None);config.pop('evaluation',None)
        config['runtime']['simulation_device']=options['simulation_device']
        config['visualization']['enabled']=False;config['visualization']['video']['enabled']=False
        config['experiment']['seed']=seed
        result.append(dict(config=config,weight=float(weight),local_steps=local_steps,map_names=training,
                           evaluation_map_names=evaluation,evaluation_map_split=split))
    scenes=[canonical_scene(x['config']['environment']['scene']) for x in result]
    if len(set(scenes))!=len(scenes):raise ValueError('Duplicate training scenes')
    return result
