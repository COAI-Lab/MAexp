"""Resolve the RL run independently from the simulation and pretraining schemas."""
from copy import deepcopy
from pathlib import Path
import math

DEFAULTS=dict(algorithm='vda2c',backend='marllib',init_checkpoint=None,resume=None,num_gpus=1,num_workers=4,
    num_gpus_per_worker=.25,algorithm_params={},
    num_envs_per_worker=1,num_cpus_per_worker=1,simulation_device='cuda',
    map_names=['map'+str(i) for i in range(70)],evaluation_map_names=['map'+str(i) for i in range(70,80)],
    local_steps=15,global_steps=40,batch_episode=10,rollout_fragment_length=20,
    lr=.0005,gamma=.99,gae_lambda=1.,vf_loss_coeff=1.,entropy_coeff=.01,grad_clip=40.,
    mixer_embedding=256,total_env_steps=10000000,max_iterations=9999999,
    evaluation_interval=50,evaluation_episodes=10,checkpoint_interval=1000,
    fit_map=True,region_threshold=125.,seed=4)


def load_training_config(source, algorithm=None, init_checkpoint=None):
    from maexp.core.config import load_config, resolve_config, _UniqueLoader
    import yaml
    source = Path(source).expanduser().resolve()
    if algorithm is None and init_checkpoint is None:
        return load_config(source)
    supplied = yaml.load(source.read_text(), Loader=_UniqueLoader)
    options = supplied.setdefault('rl', {})
    if algorithm is not None and algorithm != options.get('algorithm', 'vda2c'):
        from maexp.rl.algorithms import FAMILIES
        options.update(algorithm=algorithm, algorithm_params={})
        name = supplied['experiment']['name']
        prefix, separator, suffix = name.partition('_')
        supplied['experiment']['name'] = algorithm + '_' + (suffix if prefix in FAMILIES and separator else name)
    if init_checkpoint is not None:
        # CLI paths are relative to the invoking shell, YAML paths to the YAML.
        options['init_checkpoint'] = str(Path(init_checkpoint).expanduser().resolve())
    return resolve_config(supplied, source)


def resolve_rl_config(supplied,source):
    from maexp.core.config import load_config
    if set(supplied)-{'schema_version','experiment','environment_config','rl'}:
        raise ValueError('Unknown RL configuration sections')
    if supplied.get('schema_version',1)!=1:raise ValueError('Unsupported RL schema')
    exp=dict(mode='train',name='maze_vda2c',seed=4)
    exp.update(supplied['experiment'])
    if set(exp)-{'mode','name','seed','output_dir'}:raise ValueError('Unknown experiment settings')
    if type(exp['seed']) is not int or not 0<=exp['seed']<2**32:raise ValueError('Invalid experiment.seed')
    def path(value):return str((source.parent/Path(value).expanduser()).resolve())
    exp['output_dir']=path(exp['output_dir'])
    options=deepcopy(DEFAULTS);raw=supplied.get('rl',{})
    if set(raw)-set(options):raise ValueError('Unknown RL options: '+str(set(raw)-set(options)))
    options.update(raw);options['seed']=exp['seed']
    if options['backend'] != 'marllib':raise ValueError('Only rl.backend: marllib is supported')
    worker_gpu=options['num_gpus_per_worker']
    if worker_gpu is not None and (type(worker_gpu) not in (int,float) or not math.isfinite(worker_gpu) or worker_gpu<0):
        raise ValueError('Invalid rl.num_gpus_per_worker')
    from maexp.rl.algorithms import FAMILIES, resolve_algorithm_params
    options['algorithm_params']=resolve_algorithm_params(options['algorithm'],options['algorithm_params'])
    prefix, separator, suffix = exp['name'].partition('_')
    if prefix in FAMILIES and separator:
        exp['name'] = options['algorithm'] + '_' + suffix
    for key in ('num_gpus','num_workers','evaluation_interval'):
        if type(options[key]) is not int or options[key]<0:raise ValueError('Invalid rl.'+key)
    for key in ('num_envs_per_worker','num_cpus_per_worker','local_steps','global_steps','batch_episode',
                'rollout_fragment_length','mixer_embedding','total_env_steps','max_iterations',
                'evaluation_episodes','checkpoint_interval'):
        if type(options[key]) is not int or options[key]<1:raise ValueError('Invalid rl.'+key)
    for key in ('lr','gamma','gae_lambda','vf_loss_coeff','entropy_coeff','grad_clip','region_threshold'):
        x=options[key]
        if type(x) not in (int,float) or not math.isfinite(x) or x<0:raise ValueError('Invalid rl.'+key)
    if not 0<options['gamma']<=1 or not 0<=options['gae_lambda']<=1 or min(options['lr'],options['grad_clip'],options['region_threshold'])<=0:
        raise ValueError('Invalid RL discount, learning rate or clipping')
    if type(options['fit_map']) is not bool:raise ValueError('rl.fit_map must be boolean')
    if options['simulation_device'] not in ('cpu','cuda'):raise ValueError('Invalid rl.simulation_device')
    if options['simulation_device']=='cuda' and options['num_gpus']<1:raise ValueError('CUDA environments require GPU resources')
    for key in ('map_names','evaluation_map_names'):
        names=options[key]
        if not isinstance(names,list) or not names or any(not isinstance(x,str) or not x or '/' in x or '\\' in x for x in names):
            raise ValueError('Invalid rl.'+key)
        if len(set(names))!=len(names):raise ValueError('Duplicate maps in rl.'+key)
    if options['resume'] and options['init_checkpoint']:raise ValueError('resume and init_checkpoint are mutually exclusive')
    for key in ('init_checkpoint','resume'):
        if options[key]:options[key]=path(options[key])
    options['train_batch_size']=options['batch_episode']*options['global_steps']
    base=supplied['environment_config']
    if isinstance(base,list):
        from maexp.rl.scenes import resolve_scenes
        scenes=resolve_scenes(base,source,options,exp['seed'])
        limit=max(math.ceil(x['config']['environment']['max_steps']/x['local_steps']) for x in scenes)
        if 'global_steps' in raw and options['global_steps']!=limit:
            raise ValueError('rl.global_steps must match the maximum scene decision horizon: '+str(limit))
        options['global_steps']=limit
        options['train_batch_size']=options['batch_episode']*options['global_steps']
        return dict(schema_version=1,experiment=exp,environment_config=scenes[0]['config'],
                    environment_configs=scenes,rl=options,source_config=str(source))
    if isinstance(base,str):
        environment=deepcopy(dict(load_config(path(base))))
    else:
        raise ValueError('environment_config must name a simulation YAML file')
    if environment['agents']['count']!=3:raise ValueError('The ViT adapter requires three agents')
    if environment['environment']['scene'] not in ('maze','random','random3','room','dungeon'):raise ValueError('Unsupported RL scene')
    if environment['local_planner']['name'] != 'dwa':
        raise ValueError('RL requires DWA')
    environment.pop('collection',None);environment.pop('evaluation',None)
    environment['environment']['max_steps']=options['local_steps']*options['global_steps']
    environment['runtime']['simulation_device']=options['simulation_device']
    environment['visualization']['enabled']=False;environment['visualization']['video']['enabled']=False
    environment['experiment']['seed']=exp['seed']
    return dict(schema_version=1,experiment=exp,environment_config=environment,rl=options,source_config=str(source))
