"""A pretraining YAML is independent of simulation/planner configuration."""
import math
from pathlib import Path

DEFAULTS=dict(device='cuda',epochs=20,batch_size=8,accumulation_steps=1,workers=2,
              decoder_depth=8,region_threshold=100.,amp=True,learning_rate=None,
              base_learning_rate=.0004,min_learning_rate=0.,warmup_epochs=2.,weight_decay=.05,
              loss_weights=dict(region=1.,state=1.,map=1.,point=0.),init_checkpoint=None,resume=None,
              save_every_n_epochs=10,index_cache=None,index_workers=8,distributed_timeout_seconds=1800,
              diagnostics=dict(enabled=False,log_every_n_steps=50))


def resolve_pretrain_config(supplied,source):
    allowed={'schema_version','experiment','data','pretrain'}
    if set(supplied)-allowed: raise ValueError('Unknown pretrain sections: '+str(set(supplied)-allowed))
    if supplied.get('schema_version',1)!=1: raise ValueError('Unsupported configuration schema_version')
    experiment=dict(mode='pretrain',seed=4,**{k:v for k,v in supplied['experiment'].items() if k not in ('mode','seed')})
    experiment['seed']=supplied['experiment'].get('seed',4)
    if 'output_dir' not in experiment: raise ValueError('experiment.output_dir is required')
    if type(experiment.get('unique_run', False)) is not bool:
        raise ValueError('experiment.unique_run must be boolean')
    if experiment.get('unique_run'):
        name = experiment.get('name', Path(experiment['output_dir']).name)
        if (not isinstance(name, str) or not name or name in ('.', '..')
                or '/' in name or '\\' in name or '\0' in name):
            raise ValueError('experiment.name must be a safe directory name for unique runs')
        raw_options = supplied.get('pretrain')
        resuming = isinstance(raw_options, dict) and bool(raw_options.get('resume'))
        limit = 255 if resuming else 200  # Leave room for topology, timestamp and UUID.
        if len(name.encode('utf-8')) > limit:
            raise ValueError('experiment.name exceeds {} UTF-8 bytes'.format(limit))
    data=dict(fit_map=True,validation_fraction=.2)
    data.update(supplied.get('data',{}))
    if set(data)-{'roots','fit_map','validation_fraction'}: raise ValueError('Unknown data settings')
    if not isinstance(data.get('roots'),list) or not data['roots'] or any(not isinstance(p,str) for p in data['roots']):
        raise ValueError('data.roots must list collection batch directories')
    if type(data['fit_map']) is not bool: raise ValueError('data.fit_map must be boolean')
    if not isinstance(data['validation_fraction'],(float,int)) or not 0<=data['validation_fraction']<1:
        raise ValueError('data.validation_fraction must be in [0,1)')
    options=dict(DEFAULTS)
    raw=supplied.get('pretrain',{})
    if set(raw)-set(options): raise ValueError('Unknown pretrain options: '+str(set(raw)-set(options)))
    options.update(raw)
    options['loss_weights']=dict(DEFAULTS['loss_weights'],**raw.get('loss_weights',{}))
    diagnostics=raw.get('diagnostics',{})
    if not isinstance(diagnostics,dict) or set(diagnostics)-set(DEFAULTS['diagnostics']):
        raise ValueError('Invalid pretrain.diagnostics settings')
    options['diagnostics']=dict(DEFAULTS['diagnostics'],**diagnostics)
    if type(options['diagnostics']['enabled']) is not bool:
        raise ValueError('pretrain.diagnostics.enabled must be boolean')
    if type(options['diagnostics']['log_every_n_steps']) is not int or options['diagnostics']['log_every_n_steps']<0:
        raise ValueError('pretrain.diagnostics.log_every_n_steps must be a nonnegative integer')
    if set(options['loss_weights'])!=set(DEFAULTS['loss_weights']): raise ValueError('Unknown loss weight')
    for key in ('epochs','batch_size','accumulation_steps','decoder_depth','workers'):
        if type(options[key]) is not int or options[key]<(0 if key=='workers' else 1): raise ValueError('Invalid pretrain.'+key)
    if type(options['save_every_n_epochs']) is not int or options['save_every_n_epochs']<0:
        raise ValueError('Invalid pretrain.save_every_n_epochs')
    for key in ('index_workers','distributed_timeout_seconds'):
        if type(options[key]) is not int or options[key]<1: raise ValueError('Invalid pretrain.'+key)
    if options['index_cache'] is not None and (not isinstance(options['index_cache'],str) or not options['index_cache']):
        raise ValueError('Invalid pretrain.index_cache')
    for key in ('region_threshold','base_learning_rate','min_learning_rate','warmup_epochs','weight_decay'):
        if not isinstance(options[key],(float,int)) or not math.isfinite(options[key]) or options[key]<0: raise ValueError('Invalid pretrain.'+key)
    if options['region_threshold']<=0 or options['base_learning_rate']<=0: raise ValueError('Mask threshold and base learning rate must be positive')
    if options['learning_rate'] is not None and (not isinstance(options['learning_rate'],(int,float)) or not math.isfinite(options['learning_rate']) or options['learning_rate']<=0): raise ValueError('Invalid learning_rate')
    weights=options['loss_weights'].values()
    if any(not isinstance(w,(int,float)) or not math.isfinite(w) or w<0 for w in weights) or not any(weights): raise ValueError('Loss weights must be finite, nonnegative and not all zero')
    if options['device'] not in ('cpu','cuda') or type(options['amp']) is not bool: raise ValueError('Invalid device or amp')
    if options['resume'] and options['init_checkpoint']: raise ValueError('resume and init_checkpoint are mutually exclusive')
    def path(value): return str((source.parent/Path(value).expanduser()).resolve())
    data['roots']=[path(value) for value in data['roots']]
    for root in data['roots']:
        if not (Path(root)/'metadata.json').is_file(): raise ValueError('Missing collection metadata: '+root)
    for key in ('resume','init_checkpoint','index_cache'):
        if options[key]: options[key]=path(options[key])
    experiment['output_dir']=path(experiment['output_dir'])
    if type(experiment['seed']) is not int or not 0<=experiment['seed']<2**32: raise ValueError('Invalid experiment.seed')
    return dict(schema_version=1,experiment=experiment,data=data,pretrain=options,source_config=str(source))
