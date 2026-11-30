"""Algorithm capabilities and validated defaults, without importing Ray."""
from contextlib import contextmanager
from copy import deepcopy
import math

FAMILIES = dict(ippo='IL', itrpo='IL', mappo='CC', matrpo='CC', vdppo='VD', vda2c='VD')
TRPO = ('itrpo', 'matrpo')
PPO = ('ippo', 'mappo', 'vdppo')


def get_algorithm_spec(name):
    if not isinstance(name, str) or name not in FAMILIES:
        raise ValueError('Unsupported rl.algorithm: {}'.format(name))
    defaults = {}
    if name in PPO:
        defaults.update(clip_param=.2, vf_clip_param=10., kl_coeff=.2, num_sgd_iter=2)
    if name in TRPO:
        defaults.update(kl_threshold=.01, accept_ratio=.1, critic_lr=.00005,
                        cg_steps=10, damping=.1, backtrack_steps=10)
    if FAMILIES[name] == 'VD':
        defaults['mixer'] = 'qmix'
    return dict(name=name, family=FAMILIES[name], defaults=defaults,
                max_learner_gpus=1 if name in TRPO else 8)


def resolve_algorithm_params(name, supplied):
    spec = get_algorithm_spec(name)
    params = deepcopy(spec['defaults'])
    if not isinstance(supplied, dict) or set(supplied) - set(params):
        raise ValueError('Invalid rl.algorithm_params for ' + name)
    params.update(supplied)
    for key, value in params.items():
        if key == 'mixer':
            if value not in ('qmix', 'vdn'):
                raise ValueError('algorithm_params.mixer must be qmix or vdn')
        elif key in ('num_sgd_iter', 'cg_steps', 'backtrack_steps'):
            if type(value) is not int or value < 1:
                raise ValueError('Invalid algorithm_params.' + key)
        elif type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (
                key != 'kl_coeff' and value == 0):
            raise ValueError('Invalid algorithm_params.' + key)
    if 'accept_ratio' in params and params['accept_ratio'] > 1:
        raise ValueError('algorithm_params.accept_ratio must be <= 1')
    return params


def build_algorithm_args(options):
    name = options['algorithm']
    params = resolve_algorithm_params(name, options.get('algorithm_params', {}))
    args = dict(batch_episode=options['batch_episode'], batch_mode='truncate_episodes',
                lr=options['lr'], entropy_coeff=options['entropy_coeff'], use_gae=True,
                vf_loss_coeff=options['vf_loss_coeff'], **{'lambda': options['gae_lambda']})
    # Platform TRPO settings travel in the model config, not MARLlib's globals.
    if name not in TRPO:
        args.update(params)
    else:
        args.pop('lr')  # MARLlib TRPO schemas expose critic_lr instead.
    return args


def model_class(name):
    from maexp.rl.model import MARLViTModel, IndependentViTModel, CentralizedViTModel
    return {'IL': IndependentViTModel, 'CC': CentralizedViTModel, 'VD': MARLViTModel}[
        get_algorithm_spec(name)['family']]


@contextmanager
def platform_algorithm(name):
    """Replace only this fit invocation's script; workers import platform classes."""
    from marllib.marl.algos.scripts import POlICY_REGISTRY
    from maexp.rl.trainers import run_platform_algorithm
    previous = POlICY_REGISTRY[name]
    POlICY_REGISTRY[name] = run_platform_algorithm
    try:
        yield
    finally:
        POlICY_REGISTRY[name] = previous
