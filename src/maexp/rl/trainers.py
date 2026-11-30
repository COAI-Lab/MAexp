"""MARLlib fit scripts and RLlib policies using the platform observation contract."""
from copy import deepcopy
from ray import tune
from ray.rllib.agents.ppo.ppo import PPOTrainer
from ray.rllib.agents.ppo.ppo_torch_policy import PPOTorchPolicy
from ray.rllib.models import ModelCatalog
from maexp.rl.centralized import central_ppo_loss, centralized_postprocess
from maexp.rl.trust_region import learn_trpo
from maexp.rl.algorithms import TRPO
from maexp.rl.value_mixing import value_mixing_postprocess
from maexp.rl.execution import ppo_execution_plan, a2c_execution_plan
from marllib.marl.algos.core.IL.ppo import IPPOTrainer as LibraryIPPOTrainer
from marllib.marl.algos.core.VD.vda2c import VDA2CTorchPolicy as LibraryVDA2CPolicy, VDA2CTrainer as LibraryVDA2CTrainer

VDA2CTorchPolicy = LibraryVDA2CPolicy.with_updates(postprocess_fn=value_mixing_postprocess)


def vda2c_policy(config):
    return VDA2CTorchPolicy


VDA2CTrainer = LibraryVDA2CTrainer.with_updates(default_policy=None, get_policy_class=vda2c_policy,
                                             execution_plan=a2c_execution_plan)
IPPOTrainer = LibraryIPPOTrainer.with_updates(execution_plan=ppo_execution_plan)


CentralPPOTorchPolicy = PPOTorchPolicy.with_updates(
    name='MAexpCentralPPOTorchPolicy', postprocess_fn=centralized_postprocess, loss_fn=central_ppo_loss)


class IndependentTRPOTorchPolicy(PPOTorchPolicy):
    def learn_on_batch(self, postprocessed_batch):
        return learn_trpo(self, postprocessed_batch)


class CentralTRPOTorchPolicy(CentralPPOTorchPolicy):
    def learn_on_batch(self, postprocessed_batch):
        return learn_trpo(self, postprocessed_batch)


def mappo_policy(config):
    return CentralPPOTorchPolicy


def itrpo_policy(config):
    return IndependentTRPOTorchPolicy


def matrpo_policy(config):
    return CentralTRPOTorchPolicy


MAexpMAPPOTrainer = PPOTrainer.with_updates(name='MAexpMAPPOTrainer', default_policy=None,
                                           get_policy_class=mappo_policy, execution_plan=ppo_execution_plan)
MAexpVDPPOTrainer = PPOTrainer.with_updates(name='MAexpVDPPOTrainer', default_policy=None,
                                           get_policy_class=mappo_policy, execution_plan=ppo_execution_plan)
MAexpITRPOTrainer = PPOTrainer.with_updates(name='MAexpITRPOTrainer', default_policy=None,
                                           get_policy_class=itrpo_policy)
MAexpMATRPOTrainer = PPOTrainer.with_updates(name='MAexpMATRPOTrainer', default_policy=None,
                                           get_policy_class=matrpo_policy)


def run_platform_algorithm(model, exp, run, env, stop, restore):
    """Explicit config forwarding across MARLlib 1.0.3's script boundary."""
    options = exp['env_args']['config']['rl']
    name = exp['algorithm']
    run = dict(run)
    for key in ('rollout_fragment_length', 'gamma', 'grad_clip', 'num_envs_per_worker',
                'num_cpus_per_worker', 'evaluation_num_episodes'):
        source = 'evaluation_episodes' if key == 'evaluation_num_episodes' else key
        run[key] = options[source]
    if name in ('ippo', 'vda2c'):
        from importlib import import_module
        script = import_module('marllib.marl.algos.scripts.' + name)
        # Keep native fit config/loss; use platform observation/scheduling adapters.
        trainer_name = 'IPPOTrainer' if name == 'ippo' else 'VDA2CTrainer'
        original = getattr(script, trainer_name)
        setattr(script, trainer_name, IPPOTrainer if name == 'ippo' else VDA2CTrainer)
        try:
            return getattr(script, 'run_' + name)(model, exp, run, env, stop, restore)
        finally:
            setattr(script, trainer_name, original)
    if restore is not None:
        raise ValueError('Full RL resume is not supported by the platform entry')
    params = options['algorithm_params']
    model_name = 'MAexp_' + name
    ModelCatalog.register_custom_model(model_name, model)
    custom = deepcopy(exp)
    custom.update(env)
    config = dict(run, train_batch_size=options['train_batch_size'],
        sgd_minibatch_size=options['train_batch_size'], batch_mode='truncate_episodes',
        lr=options['lr'], entropy_coeff=options['entropy_coeff'], use_gae=True,
        vf_loss_coeff=options['vf_loss_coeff'], **{'lambda': options['gae_lambda']})
    config['model'] = dict(custom_model=model_name, custom_model_config=custom)
    if name in TRPO:
        if config['num_gpus'] > 1:
            raise ValueError('TRPO supports a single learner GPU')
        # Zero disables per-policy minibatching in Ray's TrainOneStep. An env
        # step contributes three agent rows; splitting those would perform
        # multiple KL-constrained updates against different reference actors.
        config.update(simple_optimizer=True, num_sgd_iter=1, sgd_minibatch_size=0, kl_coeff=0.)
    else:
        config.update({key: value for key, value in params.items() if key != 'mixer'})
    trainer = {'mappo': MAexpMAPPOTrainer, 'itrpo': MAexpITRPOTrainer,
               'matrpo': MAexpMATRPOTrainer, 'vdppo': MAexpVDPPOTrainer}[name]
    return tune.run(trainer, name='_'.join((name, 'vit_crossatt', exp['env_args']['map_name'])),
        config=config, stop=stop, checkpoint_at_end=exp['checkpoint_end'],
        checkpoint_freq=exp['checkpoint_freq'], local_dir=exp['local_dir'], verbose=1)
