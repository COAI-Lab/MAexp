# SPDX-License-Identifier: Apache-2.0
"""Platform shared-policy scheduling over original Ray 1.8 operators.

Execution graph follows Ray 1.8's PPO/A2C (Apache-2.0); losses and gradient
reduction remain library owned. No Ray module or installed file is replaced.
"""
from ray.rllib.agents.ppo.ppo import UpdateKL, warn_about_bad_reward_scales
from ray.rllib.execution.metric_ops import StandardMetricsReporting
from ray.rllib.execution.rollout_ops import ParallelRollouts, ConcatBatches, SelectExperiences, StandardizeFields
from ray.rllib.execution.train_ops import MultiGPUTrainOneStep, TrainOneStep


class SharedBatchTrainOneStep(MultiGPUTrainOneStep):
    """One whole shared-policy update per epoch, even after rollout rounding."""
    def __call__(self, samples):
        batch = samples.policy_batches['shared_policy']
        policy = self.local_worker.policy_map['shared_policy']
        old_size = policy.config.get('sgd_minibatch_size')
        # Large enough for all padded rows on all towers. These fields control
        # slicing only; no dummy data or additional allocation is introduced.
        per_device = batch.count + len(self.devices)
        self.per_device_batch_size = per_device
        self.batch_size = per_device * len(self.devices)
        policy.config['sgd_minibatch_size'] = self.batch_size
        try:
            return super().__call__(samples)
        finally:
            if old_size is None:
                policy.config.pop('sgd_minibatch_size', None)
            else:
                policy.config['sgd_minibatch_size'] = old_size


def _step(workers, config, iterations):
    if config['simple_optimizer']:
        return TrainOneStep(workers, num_sgd_iter=iterations, sgd_minibatch_size=0)
    return SharedBatchTrainOneStep(workers=workers,
        sgd_minibatch_size=config['train_batch_size'], num_sgd_iter=iterations,
        num_gpus=config['num_gpus'], shuffle_sequences=True,
        _fake_gpus=config['_fake_gpus'], framework=config['framework'])


def ppo_execution_plan(workers, config, **kwargs):
    rollouts = ParallelRollouts(workers, mode='bulk_sync').for_each(
        SelectExperiences(workers.trainable_policies()))
    rollouts = rollouts.combine(ConcatBatches(min_batch_size=config['train_batch_size'],
        count_steps_by=config['multiagent']['count_steps_by']))
    rollouts = rollouts.for_each(StandardizeFields(['advantages']))
    train = rollouts.for_each(_step(workers, config, config['num_sgd_iter']))
    train = train.for_each(lambda result: result[1]).for_each(UpdateKL(workers))
    return StandardMetricsReporting(train, workers, config).for_each(
        lambda result: warn_about_bad_reward_scales(config, result))


def a2c_execution_plan(workers, config, **kwargs):
    if config.get('microbatch_size'):
        raise ValueError('Platform VDA2C does not support microbatch_size')
    rollouts = ParallelRollouts(workers, mode='bulk_sync').combine(ConcatBatches(
        min_batch_size=config['train_batch_size'], count_steps_by=config['multiagent']['count_steps_by']))
    train = rollouts.for_each(_step(workers, config, 1))
    return StandardMetricsReporting(train, workers, config)
