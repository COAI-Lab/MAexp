"""Joint-state value targets for the platform's synchronous three-agent env."""
import numpy as np
import torch
from ray.rllib.evaluation.postprocessing import compute_advantages
from ray.rllib.agents.ppo.ppo_torch_policy import ppo_surrogate_loss


def joint_states(batch, other_agent_batches, agent_names):
    """Align by episode and timestep; never pad by repeating unrelated rows."""
    own = set(agent_names) - set(other_agent_batches)
    if len(own) != 1 or len(other_agent_batches) != len(agent_names) - 1:
        raise ValueError('Central critic requires all aligned agent batches')
    own_name = own.pop()
    keys = list(zip(batch['eps_id'], batch['t']))
    states, next_states = [], []
    for name in agent_names:
        source = batch if name == own_name else other_agent_batches[name][1]
        source_keys = list(zip(source['eps_id'], source['t']))
        index = {key: i for i, key in enumerate(source_keys)}
        if len(index) != len(source_keys) or any(key not in index for key in keys):
            raise ValueError('Central critic requires uniquely aligned episode/timestep rows')
        rows = [index[key] for key in keys]
        states.append(source['obs'][rows])
        next_states.append(source['new_obs'][rows])
    return np.stack(states, axis=1), np.stack(next_states, axis=1)


def centralized_postprocess(policy, sample_batch, other_agent_batches=None, episode=None):
    custom = policy.config['model']['custom_model_config']
    count = len(sample_batch['rewards'])
    if other_agent_batches is None and episode is None:
        # RLlib's constructor probes the loss with a synthetic batch.
        # Record these accesses during the probe so RLlib retains the columns
        # needed to align real trajectories and bootstrap a truncated fragment.
        for key in ('eps_id', 't', 'new_obs'):
            sample_batch[key]
        width = sample_batch['obs'].shape[-1]
        sample_batch['state'] = np.zeros((count, 3, width), np.float32)
        sample_batch['vf_preds'] = np.zeros(count, np.float32)
        last_value = 0.
    else:
        state, next_state = joint_states(sample_batch, other_agent_batches or {}, custom['agent_name_ls'])
        sample_batch['state'] = state
        with torch.no_grad():
            sample_batch['vf_preds'] = policy.model.joint_value_function(
                torch.as_tensor(state, device=policy.device)).cpu().numpy()
            last_value = 0. if sample_batch['dones'][-1] else float(policy.model.joint_value_function(
                torch.as_tensor(next_state[-1:], device=policy.device)).item())
    return compute_advantages(sample_batch, last_value, policy.config['gamma'],
                              policy.config['lambda'], use_gae=policy.config['use_gae'])


def central_ppo_loss(policy, model, dist_class, train_batch):
    # Use the tower passed by RLlib, not policy.model (the primary tower).
    values = model.joint_value_function(train_batch['state'])
    saved = model.value_function
    model.value_function = lambda: values
    try:
        return ppo_surrogate_loss(policy, model, dist_class, train_batch)
    finally:
        model.value_function = saved
