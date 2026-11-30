"""VDA2C's full-observation adapter, without overwriting MARLlib sources."""
import numpy as np
import torch
from ray.rllib.evaluation.postprocessing import compute_advantages


def value_mixing_postprocess(policy, batch, other_agent_batches=None, episode=None):
    """Preserve the existing platform VDA2C targets and self-first ordering.

    VDA2C's historical bootstrap uses the final current-state mixed value.
    VDPPO has its separate next-state implementation in centralized.py.
    """
    width = batch['obs'].shape[-1]
    count = len(batch['rewards'])
    if other_agent_batches is not None:
        opponents = [entry[1] for entry in other_agent_batches.values()]
        if len(opponents) != 2 or any(len(other) != count for other in opponents):
            raise ValueError('VDA2C requires three synchronous agent batches')
        batch['state'] = np.stack([batch['obs']] + [other['obs'] for other in opponents], axis=1)
        batch['opponent_vf_preds'] = np.stack([other['vf_preds'] for other in opponents], axis=1)
    else:
        batch['state'] = np.zeros((count, 3, width), dtype=batch['obs'].dtype)
        batch['vf_preds'] = np.zeros(count, np.float32)
        batch['opponent_vf_preds'] = np.zeros((count, 2), dtype=batch['obs'].dtype)
    batch['all_vf_preds'] = np.concatenate((batch['vf_preds'][:, None], batch['opponent_vf_preds']), axis=1)
    with torch.no_grad():
        batch['vf_tot'] = policy.model.mixing_value(
            torch.as_tensor(batch['all_vf_preds'], device=policy.device),
            torch.as_tensor(batch['state'], device=policy.device)).cpu().numpy()
    last_value = 0. if batch['dones'][-1] else batch['vf_tot'][-1]
    local_values = batch['vf_preds'].copy()
    batch['vf_preds'] = batch['vf_tot']
    try:
        return compute_advantages(batch, last_value, policy.config['gamma'],
                                  policy.config['lambda'], use_gae=policy.config['use_gae'])
    finally:
        batch['vf_preds'] = local_values
