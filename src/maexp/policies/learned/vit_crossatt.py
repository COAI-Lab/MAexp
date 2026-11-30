"""Deterministic pretrained ViT exploration goals with the existing DWA executor."""

import numpy as np

from maexp.models.checkpoint import load_actor
from maexp.policies.base import PolicyDecision
from maexp.policies.preprocessors.vit_crossatt import ViTCrossAttPreprocessor, decode_goals


class ViTCrossAttPolicy:
    action_type = 'goals'

    def __init__(self, config, agent_count, seed, vehicle_spec=None, map_geometry=None):
        if agent_count != 3:
            raise ValueError('This vit_crossatt checkpoint requires three agents')
        self.count = agent_count
        self.parameters = dict(config['params'])
        self.model, self.provenance = load_actor(config['model']['checkpoint'], config['model']['device'])
        contract = self.provenance.get('input_contract')
        if contract is not None and contract['fit_map'] != config['preprocessor'].get('fit_map', False):
            raise ValueError('policy.preprocessor.fit_map differs from the checkpoint input contract')
        self.device = config['model']['device']
        self.preprocessor = ViTCrossAttPreprocessor(config['preprocessor'], agent_count, vehicle_spec, map_geometry)
        self.input_provenance = self.preprocessor.provenance
        self.reset()

    def reset(self):
        self.preprocessor.reset()
        self.goals = np.zeros((self.count, 2), dtype=np.float32)
        self.valid = np.zeros(self.count, dtype=bool)
        self.regions = np.full(self.count, -1, dtype=np.int64)
        self.region_counts = np.zeros(self.count, dtype=np.int64)
        self.last_decision = -1
        self.revision = 0
        self.cached_logits = self.cached_allowed = self.anchor_states = None
        self.rejected_regions = np.zeros((self.count, 64), dtype=bool)
        self.pending_reselection = np.zeros(self.count, dtype=bool)

    def report_navigation_result(self, observation, decision, statuses):
        """Exclude failed actor regions until the next scheduled inference."""
        if (observation['episode'] != self.preprocessor.episode or
                observation['step'] != self.preprocessor.history.last_step or decision.revision != self.revision):
            return []
        if decision.kind != 'goals' or len(decision.valid) != self.count or len(statuses) != self.count:
            raise ValueError('Navigation feedback requires one goal and status per agent')
        rejected = []
        for index, status in enumerate(statuses):
            if (status not in ('no_path', 'goal_blocked', 'goal_outside_map', 'no_progress') or
                    not self.valid[index] or not decision.valid[index] or
                    not np.array_equal(self.goals[index], decision.values[index])):
                continue
            self.rejected_regions[index, self.regions[index]] = True
            self.valid[index] = False
            self.pending_reselection[index] = True
            rejected.append({'agent_id': index, 'goal': decision.values[index].tolist(),
                             'region': int(self.regions[index]), 'reason': status,
                             'observation_step': observation['step'],
                             'excluded_until_step': self.last_decision+self.parameters['replan_interval']})
        return rejected

    def act(self, observation):
        if self.preprocessor.episode is not None and self.preprocessor.episode != observation['episode']:
            self.reset()
        due = self.last_decision < 0 or observation['step'] - self.last_decision >= self.parameters['replan_interval']
        prepared = self.preprocessor.process(observation, make_images=due)
        if due:
            import torch
            images = torch.as_tensor(prepared.images, device=self.device)
            indices = torch.as_tensor(prepared.neighbor_indices, device=self.device)
            valid = torch.as_tensor(prepared.neighbor_valid, device=self.device)
            with torch.no_grad():
                logits = self.model(images, indices, valid).cpu().numpy()
                allowed = self.model.region_mask(images).cpu().numpy()
            self.goals, self.regions = decode_goals(logits, prepared.states, self.preprocessor.world_per_cell)
            self.cached_logits, self.cached_allowed = logits.copy(), allowed.astype(bool)
            self.anchor_states = prepared.states.copy()
            self.rejected_regions.fill(False)
            self.pending_reselection.fill(False)
            self.region_counts = allowed.sum(axis=1)
            self.valid = prepared.active & allowed.any(axis=1)
            self.last_decision = prepared.step
            self.revision += 1
        elif self.pending_reselection.any():
            available = self.cached_allowed & ~self.rejected_regions
            ranked = self.cached_logits.copy()
            ranked[:, :64] = np.where(available, ranked[:, :64], -np.finfo(np.float32).max)
            goals, regions = decode_goals(ranked, self.anchor_states, self.preprocessor.world_per_cell)
            selected = self.pending_reselection & available.any(axis=1) & prepared.active
            self.goals[selected], self.regions[selected] = goals[selected], regions[selected]
            self.valid[self.pending_reselection] = selected[self.pending_reselection]
            self.pending_reselection.fill(False)
            self.revision += 1
        self.valid &= prepared.active
        return PolicyDecision('goals', self.goals, self.valid, self.revision,
                              {'model': 'vit_crossatt', 'deterministic': True,
                               'regions': self.regions.tolist(), 'allowed_regions': self.region_counts.tolist(),
                               'model_observation_step': self.last_decision})
