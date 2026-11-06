"""Direct controls for validating simulation independently of planning."""

import numpy as np

from maexp.policies.base import PolicyDecision


class ScriptedPolicy:
    action_type = "controls"

    def __init__(self, config, agent_count):
        controls = np.asarray(config["controls"], dtype=np.float32)
        self.controls = np.repeat(controls, agent_count, axis=0) if len(controls) == 1 else controls.copy()

    def reset(self):
        pass

    def act(self, observation):
        return PolicyDecision('controls', self.controls, np.ones(len(self.controls), dtype=bool))
