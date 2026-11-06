"""Policy-owned, per-agent temporary exclusions of exploration destinations.

Exclusions never modify traversability: an excluded destination can still be
crossed en route to another goal. Knowledge and dynamics stay in their owners.
"""


class GoalMemory:
    def __init__(self, agent_count, cooldown_steps):
        self.cooldown_steps = cooldown_steps
        self.entries = [{} for _ in range(agent_count)]

    def exclude(self, agent_id, cell, step):
        until = step + self.cooldown_steps
        self.entries[agent_id][tuple(cell)] = until
        return until

    def excluded(self, agent_id, step):
        current = self.entries[agent_id]
        expired = [cell for cell, until in current.items() if step >= until]
        for cell in expired:
            del current[cell]
        return frozenset(current)
