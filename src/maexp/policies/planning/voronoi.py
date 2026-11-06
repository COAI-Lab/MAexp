"""Voronoi frontier assignment using only policy-owned measurement history."""

import numpy as np

from maexp.policies.base import PolicyDecision
from maexp.policies.preprocessors.pointcloud_grid import PointCloudGridPreprocessor
from maexp.policies.planning.frontier import bfs_distances, cluster_frontiers, disk_mask, frontier_mask
from maexp.policies.planning.goal_memory import GoalMemory


class VoronoiPolicy:
    action_type = "goals"

    def __init__(self, config, agent_count, seed):
        self.count = agent_count
        self.parameters = dict(config["params"])
        self.preprocessor = PointCloudGridPreprocessor(config["preprocessor"], agent_count)
        self.seed = seed
        self.reset()

    def reset(self):
        self.preprocessor.reset()
        self.rng = np.random.default_rng(self.seed)
        self.goals = np.zeros((self.count, 2), dtype=np.float32)
        self.goal_cells = np.full((self.count, 2), -1, dtype=np.int64)
        self.valid = np.zeros(self.count, dtype=bool)
        self.assigned_steps = np.full(self.count, -1, dtype=np.int64)
        self.revision = 0
        self.last_decision_step = -1
        self.goal_memory = GoalMemory(self.count, self.parameters.get('goal_rejection_steps', 200))

    def report_navigation_result(self, observation, decision, statuses):
        """Invalidate current failed destinations; ignore delayed feedback.

        Statuses are the planner's per-agent result codes. A blocked start is
        not evidence against the goal. The coordinator may retry on the same
        observation without advancing physics or sharing additional knowledge.
        """
        if (observation['episode'] != self.preprocessor.episode or
                observation['step'] != self.preprocessor.last_step or
                decision.revision != self.revision):
            return []
        if decision.kind != 'goals' or len(decision.valid) != self.count or len(statuses) != self.count:
            raise ValueError('Navigation feedback requires one goal and status per agent')
        rejected = []
        for index, status in enumerate(statuses):
            if (status not in ('goal_blocked', 'no_path') or not self.valid[index] or
                    not decision.valid[index] or not np.array_equal(self.goals[index], decision.values[index])):
                continue
            # Preserve allocation identity: float32 world corner coordinates
            # can round into the previous cell when converted back with floor.
            until = self.goal_memory.exclude(index, self.goal_cells[index], observation['step'])
            self.valid[index] = False
            rejected.append({'agent_id': index, 'goal': decision.values[index].tolist(),
                             'reason': status, 'observation_step': observation['step'],
                             'excluded_until_step': until})
        return rejected

    def _allocate(self, grid, states, active, previous, locked, excluded=None):
        params = self.parameters
        locations = grid.world_to_cells(states[:, :2])
        frontier = frontier_mask(grid.free, grid.obstacles)
        distances = np.asarray([bfs_distances(grid.free, location) if enabled else np.full(grid.free.shape, np.inf)
                                for location, enabled in zip(locations, active)])
        # Stable ties retain the first agent, rather than removing the cell from every region.
        owners = np.argmin(distances, axis=0)
        unknown = ~grid.free & ~grid.obstacles
        feasible = unknown.copy()
        result = states[:, :2].copy()
        selected_cells = np.full((len(states), 2), -1, dtype=np.int64)
        valid = np.zeros(len(states), dtype=bool)
        utility_radius = params["utility_radius"] / grid.resolution
        cluster_radius = params["cluster_radius"] / grid.resolution
        reserved = set()
        for index in np.flatnonzero(locked & active):
            result[index] = previous[index]
            valid[index] = True
            cell = np.rint((previous[index] - grid.origin) / grid.resolution).astype(int)
            reserved.add(tuple(cell))
            feasible[disk_mask(grid.free.shape, cell, utility_radius)] = False
        for index in range(len(states)):
            if not active[index] or locked[index]:
                continue
            eligible = frontier & (owners == index) & np.isfinite(distances[index])
            if excluded is not None:
                for cell in excluded[index]:
                    eligible[cell] = False
            points = np.argwhere(eligible)
            centers = cluster_frontiers(points, cluster_radius, params["min_cluster_size"])
            candidates = [center for center in centers if tuple(center) not in reserved and
                          np.linalg.norm(grid.cells_to_world(center) - states[index, :2]) > params["clear_radius"]]
            selected = None
            if candidates:
                own_distances = np.asarray([distances[index, center[0], center[1]] for center in candidates])
                normalization = max(float(own_distances.max()), 1.)
                scores = [float(feasible[disk_mask(grid.free.shape, center, utility_radius)].sum()) /
                          max(np.pi * utility_radius ** 2, 1.) - own_distances[item] / normalization
                          for item, center in enumerate(candidates)]
                selected = candidates[int(np.argmax(scores))]
            elif params["random_goal"] and len(points):
                eligible = [point for point in points if tuple(point) not in reserved and
                            np.linalg.norm(grid.cells_to_world(point) - states[index, :2]) > params["clear_radius"]]
                if eligible:
                    selected = eligible[int(self.rng.integers(len(eligible)))]
            if selected is not None:
                result[index] = grid.cells_to_world(selected)
                selected_cells[index] = selected
                valid[index] = True
                reserved.add(tuple(selected))
                feasible[disk_mask(grid.free.shape, selected, utility_radius)] = False
        return result, valid, int(frontier.sum()), selected_cells

    def act(self, observation):
        if self.preprocessor.episode is not None and self.preprocessor.episode != observation['episode']:
            self.reset()
        prepared = self.preprocessor.process(observation)
        asynchronous = self.parameters.get('async_replan', True)
        due = (self.last_decision_step < 0 or
               prepared.step - self.last_decision_step >= self.parameters['replan_interval'])
        if not asynchronous and not due:
            # Keep sensing/sharing current, but do not retry or replace goals
            # between scheduled decisions, including same-observation A* retries.
            self.valid &= prepared.active
            return PolicyDecision('goals', self.goals, self.valid, self.revision,
                                  {'frontiers_on_replan': 0, 'communication_groups': len(prepared.groups)})
        self.last_decision_step = prepared.step
        changed = False
        total_frontiers = 0
        for group in prepared.groups:
            indices = list(group)
            grid = prepared.maps[indices[0]]
            states = prepared.states[indices]
            active = prepared.active[indices]
            previous = self.goals[indices]
            reached = np.linalg.norm(previous - states[:, :2], axis=1) <= self.parameters["reached_radius"]
            expired = prepared.step - self.assigned_steps[indices] >= self.parameters["replan_interval"]
            locked = self.valid[indices] & active & ~reached & ~expired
            if not asynchronous:
                locked[:] = False
            reserved = set()
            for index in np.flatnonzero(locked):
                cell = self.goal_cells[indices[index]]
                if grid.obstacles[cell[0], cell[1]] or tuple(cell) in reserved:
                    locked[index] = False
                else:
                    # A merged communication group may have independently locked the same goal.
                    reserved.add(tuple(cell))
            if np.any(active & ~locked):
                excluded = [self.goal_memory.excluded(index, prepared.step) for index in indices]
                goals, valid, frontiers, selected_cells = self._allocate(grid, states, active, previous, locked, excluded)
                self.goals[indices] = goals
                self.valid[indices] = valid
                for local_index, global_index in enumerate(indices):
                    if not locked[local_index]:
                        self.assigned_steps[global_index] = prepared.step
                        self.goal_cells[global_index] = selected_cells[local_index]
                total_frontiers += frontiers
                changed = True
            else:
                self.valid[indices] &= active
        if changed:
            self.revision += 1
        return PolicyDecision("goals", self.goals, self.valid, self.revision,
                              {"frontiers_on_replan": total_frontiers, "communication_groups": len(prepared.groups)})
