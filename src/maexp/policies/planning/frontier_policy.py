"""Shared lifecycle for additional frontier exploration algorithms.

VoronoiPolicy supplies observation ownership, communication groups and goal
holding. Its Voronoi allocation is replaced completely here; neither APF nor
RRT uses Voronoi regions. Existing Voronoi behavior stays untouched.
"""

import numpy as np

from maexp.policies.base import PolicyDecision
from maexp.policies.planning.frontier import bfs_distances, disk_mask, frontier_mask
from maexp.policies.planning.voronoi import VoronoiPolicy


class FrontierPolicy(VoronoiPolicy):
    def reset(self):
        super().reset()
        self.search_diagnostics = []

    def act(self, observation):
        self.search_diagnostics = []
        decision = super().act(observation)
        diagnostics = dict(decision.diagnostics, search=self.search_diagnostics)
        return PolicyDecision(decision.kind, decision.values, decision.valid, decision.revision, diagnostics)

    def _allocate(self, grid, states, active, previous, locked, excluded=None):
        params = self.parameters
        frontier = frontier_mask(grid.free, grid.obstacles)
        feasible = ~grid.free & ~grid.obstacles
        result = states[:, :2].copy()
        selected_cells = np.full((len(states), 2), -1, dtype=np.int64)
        valid = np.zeros(len(states), dtype=bool)
        reserved = np.zeros_like(frontier)
        utility_radius = params['utility_radius'] / grid.resolution
        for index in np.flatnonzero(locked & active):
            result[index] = previous[index]
            valid[index] = True
            cell = grid.world_to_cells(previous[index])
            reserved[tuple(cell)] = True
            feasible[disk_mask(grid.free.shape, cell, utility_radius)] = False
        for index in np.flatnonzero(active & ~locked):
            location = grid.world_to_cells(states[index, :2])
            distances = bfs_distances(grid.free, location)
            eligible = frontier & ~reserved & np.isfinite(distances)
            if excluded is not None:
                for cell in excluded[index]:
                    eligible[cell] = False
            points = np.argwhere(eligible)
            if len(points):
                centers = grid.origin + (points + .5) * grid.resolution
                nearby = np.linalg.norm(centers - states[index, :2], axis=1) <= params['clear_radius']
                eligible[tuple(points[nearby].T)] = False
            if grid.obstacles[tuple(location)]:
                eligible[:] = False
            selected, search = self._choose(grid, states, active, index, eligible, feasible, distances)
            search = dict(search, agent_in_group=int(index), fallback=False)
            if selected is None and params['random_goal']:
                choices = np.argwhere(eligible)
                if len(choices):
                    selected = choices[int(self.rng.integers(len(choices)))]
                    search['fallback'] = True
            self.search_diagnostics.append(search)
            if selected is not None:
                cell = tuple(int(value) for value in selected)
                if len(cell) != 2 or not (0 <= cell[0] < grid.free.shape[0] and
                                          0 <= cell[1] < grid.free.shape[1]) or not eligible[cell]:
                    raise ValueError('Frontier search must return an eligible reachable frontier cell')
                result[index] = grid.origin + (np.asarray(cell) + .5) * grid.resolution
                selected_cells[index] = cell
                valid[index] = True
                reserved[cell] = True
                feasible[disk_mask(grid.free.shape, cell, utility_radius)] = False
        return result, valid, int(frontier.sum()), selected_cells

    def _choose(self, grid, states, active, index, eligible, feasible, distances):
        raise NotImplementedError
