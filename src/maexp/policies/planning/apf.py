"""Discrete artificial potential field exploration over measured free space."""

import numpy as np

from maexp.policies.planning.frontier import bfs_distances, cluster_frontiers
from maexp.policies.planning.frontier_policy import FrontierPolicy


class APFPolicy(FrontierPolicy):
    """Walk a weighted frontier field and repel nearby communicating agents.

    The simulated walk is bounded and only a reached eligible frontier is a
    goal. Local minima and iteration exhaustion leave fallback to the shared
    frontier allocator. Visit penalties are local to each simulated walk.
    """

    def _choose(self, grid, states, active, index, eligible, feasible, distances):
        params = self.parameters
        points = np.argwhere(eligible)
        diagnostics = {'clusters': 0, 'iterations': 0, 'status': 'no_clusters'}
        radius = params['cluster_radius'] / grid.resolution
        centers = cluster_frontiers(points, radius, params['min_cluster_size'])
        if not centers:
            return None, diagnostics

        # Recover cardinalities using exactly the helper's seed grouping. The
        # helper owns representative selection, including its stable tie rule.
        remaining = np.ones(len(points), dtype=bool)
        weights = []
        for point_index, seed in enumerate(points):
            if not remaining[point_index]:
                continue
            members = remaining & np.all(np.abs(points - seed) <= radius, axis=1)
            weight = int(members.sum())
            remaining[members] = False
            if weight >= params['min_cluster_size']:
                weights.append(weight)
        clusters = sorted(zip(centers, weights),
                          key=lambda cluster: -cluster[1] / (float(distances[tuple(cluster[0])]) + 1.))
        clusters = clusters[:params['max_clusters']]
        diagnostics['clusters'] = len(clusters)

        walkable = grid.free & ~grid.obstacles & np.isfinite(distances)
        potential = np.zeros(grid.free.shape, dtype=np.float64)
        for center, weight in clusters:
            geodesic = bfs_distances(walkable, center)
            inverse = np.zeros_like(potential)
            np.divide(1., np.maximum(geodesic, 1.), out=inverse, where=np.isfinite(geodesic))
            potential -= params['k_attract'] * weight * inverse

        # Measurements and target positions use world coordinates. Offset the
        # grid indices explicitly because GridMap's existing conversion maps
        # indices to cell corners for the older planners.
        cells = np.indices(grid.free.shape).transpose(1, 2, 0)
        cell_centers = grid.origin + (cells + .5) * grid.resolution
        for other in np.flatnonzero(active):
            if other == index:
                continue
            separation = np.linalg.norm(cell_centers - states[other, :2], axis=-1)
            potential += params['k_agents'] * np.maximum(params['agent_influence_radius'] - separation, 0.)
        potential[~walkable] = np.inf

        current = tuple(grid.world_to_cells(states[index, :2]))
        for iteration in range(params['num_iters']):
            diagnostics['iterations'] = iteration + 1
            if eligible[current]:
                diagnostics['status'] = 'frontier_reached'
                return np.asarray(current), diagnostics
            potential[current] += params['repeat_penalty']
            x, y = current
            neighbors = [(nx, ny) for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
                         if 0 <= nx < walkable.shape[0] and 0 <= ny < walkable.shape[1] and walkable[nx, ny]]
            if not neighbors:
                diagnostics['status'] = 'local_minimum'
                return None, diagnostics
            values = np.asarray([potential[cell] for cell in neighbors])
            best = np.flatnonzero(np.isclose(values, values.min(), rtol=0., atol=1e-12))
            selected = neighbors[int(best[int(self.rng.integers(len(best)))])]
            if potential[selected] > potential[current] + 1e-12:
                diagnostics['status'] = 'local_minimum'
                return None, diagnostics
            current = selected
            if eligible[current]:
                diagnostics['status'] = 'frontier_reached'
                return np.asarray(current), diagnostics
        diagnostics['status'] = 'iteration_limit'
        return None, diagnostics
