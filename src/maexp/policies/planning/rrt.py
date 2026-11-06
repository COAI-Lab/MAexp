"""Budgeted RRT exploration on the policy's observed, partially known map."""

import numpy as np

from maexp.global_planners.astar import segment_is_free
from maexp.policies.planning.frontier import cluster_frontiers, disk_mask
from maexp.policies.planning.frontier_policy import FrontierPolicy


def _extend(start, end, free, obstacles, eligible):
    """Grow a checked edge, stopping at the first unknown cell.

    Coordinates are continuous grid coordinates. Cell-boundary intervals make
    the search independent of a sampling resolution. The shared segment check
    also tests cells grazed at corners; obstacles reject the attempted edge.
    Return a known-free endpoint and its last safely connected eligible cell.
    """
    origin = np.zeros(2)

    def clear(first, second, mask):
        return segment_is_free(first, second, mask, origin, 1.)

    direction = end - start
    if clear(start, end, free):
        cell = tuple(np.floor(end).astype(int))
        candidate = cell if eligible[cell] and clear(start, np.asarray(cell) + .5, free) else None
        return end, candidate

    crossings = [0., 1.]
    for axis in (0, 1):
        if abs(direction[axis]) < 1e-12:
            continue
        low, high = sorted((start[axis], end[axis]))
        boundaries = np.arange(np.floor(low) + 1., np.ceil(high))
        crossings.extend(((boundaries - start[axis]) / direction[axis]).tolist())
    crossings = np.unique(crossings)
    probes = (crossings[:-1] + crossings[1:]) / 2.
    last, candidate = start, None
    for fraction in np.append(probes, 1.):
        point = start + fraction * direction
        if not clear(last, point, free):
            if not clear(last, point, ~obstacles):
                return None, None
            # Only unknown space stopped this edge. Keep the known-free
            # boundary, never an endpoint on the unknown side of the edge.
            return last, candidate
        last = point
        cell = tuple(np.floor(point).astype(int))
        if eligible[cell] and clear(start, np.asarray(cell) + .5, free):
            candidate = cell
    return last, candidate


class RRTPolicy(FrontierPolicy):
    """Explore by nearest-node sampling, steering and known-free tree growth.

    Every appended node has a collision-checked edge to an existing node.
    Frontier-biased samples guide growth but cannot bypass that tree. Unknown
    hits produce known-free boundary goals, scored by remaining information
    gain and reachable navigation distance after local frontier clustering.
    """

    def _choose(self, grid, states, active, index, eligible, feasible, distances):
        params = self.parameters
        diagnostics = {'status': 'no_frontier', 'nodes': 1, 'iterations': 0,
                       'candidates': 0, 'clustered_candidates': 0}
        frontiers = np.argwhere(eligible)
        if not len(frontiers):
            return None, diagnostics

        free = grid.free & ~grid.obstacles
        start = (states[index, :2] - grid.origin) / grid.resolution
        start_cell = np.floor(start).astype(int)
        if (np.any(start_cell < 0) or np.any(start_cell >= free.shape) or
                not free[tuple(start_cell)]):
            diagnostics['status'] = 'start_blocked'
            return None, diagnostics
        budget = params['max_iterations']
        nodes = np.empty((budget + 1, 2), dtype=float)
        nodes[0] = start
        count = 1
        candidates, seen = [], set()
        expand = params['expand_distance'] / grid.resolution
        for iteration in range(budget):
            diagnostics['iterations'] = iteration + 1
            if self.rng.random() < params['frontier_sample_probability']:
                sample = frontiers[int(self.rng.integers(len(frontiers)))] + .5
            else:
                sample = self.rng.uniform(np.zeros(2), np.asarray(free.shape))
            nearest = nodes[np.argmin(np.sum((nodes[:count] - sample) ** 2, axis=1))]
            direction = sample - nearest
            length = float(np.linalg.norm(direction))
            if length <= 1e-12:
                continue
            endpoint = nearest + direction * min(1., expand / length)
            reached, candidate = _extend(nearest, endpoint, free, grid.obstacles, eligible)
            if reached is None:
                continue
            if np.min(np.sum((nodes[:count] - reached) ** 2, axis=1)) > 1e-12:
                nodes[count] = reached
                count += 1
            if candidate is not None and candidate not in seen:
                candidates.append(candidate)
                seen.add(candidate)
                if len(candidates) >= params['max_candidates']:
                    break

        diagnostics.update(nodes=count, candidates=len(candidates), status='budget_exhausted')
        centers = cluster_frontiers(np.asarray(candidates), params['cluster_radius'] / grid.resolution,
                                    params['min_cluster_size'])
        diagnostics['clustered_candidates'] = len(centers)
        if not centers:
            return None, diagnostics
        travel = np.asarray([distances[tuple(center)] for center in centers])
        normalization = max(float(travel.max()), 1.)
        radius = params['utility_radius'] / grid.resolution
        scores = []
        for center, distance in zip(centers, travel):
            disk = disk_mask(free.shape, center, radius)
            gain = float(feasible[disk].sum()) / max(int(disk.sum()), 1)
            scores.append(gain - float(distance) / normalization)
        diagnostics['status'] = 'selected'
        return centers[int(np.argmax(scores))], diagnostics
