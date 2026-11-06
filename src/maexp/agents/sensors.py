"""Current measurements from selectable legacy and 360-degree raycast sensors."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LidarReading:
    visible_free: np.ndarray
    visible_boundary: np.ndarray
    dynamic_points: np.ndarray
    free_points: np.ndarray = None
    obstacle_points: np.ndarray = None


@dataclass(frozen=True)
class DynamicBody:
    points: np.ndarray
    footprint: np.ndarray


class PointCloudLidar:
    def __init__(self, sensing_range, occlusion_cosine):
        self.range = sensing_range
        self.occlusion_cosine = occlusion_cosine

    def observe(self, center, freespace, boundary, other_bodies):
        center = np.asarray(center)
        free_vectors = freespace[:, :2] - center
        boundary_vectors = boundary[:, :2] - center
        free_distances = np.linalg.norm(free_vectors, axis=1)
        boundary_distances = np.linalg.norm(boundary_vectors, axis=1)
        free_mask = free_distances <= self.range
        boundary_mask = boundary_distances <= self.range
        occluders = boundary_vectors[boundary_mask]
        dynamic_points = np.empty((0, 2), dtype=np.float32)
        if len(other_bodies):
            other_vectors = other_bodies[:, :2] - center
            dynamic_mask = np.linalg.norm(other_vectors, axis=1) <= self.range
            dynamic_points = other_bodies[dynamic_mask].copy()
            occluders = np.concatenate([occluders, other_vectors[dynamic_mask]])
        if len(occluders):
            obstacle_distances = np.linalg.norm(occluders, axis=1)
            indices = np.flatnonzero(free_mask)
            # Chunking bounds temporary memory while preserving the pairwise rule.
            for start in range(0, len(indices), 256):
                selected = indices[start:start + 256]
                denominators = free_distances[selected, None] * obstacle_distances[None, :]
                cosines = np.divide(free_vectors[selected] @ occluders.T, denominators,
                                    out=np.zeros_like(denominators), where=denominators > 0)
                closer = obstacle_distances[None, :] - free_distances[selected, None] < 1e-6
                free_mask[selected] &= ~np.any((cosines > self.occlusion_cosine) & closer, axis=1)
        return LidarReading(free_mask, boundary_mask, dynamic_points)


class LegacyLidar(PointCloudLidar):
    """Bind the static scene while retaining the original sampling operations."""

    def __init__(self, map_data, sensing_range, occlusion_cosine):
        super().__init__(sensing_range, occlusion_cosine)
        self.map = map_data

    def observe(self, center, dynamic_bodies=()):
        points = np.concatenate([body.points for body in dynamic_bodies]) if dynamic_bodies else np.empty((0, 2))
        return super().observe(center, self.map.freespace, self.map.boundary, points)


class RaycastLidar:
    """First-hit rays through static occupied cells and exact vehicle rectangles.

    Static map points represent square cells at map resolution. map_points
    returns original samples; ray_cells returns traversed and first-hit cells.
    Dynamic returns are actual intersections with counterclockwise footprints.
    Beam zero points along world +x; there is no scan history, noise or latency.
    """

    def __init__(self, map_data, sensing_range, num_beams, free_space='map_points'):
        if type(sensing_range) not in (int, float) or not np.isfinite(sensing_range) or sensing_range <= 0:
            raise ValueError('Raycast sensing range must be finite and positive')
        if type(num_beams) is not int or num_beams <= 0:
            raise ValueError('Raycast num_beams must be a positive integer')
        if free_space not in ('map_points', 'ray_cells'):
            raise ValueError('Raycast free_space supports map_points or ray_cells')
        self.free_space = free_space
        self.map = map_data
        self.range = sensing_range
        self.resolution = map_data.resolution
        xmin, xmax, ymin, ymax = map_data.bounds
        self.origin = np.array([xmin, ymin], dtype=np.float64)
        self.shape = np.ceil(np.array([xmax-xmin, ymax-ymin]) / self.resolution).astype(int)
        self.occupied = np.zeros(tuple(self.shape), dtype=bool)
        for points in (map_data.obstacles, map_data.boundary):
            cells = self._cells(points)
            self.occupied[cells[:, 0], cells[:, 1]] = True
        self.free_ids = self._ids(self._cells(map_data.freespace))
        self.boundary_ids = self._ids(self._cells(map_data.boundary))
        cell_indices = np.indices(tuple(self.shape)).reshape(2, -1).T
        self.cell_centers = (self.origin + (cell_indices + .5) * self.resolution).astype(np.float32)
        angles = np.arange(num_beams) * (2*np.pi / num_beams)
        self.directions = np.column_stack([np.cos(angles), np.sin(angles)])
        self.directions[np.abs(self.directions) < 1e-12] = 0.

    def _cells(self, points):
        return np.floor((np.asarray(points)[:, :2] - self.origin) / self.resolution).astype(int)

    def _ids(self, cells):
        return cells[:, 0] * self.shape[1] + cells[:, 1]

    def _dynamic_distances(self, center, bodies):
        nearest = np.full(len(self.directions), np.inf)
        for body in bodies:
            polygon = np.asarray(body.footprint, dtype=np.float64)
            edges = np.roll(polygon, -1, axis=0) - polygon
            normals = np.column_stack([edges[:, 1], -edges[:, 0]])
            bounds = np.sum(normals * (polygon - center), axis=1)
            denominators = self.directions @ normals.T
            parallel = np.abs(denominators) < 1e-12
            ratios = np.divide(bounds[None, :], denominators,
                               out=np.zeros_like(denominators), where=~parallel)
            enter = np.maximum(0., np.max(np.where(denominators < -1e-12, ratios, -np.inf), axis=1))
            leave = np.min(np.where(denominators > 1e-12, ratios, np.inf), axis=1)
            valid = (enter <= leave + 1e-12) & ~np.any(parallel & (bounds < 0), axis=1)
            nearest = np.minimum(nearest, np.where(valid, enter, np.inf))
        return nearest

    def observe(self, center, dynamic_bodies=()):
        center = np.asarray(center, dtype=np.float64)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError('Raycast sensor position must contain two finite world coordinates')
        free_mask = np.zeros(len(self.map.freespace), dtype=bool)
        boundary_mask = np.zeros(len(self.map.boundary), dtype=bool)
        empty = np.empty((0, 2), dtype=np.float32)
        initial = np.floor((center-self.origin) / self.resolution).astype(int)
        if np.any(initial < 0) or np.any(initial >= self.shape):
            return LidarReading(free_mask, boundary_mask, empty,
                                empty if self.free_space == 'ray_cells' else None,
                                empty if self.free_space == 'ray_cells' else None)

        dynamic_distances = self._dynamic_distances(center, dynamic_bodies)
        limits = np.minimum(self.range, dynamic_distances)
        directions = self.directions
        cells = np.tile(initial, (len(directions), 1))
        signs = np.sign(directions).astype(int)
        edges = self.origin + (cells + (signs > 0)) * self.resolution
        crossings = np.divide(edges-center, directions, out=np.full_like(directions, np.inf), where=directions != 0)
        increments = np.divide(self.resolution, np.abs(directions), out=np.full_like(directions, np.inf), where=directions != 0)
        entries = np.zeros(len(directions))
        active = np.ones(len(directions), dtype=bool)
        static_distances = np.full(len(directions), np.inf)
        seen_static = np.zeros(self.occupied.size, dtype=bool)
        free_reach = np.full(self.occupied.size, -np.inf)
        grid_position = (center-self.origin) / self.resolution
        on_grid_edge = np.abs(grid_position-np.round(grid_position)) < 1e-12

        # A ray crosses at most 2*ceil(range/resolution)+2 grid boundaries.
        for _ in range(2*int(np.ceil(self.range/self.resolution)) + 4):
            active &= np.all((cells >= 0) & (cells < self.shape), axis=1) & (entries <= limits + 1e-12)
            indices = np.flatnonzero(active)
            if not len(indices):
                break
            ids = self._ids(cells[indices])
            hits = self.occupied.ravel()[ids].copy()
            seen_static[ids[hits]] = True
            # A parallel beam on a closed edge touches both adjacent rows.
            for axis in (0, 1):
                if not on_grid_edge[axis]:
                    continue
                positions = np.flatnonzero(directions[indices, axis] == 0)
                side = cells[indices[positions]].copy()
                side[:, axis] -= 1
                inside = np.all((side >= 0) & (side < self.shape), axis=1)
                side_ids = self._ids(side[inside])
                blocked = self.occupied.ravel()[side_ids]
                hits[positions[inside][blocked]] = True
                seen_static[side_ids[blocked]] = True
            hit_rays = indices[hits]
            static_distances[hit_rays] = entries[hit_rays]
            active[hit_rays] = False
            indices = indices[~hits]
            if not len(indices):
                continue
            next_crossing = crossings[indices].min(axis=1)
            np.maximum.at(free_reach, self._ids(cells[indices]), np.minimum(next_crossing, limits[indices]))

            # Closed occupied cells block even when a beam grazes their corner.
            ties = indices[np.abs(crossings[indices, 0]-crossings[indices, 1]) < 1e-12]
            for axis in (0, 1):
                side = cells[ties].copy()
                side[:, axis] += signs[ties, axis]
                inside = np.all((side >= 0) & (side < self.shape), axis=1)
                candidates = ties[inside]
                side_ids = self._ids(side[inside])
                blocked = self.occupied.ravel()[side_ids] & (crossings[candidates, axis] <= limits[candidates] + 1e-12)
                seen_static[side_ids[blocked]] = True
                static_distances[candidates[blocked]] = crossings[candidates[blocked], axis]
                active[candidates[blocked]] = False
            cross_axes = crossings[indices] <= next_crossing[:, None] + 1e-12
            cells[indices] += signs[indices] * cross_axes
            crossings[indices] += np.where(cross_axes, increments[indices], 0.)
            entries[indices] = next_crossing

        free_distances = np.linalg.norm(self.map.freespace-center, axis=1)
        free_mask = free_distances <= free_reach[self.free_ids] + 1e-12
        boundary_distances = np.linalg.norm(self.map.boundary-center, axis=1)
        boundary_mask = seen_static[self.boundary_ids] & (boundary_distances <= self.range + 1e-12)
        dynamic_hits = np.isfinite(dynamic_distances) & (dynamic_distances <= self.range + 1e-12) & (dynamic_distances < static_distances-1e-12)
        dynamic_points = (center + directions[dynamic_hits] * dynamic_distances[dynamic_hits, None]).astype(np.float32)
        free_points = obstacle_points = None
        if self.free_space == 'ray_cells':
            distances = np.linalg.norm(self.cell_centers-center, axis=1)
            free_points = self.cell_centers[distances <= free_reach + 1e-12].copy()
            # Intersection, rather than representative-center distance, decides
            # whether a first-hit cell is in range.
            obstacle_points = self.cell_centers[seen_static].copy()
        return LidarReading(free_mask, boundary_mask, np.unique(dynamic_points, axis=0), free_points, obstacle_points)


def build_sensor(agent_settings, map_data, device='cpu'):
    selected = agent_settings['sensor']
    if device == 'cuda':
        if selected['name'] != 'raycast_2d':
            raise ValueError('CUDA environment currently requires raycast_2d')
        from maexp.agents.cuda_raycast import CUDARaycastLidar
        return CUDARaycastLidar(map_data, agent_settings['lidar_range'], selected['num_beams'], selected.get('free_space','map_points'))
    if device != 'cpu':
        raise ValueError('Environment device must be cpu or cuda')
    if selected['name'] == 'legacy':
        return LegacyLidar(map_data, agent_settings['lidar_range'], agent_settings['occlusion_cosine'])
    if selected['name'] == 'raycast_2d':
        return RaycastLidar(map_data, agent_settings['lidar_range'], selected['num_beams'], selected.get('free_space', 'map_points'))
    raise ValueError('Unknown sensor: ' + str(selected['name']))
