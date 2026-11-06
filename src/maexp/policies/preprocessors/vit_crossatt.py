"""Private world history, optional whole-map fitting, and centered actor images."""

from dataclasses import dataclass, replace

import numpy as np

from maexp.agents.vehicle import Vehicle, VehicleSpec
from maexp.core.observations import bound_world_observation
from maexp.policies.preprocessors.pointcloud_grid import PointCloudGridPreprocessor


@dataclass(frozen=True)
class ViTCrossAttInput:
    images: object
    neighbor_indices: np.ndarray
    neighbor_valid: np.ndarray
    states: np.ndarray
    active: np.ndarray
    step: int


def decode_goals(logits, states, world_per_cell=None):
    logits, states = np.asarray(logits, dtype=np.float32), np.asarray(states, dtype=np.float32)
    if logits.shape != (len(states), 68) or states.shape != (len(logits), 4) or not np.isfinite(logits).all():
        raise ValueError('Action decoding requires finite (agents,68) logits and (agents,4) states')
    regions = np.argmax(logits[:, :64], axis=1)
    # RLlib's deterministic Tuple(Categorical, DiagGaussian) action uses argmax
    # and the first two Gaussian parameters (means), then clips Box to [-1,1].
    offsets = np.clip(logits[:, 64:66], -1., 1.)
    cells = np.column_stack((regions // 8, regions % 8)).astype(np.float32)
    local = (2 * cells + 1 - offsets) * np.float32(125. / 16.)
    displacement = local - np.float32(62.5)
    if world_per_cell is not None:
        scale = np.asarray(world_per_cell, dtype=np.float32)
        if scale.shape != (2,) or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError('world_per_cell must contain two positive finite scales')
        displacement *= scale
    return states[:, :2] + displacement, regions


class ViTCrossAttPreprocessor:
    def __init__(self, config, agent_count, vehicle_spec=None, map_geometry=None):
        self.fit_map = config.get('fit_map', False)
        self.world_per_cell = None
        history_config = dict(config, sharing='none')
        self.provenance = {'fit_map': self.fit_map, 'model_shape': [125, 125]}
        if self.fit_map:
            if not isinstance(map_geometry, dict) or not {'bounds', 'resolution'}.issubset(map_geometry):
                raise ValueError('fit_map requires known map geometry (bounds and resolution)')
            bounds = np.asarray(map_geometry['bounds'], dtype=np.float64)
            resolution = float(map_geometry['resolution'])
            if (bounds.shape != (4,) or not np.isfinite(bounds).all() or not np.isfinite(resolution) or
                    resolution <= 0 or bounds[1] <= bounds[0] or bounds[3] <= bounds[2]):
                raise ValueError('Invalid map geometry for fit_map')
            self.world_origin = bounds[[0, 2]]
            self.world_bounds = bounds
            self.world_size = bounds[[1, 3]] - self.world_origin
            self.world_per_cell = self.world_size / 125.
            # Bounds describe cell edges; normalize rounding noise from float32
            # map coordinates before choosing the native history canvas.
            shape = np.maximum(1, np.ceil(self.world_size / resolution - 1.e-5).astype(int))
            history_config.update(origin=self.world_origin.tolist(), shape=shape.tolist(), resolution=resolution)
            self.provenance.update(world_bounds=bounds.tolist(), native_shape=shape.tolist(),
                                   native_resolution=resolution, world_per_model_cell=self.world_per_cell.tolist(),
                                   world_to_model_scale=(1. / self.world_per_cell).tolist(),
                                   resize='max_pool_down_then_nearest_up', crop_reference='rear_axle')
        self.history = PointCloudGridPreprocessor(history_config, agent_count)
        self.spec = VehicleSpec() if vehicle_spec is None else vehicle_spec
        self.count = agent_count
        self.mean = np.asarray([.0474, .171, .0007], dtype=np.float32)
        self.std = np.asarray([.4430, .3323, .7], dtype=np.float32)

    def world_to_model(self, points):
        points = np.asarray(points, dtype=np.float64)
        return (points - self.world_origin) / self.world_per_cell if self.fit_map else points.copy()

    def model_to_world(self, points):
        points = np.asarray(points, dtype=np.float64)
        return self.world_origin + points * self.world_per_cell if self.fit_map else points.copy()

    def reset(self):
        self.history.reset()

    @property
    def episode(self):
        return self.history.episode

    def process(self, observation, make_images=True):
        history_observation = observation
        if self.fit_map:
            history_observation = bound_world_observation(observation, self.world_bounds)
        prepared = self.history.process(history_observation)
        if self.fit_map:
            prepared = replace(prepared, states=np.asarray([frame.state for frame in observation['agents']]).copy())
        indices = np.zeros((self.count, 2), dtype=np.int64)
        valid = np.zeros((self.count, 2), dtype=bool)
        links = np.asarray(observation['communication_mask'], dtype=bool)
        for agent in range(self.count):
            candidates = np.flatnonzero(links[agent])
            candidates = candidates[candidates != agent]
            # The old environment ranked neighbors by its four-component state
            # distance. IDs never become network channels; retain ordering here.
            distances = np.linalg.norm(prepared.states[candidates] - prepared.states[agent], axis=1)
            neighbors = candidates[np.argsort(distances, kind='stable')][:2]
            indices[agent, :len(neighbors)] = neighbors
            valid[agent, :len(neighbors)] = True
        images = None
        if make_images:
            images = self._images(prepared, observation, indices, valid)
        return ViTCrossAttInput(images, indices, valid, prepared.states, prepared.active, prepared.step)

    def _images(self, prepared, observation, indices, valid):
        import torch
        from torch.nn import functional as functional
        images = []
        for agent, grid in enumerate(prepared.maps):
            raw = np.zeros((3, *self.history.shape), dtype=np.float32)
            raw[0], raw[1] = grid.free * .5, grid.obstacles * .5
            # Source input marks sensor/vehicle center, while the crop and goal
            # decoder reference the rear axle. Do not merge a neighbor's history.
            cell = np.floor((observation['agents'][agent].origin[:2] - grid.origin) / grid.resolution).astype(int)
            lower = np.clip(cell - 1, 0, self.history.shape)
            upper = np.clip(cell + 2, 0, self.history.shape)
            raw[2, lower[0]:upper[0], lower[1]:upper[1]] = .8
            for neighbor in indices[agent, valid[agent]]:
                points = Vehicle(prepared.states[neighbor], self.spec).body_points()
                cells = np.floor((points - grid.origin) / grid.resolution).astype(int)
                inside = ((cells >= 0) & (cells < np.asarray(self.history.shape))).all(axis=1)
                cells = cells[inside]
                raw[2, cells[:, 0], cells[:, 1]] = .5
            images.append(self.render_channels(raw, prepared.states[agent]))
        return np.stack(images)

    def history_grid_cell(self, point):
        return np.floor((point-self.history.origin)/self.history.resolution).astype(int)

    def render_channels(self, raw, state, mask=False):
        """Shared online/offline fitting, rear-axle centering and normalization."""
        import torch
        from torch.nn import functional as functional
        if self.fit_map:
            tensor = torch.from_numpy(raw).unsqueeze(0)
            reduced = tuple(min(size, 125) for size in self.history.shape)
            if reduced != self.history.shape:
                tensor = (-functional.adaptive_max_pool2d(-tensor, reduced) if mask
                          else functional.adaptive_max_pool2d(tensor, reduced))
            raw = functional.interpolate(tensor, size=(125, 125), mode='nearest')[0].numpy()
            if not mask:
                raw[0, raw[1] > 0] = 0.
        canvas = np.zeros((3, 250, 250), dtype=np.float64)
        if mask:
            canvas[2] = 1.
        else:
            canvas[1] = .5
        canvas[:, 62:187, 62:187] = raw
        rear = (np.floor(np.clip(self.world_to_model(state[:2]), 0, 124)).astype(int)
                if self.fit_map else self.history_grid_cell(state[:2]))
        crop = canvas[:, rear[0]:rear[0]+124, rear[1]:rear[1]+124]
        if crop.shape != (3, 124, 124):
            raise ValueError('State outside actor canvas; enable fit_map')
        tensor = torch.from_numpy(crop.copy()).unsqueeze(0)
        image = functional.interpolate(tensor, size=(128, 128), mode='bilinear', align_corners=False)[0]
        if mask:
            return (image.numpy() >= 1. - 1.e-6).astype(np.float32)
        image = (image - torch.from_numpy(self.mean)[:, None, None]) / torch.from_numpy(self.std)[:, None, None]
        return image.numpy().astype(np.float32)
