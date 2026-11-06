"""Accumulate current measurements into a policy-owned world grid."""

from dataclasses import dataclass

import numpy as np


def connected_groups(links):
    remaining = set(range(len(links)))
    groups = []
    while remaining:
        pending = [min(remaining)]
        group = set()
        while pending:
            index = pending.pop()
            if index in group:
                continue
            group.add(index)
            pending.extend(int(neighbor) for neighbor in np.flatnonzero(links[index]) if neighbor not in group)
        remaining -= group
        groups.append(tuple(sorted(group)))
    return tuple(groups)


def _readonly(array):
    result = array.copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class GridMap:
    free: np.ndarray
    obstacles: np.ndarray
    origin: np.ndarray
    resolution: float

    def world_to_cells(self, points):
        values = np.asarray(points)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite point in policy grid input")
        cells = np.floor((values[..., :2] - self.origin) / self.resolution).astype(np.int64)
        if np.any(cells < 0) or np.any(cells >= np.asarray(self.free.shape)):
            raise ValueError("Point outside configured policy grid; adjust origin/shape/resolution")
        return cells

    def cells_to_world(self, cells):
        return self.origin + np.asarray(cells) * self.resolution


@dataclass(frozen=True)
class GridPolicyInput:
    maps: tuple
    groups: tuple
    states: np.ndarray
    origins: np.ndarray
    active: np.ndarray
    step: int


class PointCloudGridPreprocessor:
    def __init__(self, config, agent_count):
        self.origin = np.asarray(config["origin"], dtype=np.float32)
        self.shape = tuple(config["shape"])
        self.resolution = float(config["resolution"])
        self.sharing = config["sharing"]
        self.count = agent_count
        self.reset()

    def reset(self):
        self.free = np.zeros((self.count, *self.shape), dtype=bool)
        self.obstacles = np.zeros_like(self.free)
        self.episode = None
        self.last_step = -1

    def process(self, observation):
        frames = observation["agents"]
        if len(frames) != self.count:
            raise ValueError("Policy observation agent count changed")
        links = np.asarray(observation["communication_mask"], dtype=bool)
        if links.shape != (self.count, self.count) or not np.array_equal(links, links.T):
            raise ValueError("Communication matrix must be symmetric (agent_count, agent_count)")
        grid = GridMap(self.free[0], self.obstacles[0], self.origin, self.resolution)
        converted = []
        for index, frame in enumerate(frames):
            if frame.frame != "world":
                raise ValueError("pointcloud_grid expects world-coordinate measurements")
            if frame.agent_id != index:
                raise ValueError("Point-cloud frames must be ordered by agent_id")
            own_cell = grid.world_to_cells(frame.state[:2])
            converted.append((grid.world_to_cells(frame.free_points), grid.world_to_cells(frame.obstacle_points), own_cell))
        if self.episode != observation["episode"]:
            self.reset()
            self.episode = observation["episode"]
        if observation["step"] < self.last_step:
            raise ValueError("Policy observations must progress monotonically within an episode")
        for index, (free_cells, obstacle_cells, own_cell) in enumerate(converted):
            if len(free_cells):
                self.free[index, free_cells[:, 0], free_cells[:, 1]] = True
            if len(obstacle_cells):
                self.obstacles[index, obstacle_cells[:, 0], obstacle_cells[:, 1]] = True
            if not frames[index].collided:
                self.free[index, own_cell[0], own_cell[1]] = True
        groups = connected_groups(links) if self.sharing == "connected" else tuple((index,) for index in range(self.count))
        for group in groups:
            merged_free = self.free[list(group)].any(axis=0)
            merged_obstacles = self.obstacles[list(group)].any(axis=0)
            for index in group:
                self.free[index] = merged_free
                self.obstacles[index] = merged_obstacles
        self.free &= ~self.obstacles
        self.last_step = observation["step"]
        maps = tuple(GridMap(_readonly(self.free[index]), _readonly(self.obstacles[index]),
                             _readonly(self.origin), self.resolution) for index in range(self.count))
        return GridPolicyInput(maps, groups, np.asarray([frame.state for frame in frames]).copy(),
                               np.asarray([frame.origin for frame in frames]).copy(),
                               np.asarray([not frame.collided for frame in frames]), observation["step"])
