"""Current sensor measurements; algorithm representations belong to policies."""

from dataclasses import dataclass, replace

import numpy as np


def readonly_copy(values):
    array = np.asarray(values, dtype=np.float32).copy()
    array.setflags(write=False)
    return array


def world_cloud(points):
    points = np.asarray(points, dtype=np.float32)
    cloud = np.zeros((len(points), 3), dtype=np.float32)
    if len(points):
        cloud[:, :2] = points[:, :2]
    cloud.setflags(write=False)
    return cloud


def bound_world_observation(observation, bounds):
    """Filter outer sensor strips for map history without moving physical states.

    Returned states are safe history indices, including collided cars beyond
    the map. Consumers must retain the original states for navigation/output.
    """
    bounds = np.asarray(bounds, dtype=np.float64)
    lower, upper = bounds[[0, 2]], bounds[[1, 3]]
    last_inside = np.nextafter(upper.astype(np.float32), lower.astype(np.float32))
    frames = []
    for frame in observation['agents']:
        if not frame.collided and ((frame.state[:2] < lower).any() or (frame.state[:2] > upper).any()):
            raise ValueError('Active agent is outside known map bounds')
        # Promote history-only coordinates before subtracting a negative grid
        # origin: float32 subtraction can round nextafter(upper) back outside.
        state = np.asarray(frame.state, dtype=np.float64).copy()
        state[:2] = np.clip(state[:2], lower.astype(np.float32), last_inside)

        def in_bounds(points):
            return points[((points[:, :2] >= lower) & (points[:, :2] < upper)).all(axis=1)].astype(np.float64)

        frames.append(replace(frame, state=state, free_points=in_bounds(frame.free_points),
                              obstacle_points=in_bounds(frame.obstacle_points)))
    return dict(observation, agents=tuple(frames))


@dataclass(frozen=True)
class PointCloudObservation:
    agent_id: int
    frame: str
    timestamp: float
    origin: np.ndarray
    state: np.ndarray
    free_points: np.ndarray
    obstacle_points: np.ndarray
    dynamic_points: np.ndarray
    collided: bool
