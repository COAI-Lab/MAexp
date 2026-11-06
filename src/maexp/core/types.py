"""A scene snapshot contains data, with no rendering or policy dependencies."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class SceneSnapshot:
    map_name: str
    bounds: Tuple[float, float, float, float]
    resolution: float
    freespace: np.ndarray
    obstacles: np.ndarray
    explored: np.ndarray
    detected_obstacles: np.ndarray
    states: np.ndarray
    footprints: np.ndarray
    trajectories: Tuple[np.ndarray, ...]
    collisions: np.ndarray
    rewards: np.ndarray
    goals: Optional[np.ndarray]
    step: int
    episode: int
    elapsed: float
    coverage: float
    terminated: bool
    termination_reason: Optional[str]
    decision_step: int = 0
    global_paths: tuple = ()
    waypoints: Optional[np.ndarray] = None
