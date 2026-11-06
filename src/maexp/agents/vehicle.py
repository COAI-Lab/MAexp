"""Rear-axle vehicle dynamics, equivalent to the original NumPy matrices."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class VehicleSpec:
    length: float = 1.5
    width: float = 1.0
    wheelbase: float = 1.0
    max_speed: float = 8.0
    geometry_resolution: int = 5


def integrate_state(state, control, dt, spec):
    """Predict one physical step using the same scalar operations as advancement."""
    acceleration, steering = np.asarray(control, dtype=np.float32)
    x, y, velocity, yaw = np.asarray(state, dtype=np.float32)
    # Preserve the original speed guard, including a possible one-step overshoot.
    if (velocity > spec.max_speed and acceleration > 0) or (velocity < -spec.max_speed and acceleration < 0):
        acceleration = 0.
    return np.array([
        x + dt * velocity * np.cos(yaw),
        y + dt * velocity * np.sin(yaw),
        velocity + dt * acceleration,
        (yaw + dt * velocity * np.tan(steering) / spec.wheelbase + math.pi) % (2 * math.pi) - math.pi,
    ], dtype=np.float32)


class Vehicle:
    def __init__(self, state, spec):
        self.state = np.asarray(state, dtype=np.float32).copy()
        if self.state.shape != (4,) or not np.isfinite(self.state).all():
            raise ValueError("Vehicle state must be finite [x, y, velocity, theta]")
        self.spec = spec
        self.destroyed = False

    @property
    def center(self):
        return self.state[:2] + .5 * self.spec.length * np.array([np.cos(self.state[3]), np.sin(self.state[3])])

    def advance(self, control, dt):
        if self.destroyed:
            return
        self.state = integrate_state(self.state, control, dt, self.spec)

    def _transform(self, points):
        yaw = self.state[3]
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        return points @ rotation.T + self.center

    def footprint(self):
        half_length, half_width = self.spec.length / 2, self.spec.width / 2
        return self._transform(np.array([[-half_length, -half_width], [half_length, -half_width],
                                        [half_length, half_width], [-half_length, half_width]]))

    def body_points(self):
        x, y = np.meshgrid(np.linspace(-self.spec.length / 2, self.spec.length / 2, self.spec.geometry_resolution),
                           np.linspace(-self.spec.width / 2, self.spec.width / 2, self.spec.geometry_resolution), indexing="ij")
        return self._transform(np.column_stack([x.ravel(), y.ravel()]))
