"""Simultaneous controls, sensing, collisions and exploration accounting."""

from copy import deepcopy

import numpy as np

from maexp.agents.vehicle import Vehicle, VehicleSpec
from maexp.agents.sensors import DynamicBody, build_sensor
from maexp.core.types import SceneSnapshot
from maexp.core.observations import PointCloudObservation, readonly_copy, world_cloud


class ExplorationEnv:
    def __init__(self, map_data, config):
        self.map = map_data
        self.config = config
        self.settings = config["environment"]
        self.agent_settings = config["agents"]
        self.count = self.agent_settings["count"]
        self.spec = VehicleSpec(**{key: self.agent_settings[key] for key in ["length", "width", "wheelbase", "max_speed", "geometry_resolution"]})
        self.sensor = build_sensor(self.agent_settings, map_data, config['runtime']['simulation_device'])
        self.rng = np.random.default_rng(config["experiment"]["seed"])
        self.episode = -1
        self.vehicles = []

    def _initial_states(self):
        configured = self.agent_settings["initial_states"]
        if configured is not None:
            states = np.asarray(configured, dtype=np.float32)
            if states.shape != (self.count, 4) or not np.isfinite(states).all():
                raise ValueError("Initial states must be finite (agent_count, 4)")
            if any(np.linalg.norm(self.map.freespace - state[:2], axis=1).min() > self.map.resolution * .75 for state in states):
                raise ValueError("Initial positions must lie in map freespace")
            return states
        selected = []
        for index in self.rng.permutation(len(self.map.freespace)):
            position = self.map.freespace[index]
            candidate = Vehicle([position[0], position[1], 0., self.rng.uniform(-np.pi, np.pi)], self.spec)
            if self._collision_flags(selected + [candidate], initial=True).any():
                continue
            selected.append(candidate)
            if len(selected) == self.count:
                return np.asarray([vehicle.state for vehicle in selected], dtype=np.float32)
        raise ValueError("Map has insufficient collision-free initial positions")

    def reset(self):
        rng_state = deepcopy(self.rng.bit_generator.state)
        try:
            states = self._initial_states()
            candidates = [Vehicle(state, self.spec) for state in states]
            collisions = self._collision_flags(candidates, initial=True)
            if collisions.any():
                raise ValueError("Initial vehicles violate collision clearance")
        except ValueError:
            self.rng.bit_generator.state = rng_state
            raise
        self.vehicles = candidates
        self.collisions = collisions
        self.episode += 1
        self.step_number = 0
        self.terminated = False
        self.termination_reason = None
        self.known_free = np.zeros((self.count, len(self.map.freespace)), dtype=bool)
        self.known_boundary = np.zeros((self.count, len(self.map.boundary)), dtype=bool)
        self.merged_free = np.zeros(len(self.map.freespace), dtype=bool)
        self.rewards = np.zeros(self.count)
        self.trajectories = [[vehicle.center.copy()] for vehicle in self.vehicles]
        self.measured_free = set()
        self.measured_obstacles = set()
        self._sense()
        self.merged_free[:] = self.known_free.any(axis=0)
        return self.observation()

    def _collision_flags(self, vehicles, initial=False):
        threshold = self.settings["collision_threshold"] * (3 if initial else 1)
        bodies = [vehicle.body_points() if self.settings["use_all_points_collision"] else vehicle.state[None, :2] for vehicle in vehicles]
        if hasattr(self.sensor, 'collision_flags'):
            return self.sensor.collision_flags(bodies, threshold, self.settings['use_all_points_collision'])
        flags = np.zeros(len(vehicles), dtype=bool)
        xmin, xmax, ymin, ymax = self.map.bounds
        for index, points in enumerate(bodies):
            distances = np.linalg.norm(points[:, None, :] - self.map.boundary[None, :, :], axis=2)
            collision = distances.min() < threshold
            for other_index, other in enumerate(bodies):
                if other_index != index:
                    collision |= np.linalg.norm(points[:, None, :] - other[None, :, :], axis=2).min() < threshold
            collision |= np.any((points[:, 0] < xmin) | (points[:, 0] > xmax) | (points[:, 1] < ymin) | (points[:, 1] > ymax))
            flags[index] = bool(collision)
        return flags

    def _check_collisions(self):
        self.collisions |= self._collision_flags(self.vehicles)
        for index, vehicle in enumerate(self.vehicles):
            vehicle.destroyed = bool(self.collisions[index])

    def _sense(self):
        bodies = [DynamicBody(vehicle.body_points(), vehicle.footprint()) for vehicle in self.vehicles]
        if hasattr(self.sensor, 'observe_batch'):
            self.readings = self.sensor.observe_batch([vehicle.center for vehicle in self.vehicles], bodies)
        else:
            self.readings = [self.sensor.observe(vehicle.center, [body for other_index, body in enumerate(bodies) if other_index != index])
                             for index, vehicle in enumerate(self.vehicles)]
        for index, reading in enumerate(self.readings):
            self.known_free[index] |= reading.visible_free
            self.known_boundary[index] |= reading.visible_boundary
            if reading.free_points is not None:
                self.measured_free.update(map(tuple, reading.free_points))
                self.measured_obstacles.update(map(tuple, reading.obstacle_points))

    def _calculate_rewards(self):
        visible = np.asarray([reading.visible_free for reading in self.readings])
        parameters = self.settings["reward"]
        new_area = (visible & ~self.merged_free).sum(axis=1)
        overlap = np.zeros(self.count)
        for index in range(self.count):
            for other in range(index + 1, self.count):
                amount = (visible[index] & visible[other]).sum()
                overlap[index] += amount
                overlap[other] += amount
        time_cost = 1 - self.coverage
        normalization = parameters["normalization_area"] / len(self.map.freespace)
        self.rewards = (parameters["new_area_weight"] * new_area - parameters["overlap_weight"] * overlap - parameters["time_weight"] * time_cost) * normalization
        self.merged_free |= self.known_free.any(axis=0)
        return normalization

    @property
    def coverage(self):
        return float(self.merged_free.sum() / len(self.map.freespace))

    def observation(self):
        # Only current sensor samples leave this boundary. Metric history stays internal.
        states = np.asarray([vehicle.state for vehicle in self.vehicles]).copy()
        distances = np.linalg.norm(states[:, None, :2] - states[None, :, :2], axis=2)
        communication_mask = distances < self.settings["communication_range"]
        np.fill_diagonal(communication_mask, False)
        timestamp = self.step_number * self.settings["dt"]
        frames = tuple(PointCloudObservation(
            agent_id=index, frame="world", timestamp=timestamp,
            origin=readonly_copy([*vehicle.center, 0.]), state=readonly_copy(vehicle.state),
            free_points=world_cloud(self.map.freespace[reading.visible_free] if reading.free_points is None else reading.free_points),
            obstacle_points=world_cloud(self.map.boundary[reading.visible_boundary] if reading.obstacle_points is None else reading.obstacle_points),
            dynamic_points=world_cloud(reading.dynamic_points), collided=bool(self.collisions[index]),
        ) for index, (vehicle, reading) in enumerate(zip(self.vehicles, self.readings)))
        communication_mask.setflags(write=False)
        return {"agents": frames, "communication_mask": communication_mask,
                "step": self.step_number, "timestamp": timestamp, "episode": self.episode}

    def step(self, controls):
        if not self.vehicles:
            raise RuntimeError("reset() must precede step()")
        if self.terminated:
            raise RuntimeError("Episode terminated; reset before advancing")
        controls = np.asarray(controls, dtype=np.float32)
        if controls.shape != (self.count, 2) or not np.isfinite(controls).all():
            raise ValueError("Controls must be finite (agent_count, 2)")
        if np.any(np.abs(controls[:, 0]) > self.agent_settings["max_acceleration"]) or np.any(np.abs(controls[:, 1]) > self.agent_settings["max_steering_angle"]):
            raise ValueError("Controls exceed vehicle limits")
        for vehicle, control in zip(self.vehicles, controls):
            vehicle.advance(control, self.settings["dt"])
        self.step_number += 1
        self._check_collisions()
        self._sense()
        normalization = self._calculate_rewards()
        for trail, vehicle in zip(self.trajectories, self.vehicles):
            trail.append(vehicle.center.copy())
        if self.coverage > self.settings["termination_coverage"]:
            self.termination_reason = "coverage"
            self.rewards += self.settings["reward"]["completion_bonus"] * normalization
        elif self.collisions.all():
            self.termination_reason = "all_agents_collided"
            self.rewards -= self.settings["reward"]["failure_penalty"] * normalization
        elif self.step_number >= self.settings["max_steps"]:
            self.termination_reason = "max_steps"
        self.terminated = self.termination_reason is not None
        return self.observation(), self.rewards.copy(), self.terminated

    def snapshot(self):
        if not self.vehicles:
            raise RuntimeError("reset() must precede snapshot()")
        ray_cells = self.agent_settings['sensor'].get('free_space') == 'ray_cells'
        return SceneSnapshot(
            map_name=self.map.name, bounds=self.map.bounds, resolution=self.map.resolution,
            freespace=self.map.freespace, obstacles=self.map.obstacles,
            explored=np.asarray(sorted(self.measured_free), dtype=np.float32).reshape(-1, 2) if ray_cells else self.map.freespace[self.merged_free].copy(),
            detected_obstacles=np.asarray(sorted(self.measured_obstacles), dtype=np.float32).reshape(-1, 2) if ray_cells else self.map.boundary[self.known_boundary.any(axis=0)].copy(),
            states=np.asarray([vehicle.state for vehicle in self.vehicles]).copy(),
            footprints=np.asarray([vehicle.footprint() for vehicle in self.vehicles]),
            trajectories=tuple(np.asarray(trail).copy() for trail in self.trajectories),
            collisions=self.collisions.copy(), rewards=self.rewards.copy(), goals=None,
            step=self.step_number, episode=self.episode, elapsed=self.step_number * self.settings["dt"],
            coverage=self.coverage, terminated=self.terminated, termination_reason=self.termination_reason,
        )
