"""Original env_v8 DWA scoring adapted to the platform's measured point clouds.

Prediction and scoring follow env_v8.Multiagent_exploration.DWA: sample a fixed
control grid, predict without the physical speed guard, score the final vehicle
center and add a logarithmic obstacle penalty. Static history and current
dynamic measurements come from the platform observations. The old
sensor's pseudo-obstacles and zero-padded 8000-point buffer are not recreated.
"""

import numpy as np


class DWAPlanner:
    def __init__(self, config, spec, agent_count, dt, max_acceleration, max_steering,
                 collision_threshold, use_body):
        self.parameters = dict(config['params'])
        self.spec = spec
        self.count = agent_count
        self.dt = dt
        self.max_acceleration = max_acceleration
        self.penalty_distance = self.parameters['multi_para'] * collision_threshold
        self.hard_clearance = collision_threshold + (float(np.hypot(spec.length, spec.width / 2)) if use_body else 0.)
        # Match torch.meshgrid(velocity, steering): acceleration is the outer
        # dimension, and argmax keeps the first candidate on a tie.
        acceleration, steering = np.meshgrid(
            np.linspace(-max_acceleration, max_acceleration, self.parameters['acceleration_samples'], dtype=np.float32),
            np.linspace(-max_steering, max_steering, self.parameters['steering_samples'], dtype=np.float32),
            indexing='ij')
        self.candidates = np.column_stack((acceleration.ravel(), steering.ravel()))
        minimum_recovery_speed = float(np.abs(self.candidates[self.candidates[:, 0] != 0, 0]).min()) * dt
        if 0 < self.parameters.get('recovery_speed', 0.) < minimum_recovery_speed - 1.e-6:
            raise ValueError('recovery_speed is below the acceleration grid speed increment')
        # The original score uses the vehicle center even for body collisions.
        self.reset()

    def reset(self):
        self.static_obstacles = [np.empty((0, 2), dtype=np.float32) for _ in range(self.count)]
        self.episode = None
        self.recovering = np.zeros(self.count, dtype=bool)
        self.recovery_anchors = np.zeros((self.count, 2), dtype=np.float32)
        self.last_steering = np.zeros(self.count, dtype=np.float32)

    def _recovery_admissible(self, state, obstacles, speed):
        """Check one physical action followed by a feasible complete brake."""
        current = np.broadcast_to(np.asarray(state, dtype=np.float32), (len(self.candidates), 4)).copy()
        admissible = np.abs(current[:, 2] + self.dt * self.candidates[:, 0]) <= speed + 1.e-6
        if not len(obstacles):
            return admissible
        braking_steps = int(np.ceil((abs(float(state[2])) + self.max_acceleration * self.dt)
                                    / (self.max_acceleration * self.dt))) + 2
        for step in range(braking_steps):
            x, y, velocity, yaw = current.T
            acceleration = (self.candidates[:, 0] if step == 0 else
                            np.clip(-velocity / self.dt, -self.max_acceleration, self.max_acceleration))
            current = np.column_stack((
                x + self.dt * velocity * np.cos(yaw),
                y + self.dt * velocity * np.sin(yaw),
                velocity + self.dt * acceleration,
                (yaw + self.dt * velocity * np.tan(self.candidates[:, 1]) / self.spec.wheelbase + np.pi) % (2 * np.pi) - np.pi,
            )).astype(np.float32)
            indices = np.flatnonzero(admissible)
            if not len(indices):
                break
            distances = np.linalg.norm(current[indices, None, :2] - obstacles[None], axis=-1).min(axis=1)
            admissible[indices] &= distances >= self.hard_clearance + 1.e-5
        return admissible

    def predict(self, state, control):
        """Predict one control or a batch; preserve legacy speed/yaw behavior."""
        control = np.asarray(control, dtype=np.float32)
        controls = np.atleast_2d(control)
        current = np.broadcast_to(np.asarray(state, dtype=np.float32), (len(controls), 4)).copy()
        trajectory = []
        for _ in range(self.parameters['prediction_steps']):
            x, y, velocity, yaw = current.T
            current = np.column_stack((
                x + self.dt * velocity * np.cos(yaw),
                y + self.dt * velocity * np.sin(yaw),
                velocity + self.dt * controls[:, 0],
                yaw + self.dt * velocity * np.tan(controls[:, 1]) / self.spec.width,
            )).astype(np.float32)
            trajectory.append(current)
        result = np.stack(trajectory, axis=1)
        return result[0] if control.ndim == 1 else result

    def plan(self, observation, decision):
        frames = observation['agents']
        if decision.kind != 'goals' or len(frames) != self.count or len(decision.values) != self.count:
            raise ValueError('DWA requires one goal and point-cloud frame per agent')
        if any(frame.frame != 'world' or frame.agent_id != index for index, frame in enumerate(frames)):
            raise ValueError('DWA requires ordered world-coordinate frames')
        if self.episode != observation['episode']:
            self.reset()
            self.episode = observation['episode']
        controls = np.zeros((self.count, 2), dtype=np.float32)
        diagnostics = []
        recovery_speed = self.parameters.get('recovery_speed', 0.)
        requests = np.asarray(decision.diagnostics.get('recovery_requested', [False] * self.count)
                              if recovery_speed else [False] * self.count, dtype=bool)
        if requests.shape != (self.count,):
            raise ValueError('recovery_requested must contain one flag per agent')
        for index, frame in enumerate(frames):
            if recovery_speed:
                if requests[index] and not self.recovering[index]:
                    self.recovering[index] = True
                    self.recovery_anchors[index] = frame.state[:2]
                elif self.recovering[index] and np.linalg.norm(frame.state[:2]-self.recovery_anchors[index]) >= self.parameters.get('recovery_distance', 2.):
                    self.recovering[index] = False
            static = np.unique(np.concatenate((self.static_obstacles[index], frame.obstacle_points[:, :2])), axis=0)
            self.static_obstacles[index] = static
            dynamic = frame.dynamic_points[:, :2]
            record = dict(static_obstacles=len(static), dynamic_obstacles=len(dynamic), score=None)
            if frame.collided:
                self.recovering[index] = False
                record['status'] = 'collided'
            elif not decision.valid[index]:
                controls[index, 0] = np.clip(-frame.state[2] / self.dt, -self.max_acceleration, self.max_acceleration)
                record['status'] = 'no_goal'
                if self.recovering[index]:
                    controls[index, 1] = self.last_steering[index]
                    record['status'] = 'recovery_waiting'
            else:
                final = self.predict(frame.state, self.candidates)[:, -1]
                centers = final[:, :2] + .5 * self.spec.length * np.column_stack((np.cos(final[:, 3]), np.sin(final[:, 3])))
                scores = -np.linalg.norm(centers - decision.values[index], axis=1)
                obstacles = np.concatenate((static, dynamic))
                if len(obstacles) and self.parameters['obstacle_weight'] > 0:
                    distances = np.linalg.norm(centers[:, None] - obstacles[None], axis=-1).min(axis=1)
                    near = distances < self.penalty_distance
                    with np.errstate(divide='ignore'):
                        scores[near] += self.parameters['obstacle_weight'] * np.log(distances[near] / self.penalty_distance)
                selected = int(np.argmax(scores))
                status = 'tracking'
                if self.recovering[index]:
                    if abs(frame.state[2]) > recovery_speed + 1.e-6:
                        brake = -np.sign(frame.state[2]) * self.max_acceleration
                        mask = np.isclose(self.candidates[:, 0], brake)
                        selected = int(np.argmax(np.where(mask, scores, -np.inf)))
                        status = 'recovery_braking'
                    else:
                        admissible = self._recovery_admissible(frame.state, obstacles, recovery_speed)
                        record['admissible_controls'] = int(admissible.sum())
                        if not admissible.any():
                            controls[index] = [np.clip(-frame.state[2] / self.dt, -self.max_acceleration, self.max_acceleration),
                                               self.last_steering[index]]
                            record['status'] = 'recovery_blocked'
                            diagnostics.append(record)
                            continue
                        scores = np.where(admissible, -np.linalg.norm(centers-decision.values[index], axis=1), -np.inf)
                        selected = int(np.argmax(scores))
                        status = 'recovering'
                controls[index] = self.candidates[selected]
                score = float(scores[selected])
                record.update(status=status, score=score if np.isfinite(score) else None)
            self.last_steering[index] = controls[index, 1]
            diagnostics.append(record)
        return controls, diagnostics
