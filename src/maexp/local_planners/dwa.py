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
        # Match torch.meshgrid(velocity, steering): acceleration is the outer
        # dimension, and argmax keeps the first candidate on a tie.
        acceleration, steering = np.meshgrid(
            np.linspace(-max_acceleration, max_acceleration, self.parameters['acceleration_samples'], dtype=np.float32),
            np.linspace(-max_steering, max_steering, self.parameters['steering_samples'], dtype=np.float32),
            indexing='ij')
        self.candidates = np.column_stack((acceleration.ravel(), steering.ravel()))
        # The original score uses the vehicle center even for body collisions.
        self.reset()

    def reset(self):
        self.static_obstacles = [np.empty((0, 2), dtype=np.float32) for _ in range(self.count)]
        self.episode = None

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
        for index, frame in enumerate(frames):
            static = np.unique(np.concatenate((self.static_obstacles[index], frame.obstacle_points[:, :2])), axis=0)
            self.static_obstacles[index] = static
            dynamic = frame.dynamic_points[:, :2]
            record = dict(static_obstacles=len(static), dynamic_obstacles=len(dynamic), score=None)
            if frame.collided:
                record['status'] = 'collided'
            elif not decision.valid[index]:
                controls[index, 0] = np.clip(-frame.state[2] / self.dt, -self.max_acceleration, self.max_acceleration)
                record['status'] = 'no_goal'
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
                controls[index] = self.candidates[selected]
                score = float(scores[selected])
                record.update(status='tracking', score=score if np.isfinite(score) else None)
            diagnostics.append(record)
        return controls, diagnostics
