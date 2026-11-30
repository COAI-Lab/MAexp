"""A* and waypoint tracking on an observation-owned, partially known map."""

from dataclasses import dataclass, replace
from collections import deque
import heapq
import math

import numpy as np

from maexp.core.observations import bound_world_observation
from maexp.policies.base import PolicyDecision
from maexp.policies.preprocessors.pointcloud_grid import PointCloudGridPreprocessor


def astar_path(traversable, start, goal):
    """Shortest eight-neighbor cell path, with no diagonal corner cutting.

    Return None for blocked, outside or disconnected endpoints. Unknown-space
    policy and obstacle inflation belong to the caller, not this search.
    """
    grid = np.asarray(traversable, dtype=bool)
    if grid.ndim != 2:
        raise ValueError('A* requires a two-dimensional traversability grid')
    start, goal = tuple(start), tuple(goal)
    return _search(grid, {start: 0.}, {goal: 0.})


def _search(grid, starts, goals):
    """Multi-endpoint A*, including continuous connector costs in grid units."""

    def inside(cell):
        return 0 <= cell[0] < grid.shape[0] and 0 <= cell[1] < grid.shape[1]

    starts = {cell: cost for cell, cost in starts.items() if inside(cell) and grid[cell]}
    goals = {cell: cost for cell, cost in goals.items() if inside(cell) and grid[cell]}
    if not starts or not goals:
        return None

    def heuristic(cell):
        return min(max(abs(cell[0]-goal[0]), abs(cell[1]-goal[1])) +
                   (math.sqrt(2)-1)*min(abs(cell[0]-goal[0]), abs(cell[1]-goal[1])) + cost
                   for goal, cost in goals.items())

    pending = [(heuristic(start)+cost, cost, start) for start, cost in starts.items()]
    heapq.heapify(pending)
    costs, parents = dict(starts), {}
    best_cost, best_end = math.inf, None
    while pending:
        if pending[0][0] >= best_cost:
            break
        _, cost, cell = heapq.heappop(pending)
        if cost > costs[cell]:
            continue
        if cell in goals and cost+goals[cell] < best_cost:
            best_cost, best_end = cost+goals[cell], cell
        x, y = cell
        for dx, dy in ((-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            neighbor = (x+dx, y+dy)
            if not inside(neighbor) or not grid[neighbor]:
                continue
            if dx and dy and (not grid[x+dx, y] or not grid[x, y+dy]):
                continue
            candidate = cost + (math.sqrt(2) if dx and dy else 1.)
            if candidate < costs.get(neighbor, math.inf):
                costs[neighbor], parents[neighbor] = candidate, cell
                heapq.heappush(pending, (candidate+heuristic(neighbor), candidate, neighbor))
    if best_end is None:
        return None
    result = [best_end]
    while result[-1] in parents:
        result.append(parents[result[-1]])
    return result[::-1]


def _inflate(obstacles, radius, resolution):
    """Dilate occupied cell centers by a metric clearance disk."""
    blocked = obstacles.copy()
    cells = int(math.ceil(radius / resolution))
    nx, ny = obstacles.shape
    for dx in range(-min(cells, nx-1), min(cells, nx-1)+1):
        for dy in range(-min(cells, ny-1), min(cells, ny-1)+1):
            if math.hypot(dx, dy)*resolution > radius + 1e-12:
                continue
            source = (slice(max(0, -dx), min(nx, nx-dx)), slice(max(0, -dy), min(ny, ny-dy)))
            target = (slice(max(0, dx), min(nx, nx+dx)), slice(max(0, dy), min(ny, ny+dy)))
            blocked[target] |= obstacles[source]
    return blocked


def segment_is_free(start, end, grid, origin, resolution):
    """Check a continuous segment with closed-cell DDA, including grazed corners."""
    position = (np.asarray(start, dtype=float)-origin)/resolution
    target = (np.asarray(end, dtype=float)-origin)/resolution
    direction = target-position
    cell = np.floor(position).astype(int)
    sign = np.sign(direction).astype(int)
    crossings = np.divide(cell+(sign > 0)-position, direction,
                          out=np.full(2, np.inf), where=direction != 0)
    increments = np.divide(1., np.abs(direction), out=np.full(2, np.inf), where=direction != 0)

    def free(candidate):
        return bool(np.all(candidate >= 0) and np.all(candidate < grid.shape) and grid[tuple(candidate)])

    if not free(np.floor(target).astype(int)):
        return False
    for _ in range(sum(grid.shape)+4):
        if not free(cell):
            return False
        for axis in (0, 1):
            if direction[axis] == 0 and abs(position[axis]-round(position[axis])) < 1e-12:
                side = cell.copy()
                side[axis] -= 1
                if np.all(side >= 0) and np.all(side < grid.shape) and not free(side):
                    return False
        crossing = crossings.min()
        if crossing > 1.+1e-12:
            return True
        axes = crossings <= crossing+1e-12
        if axes.all():
            for axis in (0, 1):
                side = cell.copy()
                side[axis] += sign[axis]
                if not free(side):
                    return False
        cell += sign*axes
        crossings += np.where(axes, increments, 0.)
        if crossing >= 1.-1e-12:
            return free(cell)
    return False


@dataclass(frozen=True)
class NavigationPlan:
    decision: PolicyDecision
    paths: tuple
    diagnostics: tuple


class AStarPlanner:
    """Observation-owned map, optimistic unknown cells and safe DWA waypoints.

    Graph nodes are cell centers. Exact observed obstacle points validate
    continuous start/goal connectors and shortcuts; their quantization error
    also expands the graph inflation radius. Dynamic returns remain local.
    """

    def __init__(self, config, grid_config, agent_count, clearance,
                 goal_radius=0., waypoint_tolerance=0., map_bounds=None):
        self.parameters = dict(config['params'])
        radius = self.parameters['obstacle_inflation_radius']
        self.radius = clearance if radius is None else radius
        self.hard_clearance = clearance
        if self.radius < clearance:
            raise ValueError('Global obstacle inflation must cover the local planner clearance')
        self.goal_radius = goal_radius
        self.waypoint_tolerance = waypoint_tolerance
        self.map_bounds = None if map_bounds is None else np.asarray(map_bounds, dtype=float)
        self.preprocessor = PointCloudGridPreprocessor(grid_config, agent_count)
        self.count = agent_count
        self.reset()

    def reset(self):
        self.preprocessor.reset()
        self.episode = None
        self.paths = [None for _ in range(self.count)]
        self.goals = [None for _ in range(self.count)]
        self.endpoints = [None for _ in range(self.count)]
        self.static_points = [np.empty((0, 2), dtype=np.float32) for _ in range(self.count)]
        self.last_planned = np.full(self.count, -1, dtype=int)
        self.previous_grids = [None for _ in range(self.count)]
        self.statuses = ['no_goal']*self.count
        self.progress_history = [deque() for _ in range(self.count)]
        self.progress_goals = [None for _ in range(self.count)]
        self.recovery_requests = np.zeros(self.count, dtype=bool)
        self.recovery_step = -1

    def _stalled(self, index, step, position, goal):
        """Track physical steps, independently of same-observation retries."""
        window = self.parameters.get('no_progress_steps', 0)
        if not window:
            return False
        history = self.progress_history[index]
        if self.progress_goals[index] is None or not np.array_equal(self.progress_goals[index], goal):
            history.clear()
            self.progress_goals[index] = goal.copy()
        if np.linalg.norm(position-goal) <= self.goal_radius:
            history.clear()
        if not history or history[-1][0] != step:
            history.append((step, position.copy()))
        while len(history) > 1 and history[1][0] <= step-window:
            history.popleft()
        elapsed = step-history[0][0]
        distance = float(np.linalg.norm(position-history[0][1]))
        if elapsed >= window and distance < self.parameters.get('progress_min_distance', 2.):
            history.clear()
            history.append((step, position.copy()))
            return True
        return False

    def _segment_clear(self, start, end, raw_grid, grid, obstacles, minimum_clearance=None):
        clearance = self.radius if minimum_clearance is None else minimum_clearance
        if not segment_is_free(start, end, raw_grid, grid.origin, grid.resolution):
            return False
        if not len(obstacles):
            return True
        lower, upper = np.minimum(start, end)-clearance, np.maximum(start, end)+clearance
        nearby = obstacles[np.all((obstacles >= lower) & (obstacles <= upper), axis=1)]
        if not len(nearby):
            return True
        direction = np.asarray(end)-start
        length = float(direction @ direction)
        fractions = np.clip((nearby-start) @ direction / length, 0., 1.) if length else np.zeros(len(nearby))
        distances = np.linalg.norm(nearby-(start+fractions[:, None]*direction), axis=1)
        return bool(np.all(distances >= clearance-1e-9))

    def _start_segment_clear(self, start, end, raw_grid, grid, obstacles):
        if self._segment_clear(start, end, raw_grid, grid, obstacles):
            return True
        if not self.parameters.get('allow_start_escape', False) or not len(obstacles):
            return False
        initial = float(np.linalg.norm(obstacles-start, axis=1).min())
        if initial < self.hard_clearance-1e-9 or initial >= self.radius:
            return False
        if np.linalg.norm(obstacles-end, axis=1).min() < self.radius-1e-9:
            return False
        # Only the start connector may leave the inflated band. Its entire
        # segment must be raw-free and never closer to obstacles than now.
        return self._segment_clear(start, end, raw_grid, grid, obstacles, initial)

    def _connectors(self, position, walkable, raw_grid, grid, obstacles, allow_escape=False):
        """Nearby graph centers with safe continuous connectors to position."""
        cell = grid.world_to_cells(position)
        reach = max(1, int(math.ceil(self.radius/grid.resolution))+1)
        costs = {}
        segment_clear = self._start_segment_clear if allow_escape else self._segment_clear
        for x in range(max(0, cell[0]-reach), min(walkable.shape[0], cell[0]+reach+1)):
            for y in range(max(0, cell[1]-reach), min(walkable.shape[1], cell[1]+reach+1)):
                if walkable[x, y]:
                    center = grid.origin+(np.array([x, y])+.5)*grid.resolution
                    distance = float(np.linalg.norm(center-position))
                    if distance <= self.parameters['lookahead_distance'] and segment_clear(position, center, raw_grid, grid, obstacles):
                        costs[(x, y)] = distance/grid.resolution
        return costs

    def _route(self, position, goal, walkable, raw_grid, grid, obstacles):
        cell = np.floor((goal-grid.origin)/grid.resolution).astype(int)
        if ((cell < 0).any() or (cell >= walkable.shape).any() or
                (self.map_bounds is not None and
                 ((goal < self.map_bounds[[0, 2]]).any() or (goal >= self.map_bounds[[1, 3]]).any()))):
            return None, None, 'goal_outside_map'
        start_cell = np.floor((position-grid.origin)/grid.resolution).astype(int)
        if (start_cell < 0).any() or (start_cell >= walkable.shape).any():
            return None, None, 'start_blocked'
        starts = self._connectors(position, walkable, raw_grid, grid, obstacles, allow_escape=True)
        if not starts:
            return None, None, 'start_blocked'
        exact_goal = self._segment_clear(goal, goal, raw_grid, grid, obstacles)
        if exact_goal:
            goals = self._connectors(goal, walkable, raw_grid, grid, obstacles)
        else:
            # A proxy must still satisfy the policy's original arrival criterion
            # after accounting for DWA's stopping radius and floating error.
            rounding_guard = 4*np.finfo(np.float32).eps*max(1., float(np.linalg.norm(goal)))
            radius = self.goal_radius-self.waypoint_tolerance-rounding_guard
            goals = {}
            if radius > 0:
                cell = grid.world_to_cells(goal)
                reach = int(math.ceil(radius/grid.resolution))+1
                for x in range(max(0, cell[0]-reach), min(walkable.shape[0], cell[0]+reach+1)):
                    for y in range(max(0, cell[1]-reach), min(walkable.shape[1], cell[1]+reach+1)):
                        center = grid.origin+(np.array([x, y])+.5)*grid.resolution
                        if walkable[x, y] and np.linalg.norm(center-goal) <= radius:
                            goals[(x, y)] = 0.
        if not goals:
            return None, None, 'goal_blocked'
        path = _search(walkable, starts, goals)
        if path is None:
            return None, None, 'no_path'
        endpoint = goal.copy() if exact_goal else grid.origin+(np.array(path[-1])+.5)*grid.resolution
        return path, endpoint, 'tracking'

    def plan(self, observation, decision):
        if decision.kind != 'goals' or len(decision.valid) != self.count:
            raise ValueError('A* requires one exploration goal per agent')
        if self.episode != observation['episode']:
            self.reset()
            self.episode = observation['episode']
        history_observation = (observation if self.map_bounds is None else
                               bound_world_observation(observation, self.map_bounds))
        prepared = self.preprocessor.process(history_observation)
        if self.map_bounds is not None:
            prepared = replace(prepared, states=np.asarray([frame.state for frame in observation['agents']]).copy())
        if prepared.step != self.recovery_step:
            self.recovery_requests.fill(False)
            self.recovery_step = prepared.step
        for index, frame in enumerate(history_observation['agents']):
            self.static_points[index] = np.unique(np.concatenate([self.static_points[index], frame.obstacle_points[:, :2]]), axis=0)
        for group in prepared.groups:
            merged = np.unique(np.concatenate([self.static_points[i] for i in group]), axis=0)
            for index in group:
                self.static_points[index] = merged
        values = prepared.states[:, :2].copy()
        valid = np.zeros(self.count, dtype=bool)
        paths, diagnostics = [], []
        for index, grid in enumerate(prepared.maps):
            position = prepared.states[index, :2].astype(np.float64)
            goal = decision.values[index].astype(np.float64)
            obstacles = self.static_points[index]
            record = {'status': 'no_goal', 'replanned': False, 'unknown_cells': 0,
                      'inflation_radius': self.radius, 'waypoint_tolerance': self.waypoint_tolerance,
                      'path': [], 'waypoint': None, 'routed_goal': None}
            world_path = np.empty((0, 2), dtype=np.float32)
            stalled = False
            if prepared.active[index] and decision.valid[index]:
                stalled = self._stalled(index, prepared.step, position, goal)
            else:
                self.progress_history[index].clear()
                self.progress_goals[index] = None
            if stalled:
                self.recovery_requests[index] = True
                self.paths[index] = self.goals[index] = self.endpoints[index] = None
                self.previous_grids[index] = None
                self.statuses[index] = 'no_progress'
                record.update(status='no_progress', no_progress_steps=self.parameters['no_progress_steps'],
                              progress_min_distance=self.parameters.get('progress_min_distance', 2.))
            elif not prepared.active[index] or not decision.valid[index]:
                self.paths[index] = self.goals[index] = self.endpoints[index] = None
                record['status'] = 'collided' if not prepared.active[index] else 'no_goal'
            else:
                quantization = 0.
                if len(obstacles):
                    centers = grid.origin+(grid.world_to_cells(obstacles)+.5)*grid.resolution
                    quantization = float(np.linalg.norm(centers-obstacles, axis=1).max())
                blocked = _inflate(grid.obstacles, self.radius+quantization, grid.resolution)
                raw_grid = ~grid.obstacles if self.parameters['allow_unknown'] else grid.free & ~grid.obstacles
                walkable = raw_grid & ~blocked
                path = self.paths[index]
                if path:
                    centers = grid.origin+(np.asarray(path)+.5)*grid.resolution
                    closest = int(np.argmin(np.linalg.norm(centers-position, axis=1)))
                    path = path[closest:]
                changed_goal = self.goals[index] is None or not np.array_equal(self.goals[index], goal)
                expired = prepared.step-self.last_planned[index] >= self.parameters['replan_interval']
                path_blocked = path is not None and (
                    any(not walkable[cell] for cell in path) or
                    any(a[0] != b[0] and a[1] != b[1] and
                        (not walkable[a[0], b[1]] or not walkable[b[0], a[1]])
                        for a, b in zip(path, path[1:])))
                changed_map = self.previous_grids[index] is None or not np.array_equal(walkable, self.previous_grids[index])
                displaced = bool(path and np.linalg.norm(grid.origin+(np.asarray(path[0])+.5)*grid.resolution-position) > self.parameters['lookahead_distance'])
                connector_blocked = bool(path and (
                    not self._start_segment_clear(position, grid.origin+(np.asarray(path[0])+.5)*grid.resolution, raw_grid, grid, obstacles) or
                    not self._segment_clear(grid.origin+(np.asarray(path[-1])+.5)*grid.resolution,
                                            self.endpoints[index], raw_grid, grid, obstacles)))
                retry = changed_goal or expired or path_blocked or displaced or connector_blocked or (path is None and changed_map)
                if retry:
                    record['replanned'] = True
                    self.last_planned[index] = prepared.step
                    self.goals[index] = goal.copy()
                    path, self.endpoints[index], self.statuses[index] = self._route(position, goal, walkable, raw_grid, grid, obstacles)
                self.paths[index] = path
                self.previous_grids[index] = walkable
                record['status'] = self.statuses[index]
                if path:
                    centers = grid.origin+(np.asarray(path)+.5)*grid.resolution
                    endpoint = self.endpoints[index]
                    candidates = np.vstack([centers, endpoint])
                    distance = np.linalg.norm(candidates[0]-position)
                    selected = None
                    for item, point in enumerate(candidates):
                        if item:
                            distance += np.linalg.norm(point-candidates[item-1])
                        if distance > self.parameters['lookahead_distance']+1e-9:
                            break
                        if self._start_segment_clear(position, point, raw_grid, grid, obstacles):
                            selected = point
                    if selected is None:
                        record['status'] = 'start_blocked'
                        self.paths[index] = None  # Retry if the vehicle drifted off the cached path.
                        self.previous_grids[index] = None
                    else:
                        values[index], valid[index] = selected, True
                        world_path = np.vstack([position, centers, endpoint]).astype(np.float32)
                        record.update(path=world_path.tolist(), waypoint=selected.tolist(), routed_goal=endpoint.tolist(),
                                      unknown_cells=sum(not grid.free[cell] for cell in path))
                        if (self.parameters.get('allow_start_escape', False) and len(obstacles)
                                and np.linalg.norm(obstacles-position, axis=1).min() < self.radius):
                            record['start_escape'] = True
            world_path.setflags(write=False)
            paths.append(world_path)
            diagnostics.append(record)
        feedback = {'recovery_requested': self.recovery_requests.tolist()} if self.recovery_requests.any() else {}
        return NavigationPlan(PolicyDecision('goals', values, valid, decision.revision, feedback), tuple(paths), tuple(diagnostics))
