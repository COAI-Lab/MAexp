"""Frontier extraction, reachable distances and local frontier clustering."""

from collections import deque

import numpy as np


def _neighbor_any(mask):
    result = np.zeros_like(mask)
    result[1:, :] |= mask[:-1, :]
    result[:-1, :] |= mask[1:, :]
    result[:, 1:] |= mask[:, :-1]
    result[:, :-1] |= mask[:, 1:]
    return result


def frontier_mask(free, obstacles):
    return free & ~obstacles & _neighbor_any(~free & ~obstacles) & ~_neighbor_any(obstacles)


def bfs_distances(free, start):
    distance = np.full(free.shape, np.inf, dtype=np.float32)
    x, y = int(start[0]), int(start[1])
    if not (0 <= x < free.shape[0] and 0 <= y < free.shape[1]):
        return distance
    distance[x, y] = 0.
    queue = deque([(x, y)])
    while queue:
        x, y = queue.popleft()
        for nx, ny in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]:
            if 0 <= nx < free.shape[0] and 0 <= ny < free.shape[1] and free[nx, ny] and np.isinf(distance[nx, ny]):
                distance[nx, ny] = distance[x, y] + 1.
                queue.append((nx, ny))
    return distance


def cluster_frontiers(points, radius, min_size):
    if len(points) == 0:
        return []
    remaining = np.ones(len(points), dtype=bool)
    centers = []
    for index, seed in enumerate(points):
        if not remaining[index]:
            continue
        members = remaining & np.all(np.abs(points - seed) <= radius, axis=1)
        selected = points[members]
        remaining[members] = False
        if len(selected) >= min_size:
            distances = np.linalg.norm(selected[:, None, :] - selected[None, :, :], axis=2)
            centers.append(selected[np.argmin(distances.max(axis=1))])
    return centers


def disk_mask(shape, center, radius):
    x, y = np.ogrid[:shape[0], :shape[1]]
    return (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2
