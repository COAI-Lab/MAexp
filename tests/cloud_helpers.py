import numpy as np

from maexp.core.observations import PointCloudObservation, readonly_copy, world_cloud


def cloud_batch(free_sets, obstacle_sets=None, dynamic_sets=None, positions=None, links=None, step=0, episode=0, collided=None):
    count = len(free_sets)
    obstacle_sets = obstacle_sets or [[] for _ in range(count)]
    dynamic_sets = dynamic_sets or [[] for _ in range(count)]
    positions = positions or [[1., 1., 0., 0.] for _ in range(count)]
    collided = collided or [False] * count
    frames = tuple(PointCloudObservation(
        index, 'world', step * .1, readonly_copy([positions[index][0] + .75, positions[index][1], 0.]),
        readonly_copy(positions[index]), world_cloud(free_sets[index]), world_cloud(obstacle_sets[index]),
        world_cloud(dynamic_sets[index]), collided[index],
    ) for index in range(count))
    return {'agents': frames, 'communication_mask': np.zeros((count, count), dtype=bool) if links is None else np.asarray(links, dtype=bool),
            'step': step, 'episode': episode, 'timestamp': step * .1}
