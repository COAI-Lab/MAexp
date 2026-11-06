"""Read existing MAexp point-cloud maps without modifying the assets."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class MapError(ValueError):
    pass


@dataclass(frozen=True)
class PointCloudMap:
    name: str
    freespace: np.ndarray
    obstacles: np.ndarray
    boundary: np.ndarray
    resolution: float
    bounds: tuple
    files: tuple
    normalization: dict = field(default_factory=dict)

    @classmethod
    def load(cls, root, scene, name, resolution):
        files = tuple(Path(root) / scene / (name + "_" + part + ".npy") for part in ["freespace", "obstacles", "boundary"])
        arrays = []
        for path in files:
            try:
                array = np.load(path, allow_pickle=False)
            except (OSError, ValueError) as error:
                raise MapError("Cannot read map {}: {}".format(path, error)) from error
            if array.ndim != 2 or array.shape[1] not in (2, 3) or len(array) == 0 or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
                raise MapError("Map points must be a nonempty finite (N, 2/3) array: " + str(path))
            if array.shape[1] == 3 and not np.allclose(array[:, 2], 0):
                raise MapError("Only planar maps (z=0) are supported: " + str(path))
            planar = np.asarray(array[:, :2], dtype=np.float32)
            if not np.isfinite(planar).all():
                raise MapError("Map coordinates exceed float32 range: " + str(path))
            planar.setflags(write=False)
            arrays.append(planar)
        normalization = {}
        # The legacy Indoor generator prepends one zero row to all three arrays.
        # A subsequent origin point is real geometry and must remain intact.
        placeholder = scene == 'indoor' and all(np.all(array[0] == 0) for array in arrays)
        if scene in ('indoor', 'outdoor'):
            cleaned = []
            for part, array in zip(('freespace', 'obstacles', 'boundary'), arrays):
                points = array[1:] if placeholder else array
                _, indices = np.unique(points, axis=0, return_index=True)
                points = points[np.sort(indices)]
                if not len(points):
                    raise MapError('Map is empty after normalization: ' + part)
                points.setflags(write=False)
                cleaned.append(points)
                normalization[part + '_removed'] = len(array) - len(points)
            arrays = cleaned
        normalization['indoor_leading_placeholder_removed'] = placeholder
        extent = np.concatenate(arrays)
        lower = extent.min(axis=0) - resolution / 2
        upper = extent.max(axis=0) + resolution / 2
        return cls(name, *arrays, resolution, (float(lower[0]), float(upper[0]), float(lower[1]), float(upper[1])), files, normalization)
