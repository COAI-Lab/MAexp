"""Read existing MAexp point-cloud maps without modifying the assets."""

from dataclasses import dataclass, field
import os
from pathlib import Path

import numpy as np


class MapError(ValueError):
    pass


def canonical_scene(scene):
    """Normalize legacy family names for scene identity comparisons."""
    return 'random' if scene == 'random3' else scene


def map_directory(root, scene, split=None):
    """Resolve a family and an explicit partition without crossing splits."""
    directory = Path(root) / scene
    if not directory.is_dir():
        alternatives = {'random': 'random3', 'random3': 'random',
                        'outdoor': 'outdoor_connected_2026'}
        alternative = alternatives.get(scene)
        if alternative is not None and (Path(root) / alternative).is_dir():
            directory = Path(root) / alternative
    if split is None:
        return directory
    partitions = {'seen': ('seen', 'train'), 'train': ('seen', 'train'),
                  'unseen': ('unseen', 'test'), 'test': ('unseen', 'test')}
    for candidate in partitions.get(split, (split,)):
        if (directory / candidate).is_dir():
            return directory / candidate
    return directory / split


def _triplet(directory, name):
    return tuple(directory / (name + '_' + part + '.npy')
                 for part in ('freespace', 'obstacles', 'boundary'))


def map_files(root, scene, name, split=None):
    """Find one complete triplet, retaining flat legacy map precedence."""
    files = _triplet(map_directory(root, scene, split), name)
    if split is not None or all(path.is_file() for path in files):
        return files
    matches = []
    for partition in ('seen', 'unseen'):
        candidate = _triplet(map_directory(root, scene, partition), name)
        if all(path.is_file() for path in candidate):
            matches.append(candidate)
    if len(matches) > 1:
        raise MapError('Ambiguous map {!r} across partitions: {}'.format(
            name, ', '.join(str(match[0].parent) for match in matches)))
    return matches[0] if matches else files


def _complete_map_names(directory):
    suffix = '_freespace.npy'
    try:
        with os.scandir(directory) as entries:
            files = {entry.name for entry in entries if entry.is_file()}
    except FileNotFoundError:
        return set()
    return {name[:-len(suffix)] for name in files if name.endswith(suffix)
            and all(name[:-len(suffix)] + '_' + part + '.npy' in files
                    for part in ('freespace', 'obstacles', 'boundary'))}


def available_map_names(root, scene, split=None):
    """List complete maps using the same split and ambiguity rules as loading."""
    names = _complete_map_names(map_directory(root, scene, split))
    if split is not None:
        return sorted(names)
    seen = _complete_map_names(map_directory(root, scene, 'seen'))
    unseen = _complete_map_names(map_directory(root, scene, 'unseen'))
    ambiguous = (seen & unseen) - names
    if ambiguous:
        raise MapError('Ambiguous maps across partitions: ' + ', '.join(sorted(ambiguous)))
    return sorted(names | seen | unseen)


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
    def load(cls, root, scene, name, resolution, split=None):
        files = map_files(root, scene, name, split)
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
        canonical_partition = files[0].parent.name in ('seen', 'unseen')
        placeholder = scene == 'indoor' and not canonical_partition and all(np.all(array[0] == 0) for array in arrays)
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
