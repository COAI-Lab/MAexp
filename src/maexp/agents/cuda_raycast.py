"""Optional CUDA environment geometry; public observations remain NumPy arrays."""
import ctypes
import functools
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from maexp.agents.sensors import LidarReading, RaycastLidar


class CUDABackendError(RuntimeError):
    """A device/toolchain failure that another episode cannot safely recover."""


def _cuda_operation(function):
    @functools.wraps(function)
    def run(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except CUDABackendError:
            raise
        except RuntimeError as error:
            raise CUDABackendError(str(error)) from error
    return run


@functools.lru_cache(maxsize=1)
@_cuda_operation
def load_cuda_library():
    try:
        import torch
    except ImportError as error:
        raise RuntimeError('CUDA environment requires a CUDA-enabled PyTorch installation') from error
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA environment requested but no CUDA device is available')
    compiler = shutil.which('nvcc')
    if compiler is None:
        raise RuntimeError('CUDA raycast requires nvcc from the CUDA toolkit on PATH')
    source = Path(__file__).with_suffix('.cu')
    capability = torch.cuda.get_device_capability()
    architecture = 'sm_{}{}'.format(*capability)
    version = subprocess.check_output([compiler, '--version'])
    identity = hashlib.sha256(source.read_bytes()+architecture.encode()+version).hexdigest()[:20]
    directory = Path(tempfile.gettempdir())/'maexp-cuda-raycast'/identity
    directory.mkdir(parents=True, exist_ok=True)
    library_path = directory/'raycast.so'
    # Concurrent collectors may share the build cache; never load a partial library.
    import fcntl
    with (directory/'build.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library_path.exists():
            temporary = directory/'raycast.tmp.so'
            command = [compiler, '-shared', '-Xcompiler', '-fPIC', '-O3', '--fmad=false',
                       '-arch='+architecture, str(source), '-o', str(temporary)]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError('CUDA raycast compilation failed: '+result.stderr[-4000:])
            temporary.replace(library_path)
    library = ctypes.CDLL(str(library_path))
    pointer, integer, double = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    library.maexp_raycast.argtypes = [pointer]*15+[integer]*8+[double]*4+[pointer]
    library.maexp_raycast.restype = integer
    library.maexp_collisions.argtypes = [pointer]*4+[integer]*4+[double,pointer]
    library.maexp_collisions.restype = integer
    library.maexp_cuda_error.argtypes = [integer]
    library.maexp_cuda_error.restype = ctypes.c_char_p
    return torch, library


class CUDARaycastLidar(RaycastLidar):
    """Same first-hit grid/range rules as RaycastLidar, batched over agents."""
    @_cuda_operation
    def __init__(self, map_data, sensing_range, num_beams, free_space='map_points'):
        super().__init__(map_data, sensing_range, num_beams, free_space)
        self.torch, self.library = load_cuda_library()
        torch = self.torch
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.device_name = torch.cuda.get_device_name(self.device)
        self._occupied = self._tensor(self.occupied, torch.uint8)
        self._directions = self._tensor(self.directions)
        self._free = self._tensor(map_data.freespace)
        self._boundary = self._tensor(map_data.boundary)
        self._free_ids = self._tensor(self.free_ids, torch.int64)
        self._boundary_ids = self._tensor(self.boundary_ids, torch.int64)
        self._cell_centers = self._tensor(self.cell_centers)
        self._bounds = self._tensor(map_data.bounds)

    def _tensor(self, values, dtype=None):
        # Native kernels use packed row-major pointers, including for NumPy views.
        return self.torch.tensor(np.asarray(values), dtype=dtype or self.torch.float64, device=self.device).contiguous()

    def _check(self, code):
        if code:
            raise RuntimeError('CUDA environment kernel failed: '+self.library.maexp_cuda_error(code).decode())

    @_cuda_operation
    def _observe(self, centers, bodies, excluded):
        centers = np.asarray(centers, dtype=np.float64)
        if centers.ndim != 2 or centers.shape[1] != 2 or not np.isfinite(centers).all():
            raise ValueError('Raycast sensor position must contain two finite world coordinates')
        polygons = np.asarray([body.footprint for body in bodies], dtype=np.float64)
        if not len(bodies): polygons = np.empty((0,4,2), dtype=np.float64)
        if polygons.shape != (len(bodies),4,2) or not np.isfinite(polygons).all():
            raise ValueError('CUDA raycast requires finite four-corner vehicle footprints')
        torch = self.torch
        agents, beams, cells = len(centers), len(self.directions), self.occupied.size
        if agents == 0: return []
        nf, nb = len(self.map.freespace), len(self.map.boundary)
        ray_cells = self.free_space == 'ray_cells'
        positions, footprints = self._tensor(centers), self._tensor(polygons)
        excludes = self._tensor(excluded, torch.int64)
        reach = torch.empty((agents,cells), dtype=torch.float64, device=self.device)
        seen = torch.empty((agents,cells), dtype=torch.int32, device=self.device)
        dynamic = torch.empty((agents,beams), dtype=torch.uint8, device=self.device)
        hits = torch.empty((agents,beams,2), dtype=torch.float32, device=self.device)
        masks = torch.empty((agents,nf+nb+(2*cells if ray_cells else 0)), dtype=torch.uint8, device=self.device)
        tensors = [self._occupied,self._directions,positions,footprints,excludes,
                   self._free,self._free_ids,self._boundary,self._boundary_ids,self._cell_centers,
                   reach,seen,dynamic,hits,masks]
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self._check(self.library.maexp_raycast(
            *[tensor.data_ptr() for tensor in tensors], agents,beams,len(bodies),int(self.shape[0]),int(self.shape[1]),nf,nb,int(ray_cells),
            float(self.origin[0]),float(self.origin[1]),self.resolution,self.range,stream))
        masks = masks.cpu().numpy().astype(bool)
        dynamic, hits = dynamic.cpu().numpy().astype(bool), hits.cpu().numpy()
        result = []
        for agent in range(agents):
            row = masks[agent]
            result.append(LidarReading(row[:nf], row[nf:nf+nb], np.unique(hits[agent,dynamic[agent]],axis=0),
                                       self.cell_centers[row[nf+nb:nf+nb+cells]].copy() if ray_cells else None,
                                       self.cell_centers[row[nf+nb+cells:]].copy() if ray_cells else None))
        return result

    def observe(self, center, dynamic_bodies=()):
        center = np.asarray(center, dtype=np.float64)
        if center.shape != (2,):
            raise ValueError('Raycast sensor position must contain two finite world coordinates')
        return self._observe(center[None,:], dynamic_bodies, [-1])[0]

    def observe_batch(self, centers, bodies):
        if len(centers) != len(bodies):
            raise ValueError('Each sensor center requires its own vehicle body')
        return self._observe(centers, bodies, np.arange(len(centers)))

    @_cuda_operation
    def collision_flags(self, bodies, threshold, use_body):
        torch = self.torch
        points = np.asarray(bodies, dtype=np.float64)
        if len(points) == 0: return np.empty(0, dtype=bool)
        # NumPy 2 compares float32 distance scalars using a float32 threshold;
        # NumPy 1 may promote that comparison. Preserve the installed CPU rule.
        if not use_body:
            threshold = float(np.asarray(threshold, dtype=np.result_type(np.float32(0), threshold)))
        tensor = self._tensor(points)
        flags = torch.empty(len(points), dtype=torch.int32, device=self.device)
        self._check(self.library.maexp_collisions(
            tensor.data_ptr(),self._boundary.data_ptr(),self._bounds.data_ptr(),flags.data_ptr(),
            len(points),points.shape[1],len(self.map.boundary),int(use_body),float(threshold),
            torch.cuda.current_stream(self.device).cuda_stream))
        return flags.cpu().numpy().astype(bool)
