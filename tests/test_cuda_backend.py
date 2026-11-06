"""Fatal CUDA failures must not become infinite failed collection attempts."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from helpers import write_fixture
from maexp.core.config import load_config
from maexp.runners.batch import run_batch


class CUDABackendFailureTests(unittest.TestCase):
    def test_runtime_backend_failure_is_recorded_and_stops_target_collection(self):
        from maexp.agents.cuda_raycast import CUDABackendError
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_fixture(tmp,visualize=False))
            config['runtime']['simulation_device'] = 'cuda'
            config['collection'] = {'map_names':['fixture'],'target_saved_episodes':1000}
            calls = []
            def fail(config,collection):
                calls.append(config)
                if len(calls)>1: raise AssertionError('CUDA failure retried')
                raise CUDABackendError('CUDA illegal memory access')
            with patch('maexp.agents.cuda_raycast.load_cuda_library'), self.assertRaises(CUDABackendError):
                run_batch(config,simulate=fail)
            self.assertEqual(len(calls),1)
            directory = next(Path(tmp,'results').glob('collect_*'))
            summary = json.loads((directory/'summary.json').read_text())
            self.assertEqual((summary['status'],summary['processed'],summary['failed']),('failed',1,1))
            self.assertIn('CUDA illegal memory access',summary['error'])
            self.assertEqual(json.loads((directory/'metadata.json').read_text())['status'],'failed')
            self.assertEqual(json.loads((directory/'episodes.jsonl').read_text())['status'],'failed')
