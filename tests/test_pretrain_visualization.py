import json
from pathlib import Path
import tempfile
import unittest
import importlib.util

if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional PyTorch is not installed')

import numpy as np
import torch

from maexp.models.taskexp import patchify
from maexp.visualization.pretrain import unpatchify, local_points, select_records
from test_pretrain_data import fixture


class PretrainVisualizationTests(unittest.TestCase):
    def test_reconstruction_preserves_channels_and_xy_axes(self):
        images = torch.arange(3 * 128 * 128).reshape(1, 3, 128, 128).float()
        np.testing.assert_array_equal(unpatchify(patchify(images).numpy()), images.numpy())

    def test_labels_decode_with_xy_order_and_offset_sign(self):
        actual = local_points(np.array([0, 10, 63]), np.array([[0., 0.], [1., -1.], [0., 0.]]))
        np.testing.assert_allclose(actual, [[7.8125, 7.8125], [15.625, 46.875], [117.1875, 117.1875]])

    def test_preview_reads_completed_samples_from_running_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fixture(Path(tmp) / 'source')
            meta_path = root / 'metadata.json'
            meta = json.loads(meta_path.read_text())
            meta.update(status='running', collection={'target_saved_episodes': 100})
            meta_path.write_text(json.dumps(meta))
            with (root / 'episodes.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(index=1, map_name='town', status='running')) + '\n')
            pending = root / 'episodes/episode_000001_maptown/.pending'
            pending.mkdir(parents=True)
            (pending / 'step_000000.npz').write_bytes(b'not a completed sample')
            records, report = select_records([root], 2, 4)
            self.assertEqual(len(records), 2)
            self.assertEqual(len({r['path'] for r in records}), 2)
            self.assertTrue(all('episode_000000_' in r['path'] for r in records))
            self.assertEqual(report['selected_maps'], 1)


if __name__ == '__main__':
    unittest.main()
