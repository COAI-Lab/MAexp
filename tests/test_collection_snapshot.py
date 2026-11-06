import json
from pathlib import Path
import tempfile
import unittest
import importlib.util

if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional PyTorch is not installed')

from maexp.data.snapshot import snapshot_collections
from maexp.data.taskexp import CollectionDataset
from test_pretrain_data import fixture


class SnapshotTests(unittest.TestCase):
    def test_running_collection_snapshot_is_fixed_and_trainable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fixture(Path(tmp) / 'source')
            metadata = root / 'metadata.json'
            original = json.loads(metadata.read_text())
            original.update(status='running', collection={'target_saved_episodes': 100}, episode_count=2)
            metadata.write_text(json.dumps(original))
            with (root / 'episodes.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(index=1, map_name='town', status='running')) + '\n')
                stream.write('{"index": 2')
            pending = root / 'episodes/episode_000001_maptown/.pending'
            pending.mkdir(parents=True)
            (pending / 'step_000000.npz').write_bytes(b'incomplete')
            result = snapshot_collections([root], Path(tmp) / 'snapshot', workers=1)
            self.assertEqual(result['samples'], 2)
            self.assertEqual(result['saved_episodes'], 1)
            self.assertEqual(json.loads(metadata.read_text()), original)
            snap = Path(result['roots'][0]['snapshot'])
            self.assertTrue((snap/'episodes/episode_000000_maptown').is_symlink())
            self.assertEqual(len(CollectionDataset([snap])), 2)
            later = root / 'episodes/episode_000002_maptown'
            later.mkdir()
            (later / 'step_000000.npz').write_bytes(b'new publication')
            self.assertEqual(len(CollectionDataset([snap])), 2)


if __name__ == '__main__':
    unittest.main()
