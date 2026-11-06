import json
from pathlib import Path
import tempfile
import unittest
import importlib.util
if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("optional PyTorch is not installed")

import numpy as np
import yaml

from maexp.data.taskexp import CollectionDataset, split_by_map


def fixture(root, name='town', shift=0.):
    root = Path(root)
    episode = root / 'episodes' / ('episode_000000_map' + name)
    episode.mkdir(parents=True, exist_ok=True)
    gt_dir = root / 'maps' / name
    gt_dir.mkdir(parents=True, exist_ok=True)
    truth = np.ones((127, 127), np.uint8)
    truth[10:20, 10:20] = 0
    truth[20] = 2
    np.savez_compressed(gt_dir / 'GT.npz', GT=truth, origin=[-1., -1.], resolution=1.)
    meta = dict(schema_version=2, scene='maze', map_name=name, map_sha256={'map': name},
                origin=[-1., -1.], shape=[127, 127], resolution=1., map_bounds=[0.,125.,0.,125.],
                ground_truth='maps/' + name + '/GT.npz', sharing='none')
    (root / 'metadata.json').write_text(json.dumps(dict(scene='maze', dataset={'schema_version':2}, maps={name:meta})))
    (root / 'config.resolved.yaml').write_text(yaml.safe_dump({'agents': {'length':1.5,'width':1.,'wheelbase':1.,'max_speed':8.,'geometry_resolution':5}}))
    row = dict(index=0, map_name=name, seed=4, initial_states=[[30.,30.,0.,0.]]*3)
    (root / 'episodes.jsonl').write_text(json.dumps(row)+'\n')
    inputs = np.zeros((3,3,127,127), np.uint8)
    inputs[0,0,20:40,20:40] = 1
    inputs[1,0,40:60,40:60] = 1
    states = np.array([[30.,30.,0.,0.],[50.,50.,0.,0.],[70.,70.,0.,0.]], np.float32)
    for step in (0,20):
        np.savez_compressed(episode / ('step_%06d.npz'%step), schema_version=2, map_name=name,
            input=inputs, states=states, communication_mask=np.eye(3,dtype=bool),
            goals=states[:,:2]+5+shift, goal_valid=[True]*3, training_mask=[True,False,True],
            collided=[False]*3, step=step)
    return root


class DataTests(unittest.TestCase):
    def test_snapshot_can_reference_immutable_completed_episode_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = fixture(Path(tmp) / 'source')
            snapshot = Path(tmp) / 'snapshot'
            (snapshot / 'episodes').mkdir(parents=True)
            for name in ('metadata.json', 'config.resolved.yaml', 'episodes.jsonl'):
                (snapshot / name).write_bytes((source / name).read_bytes())
            (snapshot / 'maps').symlink_to(source / 'maps', target_is_directory=True)
            for episode in (source / 'episodes').iterdir():
                (snapshot / 'episodes' / episode.name).symlink_to(episode, target_is_directory=True)
            dataset = CollectionDataset([snapshot])
            self.assertEqual(len(dataset), 2)
            np.testing.assert_array_equal(dataset[0]['training_mask'], [True, False, True])

    def test_completed_target_batch_skips_failed_attempts_and_partial_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fixture(Path(tmp)/'target')
            path = root/'metadata.json'
            meta = json.loads(path.read_text())
            meta.update(collection={'target_saved_episodes': 1}, episode_count=2,
                        status='completed', saved_episode_count=1)
            path.write_text(json.dumps(meta))
            with (root/'episodes.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(index=1,map_name='town',seed=5,initial_states=[],status='failed'))+'\n')
            failed = root/'episodes/episode_000001_maptown'
            (failed/'.pending').mkdir(parents=True)
            (failed/'step_000000.npz').write_bytes(b'incomplete')
            (failed/'.pending/step_000020.npz').write_bytes(b'incomplete')
            ds = CollectionDataset([root])
            self.assertEqual(len(ds), 2)
            self.assertTrue(all('episode_000000_' in r['path'] for r in ds.records))
            meta['status'] = 'running';path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                CollectionDataset([root])

    def test_compact_sample_preview_and_training_match_full_sample(self):
        from maexp.visualization.collection import render_sample
        with tempfile.TemporaryDirectory() as tmp:
            root = fixture(Path(tmp)/'compact')
            dataset = CollectionDataset([root])
            compact = dataset[0]
            path = Path(dataset.records[0]['path'])
            preview = render_sample(path, Path(tmp)/'compact.png')
            self.assertGreater(preview.stat().st_size, 0)
            with np.load(path) as archive:
                full = {key: archive[key] for key in archive.files}
            full.update(dynamic=np.zeros((3,127,127), bool), next_step=20,
                        reward=np.ones(3), Return=np.ones(3)*2, next_state=full['states'])
            np.savez_compressed(path, **full)
            for key, value in dataset[0].items():
                np.testing.assert_array_equal(value, compact[key], err_msg=key)
            self.assertGreater(render_sample(path, Path(tmp)/'full.png').stat().st_size, 0)

    def test_multiple_roots_deduplicate_and_split_by_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = [fixture(Path(tmp)/'a'), fixture(Path(tmp)/'b'), fixture(Path(tmp)/'c','elsewhere')]
            ds = CollectionDataset(roots, fit_map=False)
            self.assertEqual(len(ds),4)
            self.assertEqual(ds.report['duplicates'],2)
            train,val = split_by_map(ds, .5,4)
            self.assertFalse({ds.records[i]['group'] for i in train} & {ds.records[i]['group'] for i in val})
            item=ds[0]
            self.assertEqual(item['images'].shape,(3,3,128,128))
            self.assertFalse(np.array_equal(item['images'][0], item['images'][1]))
            self.assertFalse(item['neighbor_valid'].any())
            self.assertEqual(item['gt_mask'].shape,item['gt'].shape)
            self.assertTrue((~item['gt_mask'][:,0].astype(bool)).any())
            np.testing.assert_array_equal(item['training_mask'],[True,False,True])
            self.assertTrue(np.isfinite(item['images']).all())

    def test_conflicting_replay_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'Conflicting'):
                CollectionDataset([fixture(Path(tmp)/'a'),fixture(Path(tmp)/'b',shift=1.)])

    def test_resolution_metadata_must_match_saved_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fixture(Path(tmp)/'a')
            path=root/'metadata.json'
            meta=json.loads(path.read_text());meta['maps']['town']['resolution']=2.
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'resolution'):
                CollectionDataset([root])

    def test_mixed_sources_require_fit_and_split_each_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots=[]
            for scene in ('maze','outdoor'):
                for index in range(2):
                    root=fixture(Path(tmp)/(scene+str(index)),str(index))
                    path=root/'metadata.json';meta=json.loads(path.read_text())
                    meta['scene']=scene
                    path.write_text(json.dumps(meta));roots.append(root)
            with self.assertRaisesRegex(ValueError,'Mixed scenes'):
                CollectionDataset(roots,fit_map=False)
            ds=CollectionDataset(roots)
            train,val=split_by_map(ds,.2,4)
            self.assertEqual({ds.records[i]['scene'] for i in train},{'maze','outdoor'})
            self.assertEqual({ds.records[i]['scene'] for i in val},{'maze','outdoor'})

    def test_single_map_cannot_leak_into_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds=CollectionDataset([fixture(Path(tmp)/'a')])
            with self.assertRaisesRegex(ValueError,'two maps'):
                split_by_map(ds,.2,4)

if __name__=='__main__': unittest.main()
