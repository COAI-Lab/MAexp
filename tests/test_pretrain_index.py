import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional PyTorch is not installed')

import numpy as np
import yaml
from test_pretrain_data import fixture
from maexp.core.config import load_config
from maexp.data.taskexp import CollectionDataset, split_by_map
from maexp.pretrain.index import prepare_dataset


def configuration(root):
    data=fixture(root/'data')
    path=root/'train.yaml'
    path.write_text(yaml.safe_dump(dict(experiment=dict(mode='pretrain',output_dir=str(root/'run')),
        data=dict(roots=[str(data)],fit_map=False,validation_fraction=0.),
        pretrain=dict(device='cpu',workers=0,index_workers=2))))
    return load_config(path),data


class IndexTests(unittest.TestCase):
    def test_cached_index_preserves_records_fingerprint_and_training_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,root=configuration(Path(tmp))
            expected=CollectionDataset([root],fit_map=False)
            actual,path=prepare_dataset(config)
            self.assertTrue(path.is_file())
            self.assertFalse(Path(config['experiment']['output_dir']).exists())
            self.assertEqual(actual.records,expected.records)
            self.assertEqual(actual.fingerprint,expected.fingerprint)
            self.assertEqual(split_by_map(actual,0,4),split_by_map(expected,0,4))
            with patch.object(CollectionDataset,'__init__',side_effect=AssertionError('Reindexed unchanged data')):
                cached,_=prepare_dataset(config)
            self.assertEqual(cached.fingerprint,expected.fingerprint)
            for key,value in expected[0].items():
                np.testing.assert_array_equal(cached[0][key],value)

    def test_modified_npz_and_gt_invalidate_cached_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,root=configuration(Path(tmp));first,_=prepare_dataset(config)
            p=Path(first.records[0]['path'])
            with np.load(p) as z:values={k:z[k] for k in z.files}
            values['goals']+=1
            np.savez_compressed(p,**values)
            second,_=prepare_dataset(config)
            self.assertNotEqual(first.fingerprint,second.fingerprint)
            p=root/'maps/town/GT.npz'
            with np.load(p) as z:values={k:z[k] for k in z.files}
            values['GT'][0,0]=2;np.savez_compressed(p,**values)
            third,_=prepare_dataset(config)
            self.assertNotEqual(second.fingerprint,third.fingerprint)

    def test_membership_and_configuration_changes_are_not_hidden_by_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,root=configuration(Path(tmp));first,_=prepare_dataset(config)
            p=Path(first.records[0]['path']);p.unlink()
            second,_=prepare_dataset(config);self.assertEqual(len(second),1)
            p=root/'config.resolved.yaml';values=yaml.safe_load(p.read_text())
            values['agents']['max_speed']=7;p.write_text(yaml.safe_dump(values))
            third,_=prepare_dataset(config)
            self.assertNotEqual(second.fingerprint,third.fingerprint)
            p=root/'metadata.json';meta=json.loads(p.read_text());meta['maps']['town']['resolution']=2
            p.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'resolution'):prepare_dataset(config)

    def test_corrupt_cache_rebuilds_and_corrupt_source_still_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,root=configuration(Path(tmp));first,path=prepare_dataset(config)
            path.write_bytes(b'broken cache')
            rebuilt,_=prepare_dataset(config);self.assertEqual(first.fingerprint,rebuilt.fingerprint)
            Path(first.records[0]['path']).write_bytes(b'broken npz')
            with self.assertRaises(Exception):prepare_dataset(config)

    def test_parallel_and_serial_duplicate_handling_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);roots=[fixture(root/'a'),fixture(root/'b'),fixture(root/'c','other')]
            expected=CollectionDataset(roots)
            actual=CollectionDataset(roots,index_workers=2)
            self.assertEqual(actual.report,expected.report)
            self.assertEqual(actual.records,expected.records)
            with self.assertRaisesRegex(ValueError,'Conflicting'):
                CollectionDataset([roots[0],fixture(root/'d',shift=2)],index_workers=2)

    def test_launch_session_reuses_validation_but_new_launch_checks_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,root=configuration(Path(tmp));first,_=prepare_dataset(config,session='launch-one')
            with patch('maexp.pretrain.index.source_inventory',side_effect=AssertionError('Repeated rank scan')):
                cached,_=prepare_dataset(config,session='launch-one')
                self.assertEqual(cached.fingerprint,first.fingerprint)
            Path(first.records[0]['path']).unlink()
            changed,_=prepare_dataset(config,session='launch-two')
            self.assertEqual(len(changed),1)

    def test_legacy_metadata_and_external_truth_invalidate_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,root=configuration(Path(tmp))
            metadata=json.loads((root/'metadata.json').read_text())['maps']['town']
            truth=Path(tmp)/'external_GT.npz'
            truth.write_bytes((root/'maps/town/GT.npz').read_bytes())
            metadata['ground_truth']=str(truth)
            legacy=root/'episodes/metadata.json';legacy.write_text(json.dumps(metadata))
            first,_=prepare_dataset(config)
            with np.load(truth) as z:values={k:z[k] for k in z.files}
            values['GT'][0,0]=2;np.savez_compressed(truth,**values)
            second,_=prepare_dataset(config)
            self.assertNotEqual(first.fingerprint,second.fingerprint)
            metadata['resolution']=2;legacy.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError,'resolution'):prepare_dataset(config)

    def test_cache_must_stay_outside_training_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,_=configuration(Path(tmp))
            output=Path(config['experiment']['output_dir'])
            config['pretrain']['index_cache']=str(output/'index.json')
            with self.assertRaisesRegex(ValueError,'outside'):prepare_dataset(config)
            self.assertFalse(output.exists())


if __name__=='__main__':unittest.main()
