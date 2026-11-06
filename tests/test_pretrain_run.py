import json
from pathlib import Path
import tempfile
import unittest
import importlib.util
if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("optional PyTorch is not installed")
import torch
import yaml
from test_pretrain_data import fixture
from maexp.core.config import load_config
from maexp.pretrain.taskexp import run_pretrain
from maexp.models.checkpoint import load_tensor_file

class RunTests(unittest.TestCase):
    def test_ten_epoch_archive_is_retained_and_resumable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=fixture(root/'data')
            values=dict(schema_version=1,experiment=dict(mode='pretrain',seed=4,output_dir=str(root/'run')),
                data=dict(roots=[str(data)],fit_map=False,validation_fraction=0.),
                pretrain=dict(device='cpu',epochs=21,batch_size=1,accumulation_steps=3,workers=0,
                              decoder_depth=1,amp=False,warmup_epochs=0.,learning_rate=.0001))
            path=root/'train.yaml';path.write_text(yaml.safe_dump(values))
            run_pretrain(load_config(path),stop_after_epoch=9)
            self.assertEqual(list((root/'run').glob('checkpoint_epoch_*.pt')),[])
            values['pretrain']['resume']=str(root/'run'/'last.pt')
            path.write_text(yaml.safe_dump(values));run_pretrain(load_config(path),stop_after_epoch=10)
            archive=root/'run'/'checkpoint_epoch_0010.pt'
            self.assertTrue(archive.is_file())
            original=archive.read_bytes()
            saved=load_tensor_file(archive)
            self.assertEqual(saved['next_epoch'],10)
            self.assertEqual(saved['global_step'],10)
            for key in ('model','optimizer','scaler','rng_states','contract','data_fingerprint'):
                self.assertIn(key,saved)
            run_pretrain(load_config(path))
            self.assertEqual(archive.read_bytes(),original)
            self.assertEqual(sorted(p.name for p in (root/'run').glob('checkpoint_epoch_*.pt')),
                             ['checkpoint_epoch_0010.pt','checkpoint_epoch_0020.pt'])
            expected=load_tensor_file(root/'run'/'last.pt')
            self.assertEqual(expected['next_epoch'],21)
            archive=root/'run'/'checkpoint_epoch_0020.pt'
            self.assertEqual(load_tensor_file(archive)['next_epoch'],20)
            values['experiment']['output_dir']=str(root/'resumed')
            values['pretrain'].update(resume=str(archive),save_every_n_epochs=0)
            path.write_text(yaml.safe_dump(values));run_pretrain(load_config(path))
            actual=load_tensor_file(root/'resumed'/'last.pt')
            self.assertEqual(actual['global_step'],expected['global_step'])
            for key in expected['model']:
                torch.testing.assert_close(actual['model'][key],expected['model'][key],rtol=0,atol=0)

    def test_checkpoint_interval_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=fixture(root/'data');path=root/'train.yaml'
            values=dict(experiment=dict(mode='pretrain',output_dir=str(root/'run')),
                        data=dict(roots=[str(data)]),pretrain={})
            for value in (0,1,10):
                values['pretrain']['save_every_n_epochs']=value
                path.write_text(yaml.safe_dump(values))
                self.assertEqual(load_config(path)['pretrain']['save_every_n_epochs'],value)
            for value in (-1,True,1.5,'10'):
                values['pretrain']['save_every_n_epochs']=value
                path.write_text(yaml.safe_dump(values))
                with self.assertRaises(ValueError):load_config(path)

    def test_train_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=fixture(root/'data')
            values=dict(schema_version=1,experiment=dict(mode='pretrain',seed=4,output_dir=str(root/'run')),
                data=dict(roots=[str(data)],fit_map=False,validation_fraction=0.),
                pretrain=dict(device='cpu',epochs=2,batch_size=1,accumulation_steps=3,workers=0,
                              decoder_depth=1,amp=False,warmup_epochs=0.,learning_rate=.0001))
            path=root/'train.yaml';path.write_text(yaml.safe_dump(values))
            config=load_config(path)
            run_pretrain(config,stop_after_epoch=1)
            checkpoint=load_tensor_file(root/'run'/'last.pt')
            self.assertEqual(checkpoint['next_epoch'],1)
            self.assertEqual(checkpoint['global_step'],1)  # trailing accumulation window
            values['pretrain']['resume']=str(root/'run'/'last.pt')
            path.write_text(yaml.safe_dump(values));run_pretrain(load_config(path))
            resumed=load_tensor_file(root/'run'/'last.pt')
            values['experiment']['output_dir']=str(root/'full')
            del values['pretrain']['resume']
            path.write_text(yaml.safe_dump(values));run_pretrain(load_config(path))
            full=load_tensor_file(root/'full'/'last.pt')
            for key in full['model']:
                torch.testing.assert_close(full['model'][key],resumed['model'][key],rtol=0,atol=0)
            self.assertEqual(resumed['global_step'],2)
            self.assertTrue((root/'run'/'actor.pt').is_file())
            self.assertEqual(json.loads((root/'run'/'summary.json').read_text())['completed_epochs'],2)

if __name__=='__main__':unittest.main()
