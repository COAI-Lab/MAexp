import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('optional PyTorch is not installed')

import yaml
from test_pretrain_data import fixture


@unittest.skipUnless(os.environ.get('MAEXP_TEST_DISTRIBUTED')=='1',
                     'distributed smoke test requires local TCP sockets')
class DistributedStartupTests(unittest.TestCase):
    def test_rank_load_skew_does_not_start_process_group_timeout(self):
        from maexp.core.config import load_config
        from maexp.pretrain.index import prepare_dataset
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=fixture(root/'data');config=root/'train.yaml'
            config.write_text(yaml.safe_dump(dict(
                experiment=dict(mode='pretrain',seed=4,output_dir=str(root/'run')),
                data=dict(roots=[str(data)],fit_map=False,validation_fraction=0.),
                pretrain=dict(device='cpu',epochs=1,batch_size=1,workers=0,index_workers=1,
                              decoder_depth=1,amp=False,warmup_epochs=0.,distributed_timeout_seconds=3))))
            prepare_dataset(load_config(config))
            driver=root/'slow_rank.py'
            driver.write_text('''import sys,time,os
from maexp.core.config import load_config
import maexp.pretrain.taskexp as training
original=training.prepare_dataset
def slow(*args,**kwargs):
    value=original(*args,**kwargs)
    if os.environ['RANK']=='1':time.sleep(5)
    return value
training.prepare_dataset=slow
training.run_pretrain(load_config(sys.argv[1]))
''')
            env=os.environ.copy();env.pop('MAEXP_INDEX_SESSION',None)
            env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                       PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src'))
            result=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',
                                   '--nnodes=1','--nproc_per_node=2',str(driver),str(config)],
                                  capture_output=True,text=True,timeout=120,env=env)
            self.assertEqual(result.returncode,0,result.stdout[-4000:]+result.stderr[-4000:])
            self.assertEqual(json.loads((root/'run/summary.json').read_text())['completed_epochs'],1)

    def test_slow_index_is_prepared_before_distributed_timeout_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=fixture(root/'data')
            config=root/'train.yaml'
            config.write_text(yaml.safe_dump(dict(
                experiment=dict(mode='pretrain',seed=4,output_dir=str(root/'run')),
                data=dict(roots=[str(data)],fit_map=False,validation_fraction=0.),
                pretrain=dict(device='cpu',epochs=1,batch_size=1,workers=0,index_workers=1,
                              decoder_depth=1,amp=False,warmup_epochs=0.,distributed_timeout_seconds=3))))
            driver=root/'slow_index.py'
            driver.write_text('''import sys,time
from maexp.data.taskexp import CollectionDataset
from maexp.core.config import load_config
from maexp.pretrain.taskexp import run_pretrain
original=CollectionDataset.__init__
def slow(self,*args,**kwargs):
    time.sleep(5)  # Longer than the process-group timeout.
    return original(self,*args,**kwargs)
CollectionDataset.__init__=slow
run_pretrain(load_config(sys.argv[1]))
''')
            env=os.environ.copy()
            env.pop('MAEXP_INDEX_SESSION',None)
            env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                       PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src'))
            result=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',
                                   '--nnodes=1','--nproc_per_node=2',str(driver),str(config)],
                                  capture_output=True,text=True,timeout=120,env=env)
            self.assertEqual(result.returncode,0,result.stdout[-4000:]+result.stderr[-4000:])
            self.assertEqual(result.stdout.count('"event": "index_build_started"'),1)
            summary=json.loads((root/'run/summary.json').read_text())
            self.assertEqual(summary['completed_epochs'],1)
            self.assertEqual(summary['world_size'],2)
            self.assertTrue((root/'run/last.pt').is_file())


if __name__=='__main__':unittest.main()
