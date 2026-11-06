from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import signal
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from helpers import write_fixture
from maexp.core.config import ConfigError, load_config
from maexp.runners.batch import run_batch
from maexp.runners.simulation import run_simulation


def rejected_and_failed(config, collection):
    seed = config['experiment']['seed']
    if seed == 4:
        raise ValueError('bad episode')
    if seed == 5:
        collection = dict(collection, settings=dict(collection['settings'],min_episode_coverage=1.))
    return run_simulation(config, collection=collection)


def dead_worker(config, collection):
    os._exit(17)


def broken_cuda(config, collection):
    from maexp.agents.cuda_raycast import CUDABackendError
    raise CUDABackendError('device lost')


def conflicting_metadata(config, collection):
    directory = run_simulation(config,collection=collection)
    if config['experiment']['seed']==5:
        path=Path(collection['batch_directory'])/'metadata.json'
        value=json.loads(path.read_text());value['maps']['fixture']['resolution']=2.
        path.write_text(json.dumps(value))
    return directory


def video_artifact(config, collection):
    directory=run_simulation(config,collection=collection)
    video=Path(collection['batch_directory'])/'visualizations'/directory.name/'exploration.mp4'
    video.parent.mkdir(parents=True,exist_ok=True);video.write_bytes(b'video artifact')
    collection['result']['summary']['video']=str(video)
    return directory


class ParallelCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = write_fixture(self.root,steps=4,visualize=False)
        self.values = yaml.safe_load(self.path.read_text())
        self.values['agents'].update(count=3,initial_states=[[5.,5.,0.,0.],[20.,20.,0.,0.],[20.,5.,0.,0.]])
        self.values['agents']['sensor'] = {'name':'raycast_2d','num_beams':36}
        self.values['policy'] = {'name':'voronoi'}
        self.values['local_planner'] = {'name':'dwa'}
        self.values['collection'] = {'sample_every_n_steps':2,'min_episode_coverage':0.,
                                     'min_return':-1.e6,'preview_samples':0,'episodes_per_map':4}

    def config(self, workers=None, target=None):
        values = deepcopy(self.values)
        if workers is not None:values['collection']['workers']=workers
        if target is not None:values['collection']['target_saved_episodes']=target
        self.path.write_text(yaml.safe_dump(values))
        return load_config(self.path)

    def test_worker_count_defaults_and_validation(self):
        self.assertEqual(self.config()['collection'].get('workers'),1)
        self.assertEqual(self.config(4)['collection']['workers'],4)
        for value in [0,-1,True,1.5,'4']:
            with self.subTest(value=value),self.assertRaises(ConfigError):self.config(value)

    def test_spawned_collection_matches_serial_samples_and_is_loadable(self):
        from maexp.data.taskexp import CollectionDataset
        serial = run_batch(self.config())
        parallel = run_batch(self.config(2))
        rows = [json.loads(line) for line in (parallel/'episodes.jsonl').read_text().splitlines()]
        self.assertEqual(sorted(r['seed'] for r in rows),[4,5,6,7])
        self.assertEqual(len({r['worker_pid'] for r in rows}),2)
        self.assertEqual(len(list(parallel.glob('maps/*/GT.npz'))),1)
        left,right = sorted(serial.glob('episodes/*/step_*.npz')),sorted(parallel.glob('episodes/*/step_*.npz'))
        self.assertGreater(len(left),0);self.assertEqual(len(left),len(right))
        for a,b in zip(left,right):
            self.assertEqual(a.relative_to(serial),b.relative_to(parallel))
            with np.load(a) as x,np.load(b) as y:
                for key in x.files:np.testing.assert_array_equal(x[key],y[key],err_msg=key)
        self.assertEqual(len(CollectionDataset([parallel])),len(right))
        self.assertFalse((parallel/'.workers').exists())
        self.assertFalse(multiprocessing.active_children())

    def test_target_smaller_than_workers_never_overshoots_and_saves_terminal_frame(self):
        self.values['visualization'].update(enabled=True,save_on_reset=False,save_every_n_steps=5)
        root = run_batch(self.config(4,target=1))
        summary = json.loads((root/'summary.json').read_text())
        self.assertEqual((summary['processed'],summary['saved_episodes'],summary['status']),(1,1,'completed'))
        self.assertEqual(len(list((root/'visualizations').rglob('*.png'))),1)
        self.assertEqual(len(list((root/'episodes').iterdir())),1)
        self.assertFalse(multiprocessing.active_children())

    def test_target_replaces_rejected_and_failed_attempts_without_duplicate_seeds(self):
        root = run_batch(self.config(3,target=2),simulate=rejected_and_failed)
        summary = json.loads((root/'summary.json').read_text())
        self.assertEqual((summary['processed'],summary['saved_episodes'],summary['failed']),(4,2,1))
        rows = [json.loads(line) for line in (root/'episodes.jsonl').read_text().splitlines()]
        self.assertEqual(sorted(r['seed'] for r in rows),[4,5,6,7])
        self.assertEqual(json.loads((root/'metadata.json').read_text())['saved_episode_count'],2)
        self.assertFalse(multiprocessing.active_children())

    def test_dead_worker_aborts_and_cleans_up_other_processes(self):
        with self.assertRaisesRegex(RuntimeError,'worker|Worker'):
            run_batch(self.config(2,target=2),simulate=dead_worker)
        root = next((self.root/'results').glob('collect_*'))
        self.assertEqual(json.loads((root/'summary.json').read_text())['status'],'failed')
        self.assertFalse(multiprocessing.active_children())

    def test_cuda_failure_aborts_instead_of_retrying(self):
        from maexp.agents.cuda_raycast import CUDABackendError
        with self.assertRaises(CUDABackendError):
            run_batch(self.config(2,target=10),simulate=broken_cuda)
        root = next((self.root/'results').glob('collect_*'))
        self.assertEqual(json.loads((root/'summary.json').read_text())['status'],'failed')
        self.assertFalse(multiprocessing.active_children())

    def test_conflicting_map_metadata_aborts_without_overwriting_ground_truth(self):
        with self.assertRaisesRegex(ValueError,'Map or grid changed'):
            run_batch(self.config(2),simulate=conflicting_metadata)
        root=next((self.root/'results').glob('collect_*'))
        self.assertEqual(json.loads((root/'summary.json').read_text())['status'],'failed')
        self.assertEqual(len(list(root.glob('maps/*/GT.npz'))),1)
        self.assertFalse(multiprocessing.active_children())

    def test_sigterm_stops_workers_and_marks_batch_stopped(self):
        self.values['environment']['max_steps']=200
        self.config(2,target=1000)
        process=subprocess.Popen([sys.executable,'-m','maexp','--config',str(self.path)],
                                 stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            deadline=time.monotonic()+15
            workers=[];root=None
            while time.monotonic()<deadline:
                roots=list((self.root/'results').glob('collect_*'))
                if roots:
                    root=roots[0]
                    metadata=root/'metadata.json'
                    workers=json.loads(metadata.read_text()).get('worker_pids',[]) if metadata.exists() else []
                    if workers:break
                if process.poll() is not None:self.fail('Collector exited before workers started')
                time.sleep(.05)
            self.assertEqual(len(workers),2)
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=15)
            self.assertEqual(json.loads((root/'summary.json').read_text())['status'],'stopped')
            for pid in workers:
                with self.assertRaises(ProcessLookupError):os.kill(pid,0)
            self.assertFalse((root/'.workers').exists())
        finally:
            if process.poll() is None:process.kill();process.wait()

    def test_signal_during_publication_finishes_episode_accounting_before_stopping(self):
        self.values['visualization'].update(enabled=True,save_on_reset=False,save_every_n_steps=5)
        rename=Path.rename
        sent=[]
        def interrupt_after_visual_move(source,destination):
            result=rename(source,destination)
            if 'visualizations' in source.parts and '.workers' not in Path(destination).parts and not sent:
                sent.append(True)
                os.kill(os.getpid(),signal.SIGTERM)
            return result
        with self.assertRaises(KeyboardInterrupt),patch.object(Path,'rename',interrupt_after_visual_move):
            run_batch(self.config(2,target=3))
        self.assertEqual(sent,[True])
        root=next((self.root/'results').glob('collect_*'))
        summary=json.loads((root/'summary.json').read_text())
        self.assertEqual((summary['status'],summary['processed'],summary['saved_episodes']),('stopped',1,1))
        rows=[json.loads(x) for x in (root/'episodes.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows),1)
        self.assertGreater(len(list(Path(rows[0]['run_dir']).glob('step_*.npz'))),0)
        self.assertEqual(len(list((root/'episodes').iterdir())),1)
        self.assertEqual(len(list((root/'visualizations').rglob('*.png'))),1)
        self.assertFalse(multiprocessing.active_children())

    def test_video_log_points_to_published_file(self):
        root=run_batch(self.config(2),simulate=video_artifact)
        for row in map(json.loads,(root/'episodes.jsonl').read_text().splitlines()):
            video=Path(row['summary']['video'])
            self.assertTrue(video.is_file(),str(video))
            self.assertNotIn('.workers',video.parts)


if __name__ == '__main__':unittest.main()
