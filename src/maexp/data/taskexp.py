"""Offline TaskExp samples from multiple native collection batches and scenes.

Only individual-history schema 2 is accepted. Deduplication is by trajectory
identity and step, with conflicting replays rejected instead of silently lost.
"""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import yaml
from torch.utils.data import Dataset

from maexp.agents.vehicle import Vehicle, VehicleSpec
from maexp.data.collection import load_sample, load_sample_metadata
from maexp.policies.preprocessors.pointcloud_grid import GridMap, GridPolicyInput
from maexp.policies.preprocessors.vit_crossatt import ViTCrossAttPreprocessor


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def arrays_digest(values):
    h=hashlib.sha256()
    for key in sorted(set(values)-{'map_name','schema_version'}):
        array=np.ascontiguousarray(values[key])
        h.update(key.encode()); h.update(str(array.dtype).encode()); h.update(str(array.shape).encode()); h.update(array.tobytes())
    return h.hexdigest()


class CollectionDataset(Dataset):
    def __init__(self, roots, fit_map=True, index_workers=0, progress=None, paths_by_root=None):
        if not isinstance(roots,(list,tuple)) or not roots:
            raise ValueError('data.roots must be a nonempty list of collection batch directories')
        self.fit_map=fit_map
        self.records=[]
        self.report={'roots':[], 'duplicates':0}
        seen={}
        scenes=set()
        for root in roots:
            root=Path(root).expanduser().resolve()
            meta=json.loads((root/'metadata.json').read_text())
            scenes.add(meta['scene'])
            config=yaml.safe_load((root/'config.resolved.yaml').read_text())
            vehicle={key:config['agents'][key] for key in VehicleSpec.__dataclass_fields__}
            episodes={int(row['index']):row for row in map(json.loads,(root/'episodes.jsonl').read_text().splitlines())}
            target=meta.get('collection',{}).get('target_saved_episodes')
            if (len(episodes)!=meta.get('episode_count',len(episodes))
                    or (target is None and any(row.get('status','completed')!='completed' for row in episodes.values()))
                    or (target is not None and (meta.get('status')!='completed' or meta.get('saved_episode_count',0)<target))):
                raise ValueError('Collection batch is incomplete or contains failed episodes: '+str(root))
            # A fixed collection snapshot may link immutable episode directories.
            # Start each recursive walk at the episode so pathlib follows that
            # explicit link without following arbitrary links inside an episode.
            paths=(paths_by_root[str(root)] if paths_by_root is not None else
                   sorted(path for episode in (root/'episodes').iterdir() if episode.is_dir()
                          for path in episode.rglob('step_*.npz')))
            if not paths: raise ValueError('No collection samples in '+str(root))
            # Compact batches share immutable metadata and GT across all samples
            # of a map. Preserve the legacy per-run metadata path as a fallback.
            compact={}
            if not (root/'episodes/metadata.json').exists():
                for name,details in meta.get('maps',{}).items():
                    metadata=dict(meta.get('dataset',{}),**details)
                    if 'ground_truth' not in metadata:continue
                    metadata['ground_truth']=str(root/metadata['ground_truth'])
                    if 'map_sha256' not in metadata:
                        historical=json.loads((root/'maps'/name/'metadata.json').read_text())
                        metadata['map_sha256']=historical['map_sha256']
                    with np.load(metadata['ground_truth'],allow_pickle=False) as archive:
                        truth={key:archive[key] for key in ('GT','origin','resolution')}
                    compact[name]=(metadata,truth)
            added=0
            def index_record(path):
                episode=next((part for part in path.relative_to(root).parts if re.match(r'^episode_\d+_',part)),None)
                if episode is None: raise ValueError('Sample has no episode identity: '+str(path))
                row=episodes[int(episode.split('_')[1])]
                if target is not None and (row.get('status','completed')!='completed' or '.pending' in path.relative_to(root).parts):
                    return None
                cached=compact.get(row['map_name']) if path.parents[2]==root else None
                metadata=cached[0] if cached else load_sample_metadata(path)
                if metadata.get('schema_version')!=2 or metadata.get('sharing')!='none':
                    raise ValueError('TaskExp requires schema 2 individual histories (sharing: none)')
                if 'map_sha256' not in metadata:
                    historical=json.loads((root/'maps'/row['map_name']/'metadata.json').read_text())
                    metadata['map_sha256']=historical['map_sha256']
                sample=load_sample(path,metadata=metadata,ground_truth=cached[1] if cached else None)
                if str(sample['map_name'])!=row['map_name']:
                    raise ValueError('Sample and episode map differ: '+str(path))
                if not np.isclose(float(sample['resolution']),float(metadata['resolution']),rtol=0,atol=1.e-12):
                    raise ValueError('Sample and metadata resolution differ: '+str(path))
                if sample['input'].shape[0]!=3: raise ValueError('TaskExp requires exactly three agents')
                group=digest({'scene':meta['scene'],'map':metadata['map_sha256']})
                trajectory=digest([group,row['seed'],row['initial_states']])
                signature=digest([arrays_digest(sample),vehicle,
                                  {key:metadata[key] for key in ('map_bounds','resolution','origin','shape')}])
                return dict(path=str(path),metadata=metadata,vehicle=vehicle,group=group,scene=meta['scene'],
                            trajectory=trajectory,step=int(sample['step']),signature=signature)
            if progress:progress(dict(event='index_samples',root=str(root),checked=0,files=len(paths)))
            context=ThreadPoolExecutor(max_workers=index_workers) if index_workers else nullcontext(None)
            with context as pool:
                # Bounded futures; preserve serial order and duplicate semantics.
                for start in range(0,len(paths),512):
                    chunk=paths[start:start+512]
                    records=pool.map(index_record,chunk) if pool else map(index_record,chunk)
                    for record in records:
                        if record is None:continue
                        identity=(record['trajectory'],record['step'])
                        if identity in seen:
                            if seen[identity]!=record['signature']:
                                raise ValueError('Conflicting duplicate trajectory/step: '+record['path'])
                            self.report['duplicates']+=1
                            continue
                        seen[identity]=record['signature'];self.records.append(record);added+=1
                    if progress and (start%4096==0 or start+len(chunk)==len(paths)):
                        progress(dict(event='index_samples',root=str(root),checked=start+len(chunk),files=len(paths),unique_samples=len(self)))
            self.report['roots'].append(dict(path=str(root),files=len(paths),unique_added=added))
        if len(scenes)>1 and not fit_map:
            raise ValueError('Mixed scenes require data.fit_map: true')
        self.scene=next(iter(scenes)) if len(scenes)==1 else 'mixed'
        self.scenes=sorted(scenes)
        self.report.update(scene=self.scene,scenes=self.scenes,samples=len(self),maps=len({r['group'] for r in self.records}))
        self.fingerprint=digest(sorted((r['trajectory'],r['step'],r['signature']) for r in self.records))
        self.report['fingerprint']=self.fingerprint

    def __len__(self): return len(self.records)

    def __getitem__(self,index):
        record=self.records[index]
        sample=load_sample(record['path'])
        metadata=record['metadata']
        states=np.asarray(sample['states'],dtype=np.float32)
        goals=np.asarray(sample['goals'],dtype=np.float32)
        links=np.asarray(sample['communication_mask'],dtype=bool)
        if states.shape!=(3,4) or goals.shape!=(3,2) or links.shape!=(3,3) or not np.isfinite(states).all() or not np.isfinite(goals).all():
            raise ValueError('Invalid collection states, goals or communication mask')
        spec=VehicleSpec(**record['vehicle'])
        pre=ViTCrossAttPreprocessor(dict(fit_map=self.fit_map,origin=[0.,0.],shape=[125,125],resolution=1.,sharing='none'),
                                   3,spec,dict(bounds=metadata['map_bounds'],resolution=metadata['resolution']))
        # The collection canvas has padding. Project saved cell centres into the
        # native actor lattice; raw point clouds cannot be reconstructed from it.
        source_origin=np.asarray(sample['origin'],dtype=np.float64)
        source_resolution=float(sample['resolution'])
        def project(mask):
            source=np.argwhere(mask)
            points=source_origin+(source+.5)*source_resolution
            cells=np.floor((points-pre.history.origin)/pre.history.resolution).astype(int)
            inside=((cells>=0)&(cells<np.asarray(pre.history.shape))).all(1)
            if self.fit_map:
                inside &= ((points>=pre.world_origin)&(points<pre.world_bounds[[1,3]])).all(1)
            output=np.zeros(pre.history.shape,dtype=bool)
            cells=cells[inside]; output[cells[:,0],cells[:,1]]=True
            return output
        maps=[]
        for agent in range(3):
            boundary=project(sample['input'][agent,1]>0)
            free=project(sample['input'][agent,0]>0)&~boundary
            maps.append(GridMap(free,boundary,pre.history.origin,pre.history.resolution))
        indices=np.zeros((3,2),np.int64); valid=np.zeros((3,2),bool)
        for agent in range(3):
            candidates=np.flatnonzero(links[agent]); candidates=candidates[candidates!=agent]
            neighbors=candidates[np.argsort(np.linalg.norm(states[candidates]-states[agent],axis=1),kind='stable')][:2]
            indices[agent,:len(neighbors)]=neighbors; valid[agent,:len(neighbors)]=True
        origins=np.array([Vehicle(state,spec).center for state in states])
        prepared=GridPolicyInput(tuple(maps),(),states,origins,~sample['collided'],int(sample['step']))
        observation={'agents':[SimpleNamespace(origin=origin) for origin in origins]}
        images=pre._images(prepared,observation,indices,valid)
        truth_boundary=project(sample['GT']==2); truth_free=project(sample['GT']==1)&~truth_boundary
        truth_maps=tuple(GridMap(truth_free,truth_boundary,pre.history.origin,pre.history.resolution) for _ in range(3))
        truth_prepared=GridPolicyInput(truth_maps,(),states,origins,prepared.active,prepared.step)
        all_neighbors=np.array([[1,2],[0,2],[0,1]],np.int64)
        gt=pre._images(truth_prepared,observation,all_neighbors,np.ones((3,2),bool))
        known=truth_free|truth_boundary
        masks=np.stack([pre.render_channels(np.stack([known,known,np.ones_like(known)]).astype(np.float32),state,mask=True) for state in states])
        model_states=pre.world_to_model(states[:,:2])
        if not self.fit_map and ((model_states<0).any() or (model_states>=125).any()):
            raise ValueError('States exceed 125x125 legacy canvas; enable data.fit_map')
        local=pre.world_to_model(goals)-model_states+62.5
        clipped=np.any((local<.01)|(local>=125.),axis=1)
        local=np.clip(local,.01,125.-1.e-5)
        cells=np.floor(local/(125./8.)).astype(np.int64)
        return dict(images=images,neighbor_indices=indices,neighbor_valid=valid,gt=gt,gt_mask=masks,
                    state_target=(model_states/125.).astype(np.float32),region_target=cells[:,0]*8+cells[:,1],
                    point_target=((cells+.5)*2-local/(125./16.)).astype(np.float32),
                    training_mask=np.asarray(sample['training_mask'],bool)&sample['goal_valid']&~sample['collided'],
                    clipped=clipped)


def split_by_map(dataset,validation_fraction,seed):
    if not 0<=validation_fraction<1: raise ValueError('validation_fraction must be in [0,1)')
    held=set()
    rng=np.random.RandomState(seed)
    for scene in dataset.scenes:
        groups=sorted({r['group'] for r in dataset.records if r['scene']==scene})
        if validation_fraction and len(groups)<2:
            raise ValueError('Validation requires at least two maps per scene; use fraction 0 for a smoke test')
        rng.shuffle(groups)
        count=min(len(groups)-1,max(1,int(round(len(groups)*validation_fraction)))) if validation_fraction else 0
        held.update(groups[:count])
    return ([i for i,r in enumerate(dataset.records) if r['group'] not in held],
            [i for i,r in enumerate(dataset.records) if r['group'] in held])
