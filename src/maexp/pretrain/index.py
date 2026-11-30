"""Prepare a validated shared data index before creating distributed workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from maexp.data.taskexp import CollectionDataset, digest


def progress(value):
    print(json.dumps(value,ensure_ascii=False),flush=True)


def stamp(path):
    value=Path(path).stat()
    return [value.st_size,value.st_mtime_ns,value.st_ctime_ns]


def file_digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def index_key(config):
    package=Path(__file__).resolve().parents[1]
    implementation={name:hashlib.sha256((package/name).read_bytes()).hexdigest()
                    for name in ('pretrain/index.py','data/taskexp.py','data/collection.py')}
    return digest(dict(format=1,roots=config['data']['roots'],fit_map=config['data']['fit_map'],
                       implementation=implementation))


def index_path(config):
    explicit=config['pretrain'].get('index_cache')
    if explicit:
        path=Path(explicit).resolve();output=Path(config['experiment']['output_dir']).resolve()
        if path==output or output in path.parents:
            raise ValueError('pretrain.index_cache must be outside the training output directory')
        return path
    identity=digest(dict(roots=config['data']['roots'],fit_map=config['data']['fit_map']))[:24]
    return Path(config['experiment']['output_dir']).parent/'.pretrain_indexes'/(identity+'.json')


def source_inventory(config,workers):
    """Detect membership, symlink-target and ordinary in-place file changes.

    Cache reuse relies on published source files remaining immutable between
    preflight and training. Every independent launch revalidates the inventory.
    """
    signature=hashlib.sha256();paths_by_root={}
    def legacy_dependencies(metadata_path):
        raw=metadata_path.read_bytes();metadata=json.loads(raw)
        entries=[(str(metadata_path),*stamp(metadata_path),hashlib.sha256(raw).hexdigest())]
        if 'ground_truth' in metadata:
            truth=(metadata_path.parent/metadata['ground_truth']).resolve()
            entries.append((str(truth),*stamp(truth)))
        return entries
    def walk(directory):
        values=[]
        # Start at explicit episode/map links; no traversal of renders or workers.
        for base,dirs,files in os.walk(directory,followlinks=True):
            for name in files:
                if name.endswith(('.npz','.json')):
                    p=Path(base)/name
                    if name=='metadata.json' and root/'episodes' in p.parents:
                        values.extend(legacy_dependencies(p))
                    else:values.append((str(p),*stamp(p)))
        return str(directory.resolve()),values
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for supplied in config['data']['roots']:
            root=Path(supplied).resolve()
            progress(dict(event='index_inventory',root=str(root)))
            for name in ('metadata.json','config.resolved.yaml','episodes.jsonl'):
                signature.update(str(root/name).encode())
                signature.update((root/name).read_bytes())
            metadata=json.loads((root/'metadata.json').read_text())
            values=[]
            for details in metadata.get('maps',{}).values():
                if 'ground_truth' in details:
                    truth=(root/details['ground_truth']).resolve()
                    values.append((str(truth),*stamp(truth)))
            legacy=root/'episodes/metadata.json'
            if legacy.is_file():values.extend(legacy_dependencies(legacy))
            with os.scandir(root/'episodes') as entries:
                directories=sorted(root/'episodes'/e.name for e in entries
                                   if e.is_symlink() or e.is_dir(follow_symlinks=False))
            directories.append(root/'maps')
            for start in range(0,len(directories),256):
                for target,entries in pool.map(walk,directories[start:start+256]):
                    signature.update(target.encode());values.extend(entries)
                if start%4096==0:
                    progress(dict(event='index_inventory_progress',root=str(root),
                                  directories=min(start+256,len(directories)),total_directories=len(directories)))
            values.sort()
            for entry in values:
                signature.update(json.dumps(entry,separators=(',',':')).encode())
            paths_by_root[str(root)]=[Path(entry[0]) for entry in values
                if Path(entry[0]).name.startswith('step_') and entry[0].endswith('.npz')
                and entry[0].startswith(str(root/'episodes')+os.sep)
                and len(Path(entry[0]).relative_to(root).parts)>=3]
    return signature.hexdigest(),paths_by_root


def encode(dataset,key,inventory):
    # Share map/vehicle contexts instead of repeating kilobytes per sample.
    contexts=[];lookup={};records=[]
    for record in dataset.records:
        identity=(id(record['metadata']),id(record['vehicle']),record['group'],record['scene'])
        if identity not in lookup:
            lookup[identity]=len(contexts)
            contexts.append({k:record[k] for k in ('metadata','vehicle','group','scene')})
        records.append([record['path'],lookup[identity],record['trajectory'],record['step'],record['signature']])
    state={k:v for k,v in dataset.__dict__.items() if k!='records'}
    return dict(format='maexp_data_index_v1',key=key,inventory=inventory,state=state,
                contexts=contexts,records=records)


def decode(payload,key):
    if payload['format']!='maexp_data_index_v1' or payload['key']!=key:
        raise ValueError('Data index implementation or configuration changed')
    if not isinstance(payload['inventory'],str):raise ValueError('Invalid source inventory')
    dataset=CollectionDataset.__new__(CollectionDataset)
    dataset.__dict__.update(payload['state'])
    contexts=payload['contexts']
    dataset.records=[dict(contexts[context],path=path,trajectory=trajectory,step=step,signature=signature)
                     for path,context,trajectory,step,signature in payload['records']]
    if len(dataset)!=dataset.report['samples']:
        raise ValueError('Data index record count mismatch')
    return dataset


def atomic_json(path,value):
    descriptor,name=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.',suffix='.tmp')
    temporary=Path(name)
    try:
        with os.fdopen(descriptor,'w',buffering=1024*1024) as stream:
            json.dump(value,stream,separators=(',',':'),allow_nan=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_prepared_dataset(config,session):
    """Read rank zero's validated index without acquiring a lock or rebuilding."""
    started=time.monotonic();key=index_key(config);path=index_path(config)
    receipt=json.loads(path.with_suffix('.validated.json').read_text())
    # Keep one descriptor so a concurrent atomic replacement cannot swap the
    # file between checking its stamp/checksum and decoding its records.
    with path.open('rb') as stream:
        stat=os.fstat(stream.fileno())
        if not (session and receipt.get('session')==session and receipt.get('key')==key
                and receipt.get('stamp')==[stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]):
            raise ValueError('Data index was not validated for this launch or changed after preparation')
        checksum=hashlib.sha256()
        for chunk in iter(lambda:stream.read(1024*1024),b''):checksum.update(chunk)
        if receipt.get('sha256')!=checksum.hexdigest():
            raise ValueError('Data index checksum mismatch')
        stream.seek(0)
        dataset=decode(json.load(stream),key)
    progress(dict(event='index_ready',path=str(path),samples=len(dataset),fingerprint=dataset.fingerprint,
                  seconds=round(time.monotonic()-started,2)))
    return dataset,path


def prepare_dataset(config,session=None):
    """Validate/build under a lock, then load before process-group initialization.

    A fresh launcher session shares one validation among
    ranks in that launch. Calls without a session always rescan source stamps.
    """
    started=time.monotonic();key=index_key(config);path=index_path(config)
    path.parent.mkdir(parents=True,exist_ok=True)
    workers=config['pretrain'].get('index_workers',8)
    receipt_path=path.with_suffix('.validated.json')
    with path.with_suffix('.lock').open('w') as lock:
        progress(dict(event='index_wait',path=str(path)))
        fcntl.flock(lock,fcntl.LOCK_EX)
        payload=None;ready=False
        if path.exists():
            try:
                receipt=json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
                ready=bool(session and receipt.get('session')==session and receipt.get('key')==key
                           and receipt.get('stamp')==stamp(path))
                if receipt.get('sha256')!=file_digest(path):
                    raise ValueError('Data index checksum mismatch')
                with path.open() as stream:payload=json.load(stream)
                dataset=decode(payload,key)
            except (OSError,ValueError,KeyError,TypeError,IndexError) as error:
                progress(dict(event='index_cache_invalid',reason=str(error)))
                payload=None;ready=False
        if not ready:
            inventory,paths=source_inventory(config,workers)
            if payload is None or payload['inventory']!=inventory:
                progress(dict(event='index_build_started',files=sum(map(len,paths.values())),workers=workers))
                dataset=CollectionDataset(config['data']['roots'],fit_map=config['data']['fit_map'],
                                          index_workers=workers,progress=progress,paths_by_root=paths)
                after,_=source_inventory(config,workers)
                if after!=inventory:raise ValueError('Source data changed during indexing; rerun preflight')
                atomic_json(path,encode(dataset,key,inventory))
                progress(dict(event='index_build_completed',samples=len(dataset),fingerprint=dataset.fingerprint))
            atomic_json(receipt_path,dict(session=session,key=key,stamp=stamp(path),sha256=file_digest(path)))
        progress(dict(event='index_ready',path=str(path),samples=len(dataset),fingerprint=dataset.fingerprint,
                      seconds=round(time.monotonic()-started,2)))
        return dataset,path


def main():
    from maexp.core.config import load_config
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    config=load_config(args.config)
    output=Path(config['experiment']['output_dir'])
    if (not config['experiment'].get('unique_run') and output.exists()
            and any(output.iterdir()) and not config['pretrain']['resume']):
        raise ValueError('Training output is not empty; select a new output_dir or resume')
    prepare_dataset(config,session=os.environ.get('MAEXP_INDEX_SESSION'))


if __name__=='__main__':main()
