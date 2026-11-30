"""Single-device/DDP TaskExp training with globally normalized masked losses."""
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import time
import uuid

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
import yaml

from maexp.data.taskexp import split_by_map, digest
from maexp.pretrain.index import load_prepared_dataset, prepare_dataset
from maexp.pretrain.numerics import IndexedDataset, NumericsMonitor
from maexp.models.taskexp import TaskExpModel, loss_terms, target_masks
from maexp.models.checkpoint import (load_tensor_file, read_checkpoint, atomic_torch_save,
                                     actor_metadata, export_actor)

TASKS=('region','state','map','point')


def rank_zero(function,world):
    """Propagate rank-zero setup/save failures before another rank can wait."""
    result=[None,None]
    if not dist.is_initialized() or dist.get_rank()==0:
        try: result[0]=function()
        except Exception as error: result[1]='{}: {}'.format(type(error).__name__,error)
    if world>1: dist.broadcast_object_list(result,src=0)
    if result[1]: raise ValueError(result[1])
    return result[0]


def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)


def rng_state(device):
    value=np.random.get_state()
    return dict(python=random.getstate(),numpy=[value[0],value[1].tolist(),value[2],value[3],value[4]],
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)


def restore_rng(state,device):
    random.setstate(state['python'])
    name,keys,pos,gauss,cached=state['numpy'];np.random.set_state((name,np.asarray(keys,dtype=np.uint32),pos,gauss,cached))
    torch.set_rng_state(state['torch'])
    if device.type=='cuda':torch.cuda.set_rng_state(state['cuda'],device)


def move(batch,device): return {key:value.to(device,non_blocking=True) for key,value in batch.items()}


def learning_rate(options,progress,base):
    warmup=options['warmup_epochs']
    if warmup and progress<warmup:return base*progress/warmup
    phase=(progress-warmup)/max(1.e-12,options['epochs']-warmup)
    return options['min_learning_rate']+(base-options['min_learning_rate'])*.5*(1+math.cos(math.pi*min(1.,max(0.,phase))))


def metrics(total,world):
    if world>1:dist.all_reduce(total)
    values=total.cpu().tolist()
    return {key:values[i]/max(values[i+4],1) for i,key in enumerate(TASKS)},dict(zip(TASKS,values[4:]))


def run_pretrain(config,stop_after_epoch=None):
    options=config['pretrain'];world=int(os.environ.get('WORLD_SIZE','1'));rank=int(os.environ.get('RANK','0'))
    local_rank=int(os.environ.get('LOCAL_RANK','0'))
    # Coordinate data readiness without starting NCCL or its training timeout.
    # torchrun terminates peers if any rank fails during preparation.
    session=os.environ.get('MAEXP_INDEX_SESSION')
    store=None
    if world>1:
        preparation_timeout=timedelta(days=1)
        rendezvous=dist.rendezvous('env://',rank=rank,world_size=world,timeout=preparation_timeout)
        store,_,_=next(rendezvous)
        attempt=os.environ.get('TORCHELASTIC_RESTART_COUNT','0')
        prefix='maexp-data/'+(session or os.environ.get('TORCHELASTIC_RUN_ID','direct'))+'/'+attempt
        ready=dist.PrefixStore(prefix,store)
        if rank==0:ready.set('session',session if attempt=='0' and session else uuid.uuid4().hex)
        session=ready.get('session').decode()
        # NAS flock may only lock within one host. Elect the sole writer through
        # the shared rendezvous store before any rank opens the index cache.
        if rank==0:
            try:dataset,cache_path=prepare_dataset(config,session=session)
            except Exception as error:
                ready.set('index_result','{}: {}'.format(type(error).__name__,error))
                raise
            ready.set('index_result','')
        else:
            error=ready.get('index_result').decode()
            if error:raise ValueError('Rank zero data preparation failed: '+error)
            dataset,cache_path=load_prepared_dataset(config,session=session)
    else:
        dataset,cache_path=prepare_dataset(config,session=session)
    if world>1:
        ready.set('ready/'+str(rank),'1')
        ready.wait(['ready/'+str(index) for index in range(world)],preparation_timeout)
        if rank==0:print(json.dumps(dict(event='data_preflight_completed',world_size=world,samples=len(dataset))),flush=True)
    device=torch.device('cuda',local_rank) if options['device']=='cuda' else torch.device('cpu')
    if device.type=='cuda':
        if not torch.cuda.is_available():raise ValueError('CUDA requested but unavailable')
        torch.cuda.set_device(device)
    initialized=False
    if world>1:
        timeout=timedelta(seconds=options.get('distributed_timeout_seconds',1800))
        store.set_timeout(timeout)
        dist.init_process_group('nccl' if device.type=='cuda' else 'gloo',
                                store=store,rank=rank,world_size=world,
                                timeout=timeout)
        initialized=True
    try:
        return _train(config,device,world,rank,stop_after_epoch,dataset,cache_path)
    finally:
        if initialized:dist.destroy_process_group()


def _train(config,device,world,rank,stop_after_epoch,dataset,cache_path):
    if config['experiment'].get('unique_run') and not config['pretrain']['resume']:
        config = deepcopy(config)
        def allocate_run():
            experiment = config['experiment']
            base = Path(experiment['output_dir'])
            local = max(1, int(os.environ.get('LOCAL_WORLD_SIZE', str(world))))
            nodes = int(math.ceil(world / local))
            unit = 'g' if config['pretrain']['device'] == 'cuda' else 'p'
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            name = '{}_{}n{}{}_{}_{}'.format(experiment.get('name', base.name),
                                            nodes, world, unit, stamp, uuid.uuid4().hex[:8])
            return dict(name=name, output_dir=str(base.parent / name))
        # Rank zero chooses once, including the absolute path, for every node.
        config['experiment'].update(rank_zero(allocate_run, world))
    options=config['pretrain'];seed=config['experiment']['seed']
    seed_everything(seed)
    directory=Path(config['experiment']['output_dir'])
    def prepare_output():
        if directory.exists() and any(directory.iterdir()) and not options['resume']:
            raise ValueError('Training output is not empty; select a new output_dir or resume')
        directory.mkdir(parents=True,exist_ok=True)
    rank_zero(prepare_output,world)
    train_ids,val_ids=split_by_map(dataset,config['data']['validation_fraction'],seed)
    report=dict(dataset.report,train_samples=len(train_ids),validation_samples=len(val_ids),
                train_groups=sorted({dataset.records[i]['group'] for i in train_ids}),
                validation_groups=sorted({dataset.records[i]['group'] for i in val_ids}))
    semantic=dict(options)
    # Retention affects only files, not training semantics or legacy resume contracts.
    for key in ('resume','init_checkpoint','workers','device','save_every_n_epochs',
                'index_cache','index_workers','distributed_timeout_seconds','diagnostics'):semantic.pop(key,None)
    contract=digest(dict(options=semantic,data=config['data'],seed=seed,world_size=world))
    model=TaskExpModel(options['decoder_depth'],options['region_threshold']).to(device)
    if options['init_checkpoint']:
        weights,metadata=read_checkpoint(options['init_checkpoint'])
        if metadata.get('input_contract',{}).get('fit_map',config['data']['fit_map'])!=config['data']['fit_map']:
            raise ValueError('Initialization checkpoint fit_map differs from training input')
        model.actor.load_actor_weights(weights)
    decay=[];no_decay=[]
    for name,parameter in model.named_parameters():
        if parameter.requires_grad:(no_decay if parameter.ndim<=1 or name.endswith('.bias') else decay).append(parameter)
    effective_batch=options['batch_size']*options['accumulation_steps']*world
    base_lr=options['learning_rate'] or options['base_learning_rate']*effective_batch/256.
    optimizer=torch.optim.AdamW([{'params':decay,'weight_decay':options['weight_decay']},{'params':no_decay,'weight_decay':0.}],lr=base_lr,betas=(.9,.95))
    scaler=torch.cuda.amp.GradScaler(enabled=options['amp'] and device.type=='cuda')
    start=0;global_step=0;best=float('inf');resume=None
    if options['resume']:
        resume=load_tensor_file(options['resume'])
        if resume.get('format')!='maexp_pretrain_v1':raise ValueError('resume requires a full native training checkpoint')
        if resume['contract']!=contract or resume['data_fingerprint']!=dataset.fingerprint:
            raise ValueError('Resume configuration, world size or data fingerprint changed; use init_checkpoint for a new run')
        model.load_state_dict(resume['model'],strict=True);optimizer.load_state_dict(resume['optimizer']);scaler.load_state_dict(resume['scaler'])
        start=resume['next_epoch'];global_step=resume['global_step'];best=resume['best']
    monitored=IndexedDataset(dataset) if options['diagnostics']['enabled'] else dataset
    train=Subset(monitored,train_ids)
    sampler=DistributedSampler(train,num_replicas=world,rank=rank,shuffle=True,seed=seed,drop_last=False)
    generator=torch.Generator()
    loader=DataLoader(train,batch_size=options['batch_size'],sampler=sampler,num_workers=options['workers'],
                      pin_memory=device.type=='cuda',generator=generator)
    validation=DataLoader(Subset(monitored,val_ids[rank::world]),batch_size=options['batch_size'],shuffle=False,
                          num_workers=options['workers'],pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(seed))
    wrapped=DistributedDataParallel(model,device_ids=[device.index] if device.type=='cuda' else None,broadcast_buffers=False) if world>1 else model
    settings=dict(fit_map=config['data']['fit_map'],training_scene=dataset.scene,training_scenes=dataset.scenes)
    metadata=actor_metadata(model.actor,settings)
    def record_setup():
        (directory/'config.resolved.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
        # The full normalized record list already lives in the shared index.
        # Avoid a multi-GB JSON write while other ranks wait in a collective.
        (directory/'data_manifest.json').write_text(json.dumps(dict(report,index_cache=str(cache_path),
            records_format='maexp_data_index_v1'),indent=2))
        print(json.dumps(dict(event='pretrain_started',output_dir=str(directory),world_size=world,device=str(device),
                              effective_batch=effective_batch,learning_rate=base_lr,data=report)),flush=True)
    rank_zero(record_setup,world)
    monitor=NumericsMonitor(config,directory,device,rank,world,dataset,model,optimizer,scaler)
    monitor.context.update(global_step=global_step,epoch=start)
    monitor.state('initial_state')
    if resume:restore_rng(resume['rng_states'][rank],device)
    else:seed_everything(seed+rank)
    end=options['epochs'] if stop_after_epoch is None else min(options['epochs'],stop_after_epoch)
    if start>=end:raise ValueError('No epochs remaining in this training run')
    for epoch in range(start,end):
        tic=time.time();model.train();sampler.set_epoch(epoch);generator.manual_seed(seed+epoch)
        total=torch.zeros(8,device=device,dtype=torch.float64)
        iterator=iter(loader);micro_index=0;clipped=torch.zeros((),device=device,dtype=torch.long)
        while True:
            monitor.context.update(phase='train',epoch=epoch+1,global_step=global_step+1,micro_step=micro_index)
            error=None
            try:window=list(islice(iterator,options['accumulation_steps']))
            except Exception as caught:error=caught;window=[]
            monitor.data_error(error)
            if not window:break
            denominator=torch.zeros(4,device=device,dtype=torch.float64)
            for cpu_batch in window:
                with torch.no_grad():
                    images=cpu_batch['images'].flatten(0,1).to(device)
                    allowed=model.actor.region_mask(images)
                    masks={key:cpu_batch[key].to(device) for key in ('training_mask','region_target')}
                    eligible,region=target_masks(allowed,masks)
                    denominator+=torch.stack([region.sum(),eligible.sum(),eligible.sum(),region.sum()])
            if world>1:dist.all_reduce(denominator)
            optimizer.zero_grad(set_to_none=True)
            lr=learning_rate(options,epoch+micro_index/len(loader),base_lr)
            for group in optimizer.param_groups:group['lr']=lr
            for index,cpu_batch in enumerate(window):
                data=move(cpu_batch,device)
                monitor.context['micro_step']=micro_index+index
                monitor.check('input',data,batch=data)
                sync=wrapped.no_sync() if world>1 and index<len(window)-1 else nullcontext()
                with sync:
                    with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):outputs=wrapped(data)
                    monitor.check('model_output',outputs)
                    sums,counts=loss_terms(outputs,data)
                    loss=sum(options['loss_weights'][key]*sums[key]*world/denominator[i].clamp_min(1) for i,key in enumerate(TASKS))
                    monitor.loss(sums,counts,denominator,loss)
                    if not torch.isfinite(loss):raise ValueError('Non-finite pretraining loss')
                    scaler.scale(loss).backward()
                total[:4]+=torch.stack([sums[k].detach() for k in TASKS]).double()
                total[4:]+=torch.stack([counts[k] for k in TASKS]).double()
                clipped+=(data['clipped']&data['training_mask']).sum()
            overflow,gradient_norm=monitor.gradients()
            scale_before=scaler.get_scale()
            scaler.step(optimizer);scaler.update()
            monitor.after_step(overflow,gradient_norm,scale_before)
            global_step+=1;micro_index+=len(window)
        train_metrics,train_counts=metrics(total,world)
        if world>1:dist.all_reduce(clipped)
        model.eval();validation_total=torch.zeros(8,device=device,dtype=torch.float64)
        monitor.context.update(phase='validation',epoch=epoch+1,global_step=global_step,micro_step=0)
        validation_iterator=iter(validation)
        with torch.no_grad():
            while True:
                try:data=next(validation_iterator)
                except StopIteration:break
                except Exception as error:
                    monitor.data_error(error,collective=False);break
                data=move(data,device)
                if not monitor.check('input',data,batch=data,collective=False):break
                outputs=model(data)
                if not monitor.check('model_output',outputs,collective=False):break
                sums,counts=loss_terms(outputs,data)
                if not monitor.loss(sums,counts,collective=False):break
                validation_total[:4]+=torch.stack([sums[k] for k in TASKS]).double()
                validation_total[4:]+=torch.stack([counts[k] for k in TASKS]).double()
                monitor.context['micro_step']+=1
        monitor.finish_validation()
        val_metrics,val_counts=metrics(validation_total,world)
        selection=val_metrics if val_ids else train_metrics
        score=sum(options['loss_weights'][key]*selection[key] for key in TASKS)
        improved=score<best;best=min(best,score)
        states=[None]*world
        own_rng=rng_state(device)
        if world>1:dist.all_gather_object(states,own_rng)
        else:states[0]=own_rng
        summary=dict(completed_epochs=epoch+1,global_step=global_step,world_size=world,device=str(device),
                     effective_batch=effective_batch,train=train_metrics,validation=val_metrics,
                     train_counts=train_counts,validation_counts=val_counts,clipped_targets=int(clipped.item()),
                     excluded_region_targets=int(train_counts['state']-train_counts['region']),
                     seconds=time.time()-tic,learning_rate=lr,best_loss=best,data=report)
        def save():
            payload=dict(format='maexp_pretrain_v1',metadata=metadata,actor=model.actor.state_dict(),model=model.state_dict(),
                         optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),next_epoch=epoch+1,global_step=global_step,
                         best=best,rng_states=states,contract=contract,data_fingerprint=dataset.fingerprint)
            atomic_torch_save(directory/'last.pt',payload)
            interval=options.get('save_every_n_epochs',10)
            if interval and (epoch+1)%interval==0:
                atomic_torch_save(directory/('checkpoint_epoch_{:04d}.pt'.format(epoch+1)),payload)
            export_actor(directory/'actor.pt',model.actor,settings)
            if improved:export_actor(directory/'best_actor.pt',model.actor,settings)
            with (directory/'metrics.jsonl').open('a') as stream:stream.write(json.dumps(summary,allow_nan=False)+'\n')
            (directory/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
            print(json.dumps(dict(event='epoch_completed',**summary),allow_nan=False),flush=True)
        rank_zero(save,world)
    return directory
