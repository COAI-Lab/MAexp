"""Optional numerical evidence at training boundaries, coordinated across ranks."""
import json
import math
import os
from pathlib import Path
import socket

import numpy as np
import torch
from torch import distributed as dist
from torch.utils.data import Dataset

from maexp.models.checkpoint import atomic_torch_save


class IndexedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        try:
            sample = dict(self.dataset[index])
        except Exception as error:
            raise ValueError('Cannot prepare sample {}: {}'.format(self.dataset.records[index]['path'], error)) from error
        sample['_sample_index'] = np.int64(index)
        return sample


def _number(value):
    value = float(value)
    return value if math.isfinite(value) else str(value)


def tensor_stats(value):
    value = value.detach()
    finite = torch.isfinite(value)
    good = value[finite].double()
    result = dict(shape=list(value.shape), dtype=str(value.dtype),
                  finite_count=int(finite.sum().item()), numel=value.numel())
    if value.is_floating_point():
        result.update(nan_count=int(torch.isnan(value).sum().item()),
                      posinf_count=int(torch.isposinf(value).sum().item()),
                      neginf_count=int(torch.isneginf(value).sum().item()))
    if good.numel():
        result.update(min=_number(good.min().item()), max=_number(good.max().item()),
                      abs_max=_number(good.abs().max().item()), mean=_number(good.mean().item()))
    if not bool(finite.all().item()):
        result['first_bad_indices'] = (~finite).nonzero()[:8].cpu().tolist()
    return result


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu(item) for item in value)
    return value


class NumericsMonitor:
    def __init__(self, config, directory, device, rank, world, dataset, model, optimizer, scaler):
        self.options = config['pretrain']['diagnostics']
        self.enabled = self.options['enabled']
        self.config, self.device, self.rank, self.world = config, device, rank, world
        self.dataset, self.model, self.optimizer, self.scaler = dataset, model, optimizer, scaler
        self.directory = Path(directory) / 'diagnostics'
        self.context = dict(phase='initialization', epoch=0, global_step=0, micro_step=0)
        self.batch = None
        self.pending = False
        self.last_loss = {}
        self.skipped = 0
        self.bad_gradients = {}
        if self.enabled:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.emit('numerics_enabled', torch_version=str(torch.__version__),
                      cuda_version=torch.version.cuda, device=str(device),
                      log_every_n_steps=self.options['log_every_n_steps'])

    def emit(self, event, **values):
        if not self.enabled:
            return
        row = dict(event=event, rank=self.rank, hostname=socket.gethostname(), **self.context, **values)
        with (self.directory / 'rank_{:05d}.jsonl'.format(self.rank)).open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        if self.rank == 0 or event in ('nonfinite_detected', 'amp_overflow'):
            print(json.dumps(row, allow_nan=False), flush=True)

    def _bad(self, tensors):
        tensors = {name: value for name, value in tensors.items()
                   if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex())}
        if not tensors:
            return {}
        flags = torch.stack([(~torch.isfinite(value.detach()).all()).to(self.device) for value in tensors.values()])
        if not bool(flags.any().item()):
            return {}
        return {name: value for (name, value), bad in zip(tensors.items(), flags.cpu().tolist()) if bad}

    def _ranks(self, bad, collective=True):
        flags = torch.zeros(self.world, device=self.device, dtype=torch.int32)
        flags[self.rank] = int(bool(bad))
        if collective and self.world > 1:
            dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        return flags.nonzero().flatten().cpu().tolist()

    def _samples(self):
        if self.batch is None or '_sample_index' not in self.batch:
            return []
        result = []
        for index in self.batch['_sample_index'].detach().cpu().tolist():
            record = self.dataset.records[index]
            result.append(dict(dataset_index=int(index), map_name=record['metadata'].get('map_name'),
                               **{key: record[key] for key in ('path', 'scene', 'step', 'group')}))
        return result

    def _failure(self, stage, bad, ranks, error=None):
        stats = {name: tensor_stats(value) for name, value in bad.items()}
        samples = self._samples()
        selected = []
        for value in stats.values():
            for location in value.get('first_bad_indices', []):
                if location and samples:
                    index = location[0] // 3 if stage == 'model_output' else location[0]
                    if index < len(samples) and index not in selected:
                        selected.append(index)
        selected = (selected + [i for i in range(len(samples)) if i not in selected])[:2]
        captured = None
        if self.batch is not None:
            captured = {name: _cpu(value[selected]) if value.ndim else _cpu(value)
                        for name, value in self.batch.items()}
        stem = 'failure_rank{:05d}_step{:09d}_{}_{}'.format(
            self.rank, self.context['global_step'], self.context['phase'], stage)
        artifact = self.directory / (stem + '.pt')
        payload = dict(format='maexp_numerics_v1', config=dict(self.config), context=dict(self.context),
                       stage=stage, batch=captured, samples=[samples[i] for i in selected],
                       capture_limit=2, batch_truncated=len(samples)>2,
                       model=_cpu(self.model.state_dict()), optimizer=_cpu(self.optimizer.state_dict()),
                       scaler=self.scaler.state_dict(), torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state(self.device).cpu() if self.device.type=='cuda' else None)
        atomic_torch_save(artifact, payload)
        report = dict(stage=stage, rank=self.rank, hostname=socket.gethostname(), **self.context,
                      failing_ranks=ranks, bad_tensors=stats, samples=samples, error=error,
                      learning_rate=_number(self.optimizer.param_groups[0]['lr']),
                      amp_enabled=self.scaler.is_enabled(), amp_scale=_number(self.scaler.get_scale()),
                      autocast=self.context['phase']=='train' and self.scaler.is_enabled(),
                      task_loss=self.last_loss, artifact=str(artifact))
        report['batch_statistics'] = {} if self.batch is None else {
            name: tensor_stats(value) for name, value in self.batch.items() if value.is_floating_point()}
        path = self.directory / (stem + '.json')
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)
        self.emit('nonfinite_detected', stage=stage, failing_ranks=ranks, report=str(path))
        if stage == 'model_output' and os.environ.get('MAEXP_TRACE_ON_FAILURE') == '1':
            # Original evidence is durable before attempting a more expensive replay.
            # Healthy ranks remain in the existing failure barrier until this finishes.
            try:
                from maexp.pretrain.debug_numerics import trace_forward
                precision = 'fp16' if report['autocast'] else 'fp32'
                devices = [self.device.index] if self.device.type == 'cuda' else []
                with torch.random.fork_rng(devices=devices):
                    trace = trace_forward(self.model, self.batch, precision, trace_ops=True)
                trace.update(context=dict(self.context), batch_truncated=False,
                             limitation='Failure-time replay uses post-forward RNG state.')
                trace_path = self.directory / (stem.replace('failure_', 'trace_', 1) + '.json')
                trace_path.write_text(json.dumps(trace, indent=2, allow_nan=False) + '\n')
            except Exception as trace_error:
                self.emit('numerics_trace_failed', error=str(trace_error))

    def _write_failure(self, stage, bad, ranks, error=None):
        try:
            self._failure(stage, bad, ranks, error)
        except Exception as write_error:
            # A storage failure must not bypass the common exit rendezvous.
            print(json.dumps(dict(event='diagnostics_write_failed', rank=self.rank,
                                  **self.context, stage=stage, error=str(write_error)),
                             allow_nan=False), flush=True)

    def _raise(self, stage, ranks):
        if self.world > 1:
            # Keep healthy peers alive until every writer has saved its evidence.
            # Otherwise torchrun may terminate the writer when a peer exits first.
            dist.barrier()
        raise ValueError('Non-finite {} {} on ranks {}; diagnostics: {}'.format(
            self.context['phase'], stage, ranks, self.directory))

    def check(self, stage, tensors, batch=None, collective=True):
        if not self.enabled:
            return True
        if batch is not None:
            self.batch = batch
        bad = self._bad(tensors)
        ranks = self._ranks(bad, collective)
        if not ranks:
            return True
        if bad:
            self._write_failure(stage, bad, ranks)
        if collective:
            self._raise(stage, ranks)
        self.pending = True  # Validation ranks may have unequal batch counts.
        return False

    def data_error(self, error, collective=True):
        if not self.enabled:
            if error is not None:
                raise error
            return
        ranks = self._ranks(error is not None, collective)
        if not ranks:
            return
        if error is not None:
            self.batch = None
            self._write_failure('data_loading', {}, ranks, str(error))
        if collective:
            self._raise('data_loading', ranks)
        self.pending = True

    def finish_validation(self):
        if self.enabled:
            ranks = self._ranks(self.pending)
            if ranks:
                self._raise('validation', ranks)

    def loss(self, sums, counts, denominator=None, loss=None, collective=True):
        if not self.enabled:
            return True
        self.last_loss = dict(sums={name: _number(value.detach().item()) for name, value in sums.items()},
                              counts={name: int(value.detach().item()) for name, value in counts.items()},
                              weights=self.config['pretrain']['loss_weights'],
                              denominator=None if denominator is None else denominator.detach().cpu().tolist(),
                              phase=self.context['phase'], global_step=self.context['global_step'])
        if not self.check('loss_terms', sums, collective=collective):
            return False
        return self.check('loss', {'total': loss}, collective=collective) if loss is not None else True

    def state(self, stage):
        if not self.enabled:
            return
        tensors = {}
        tensors['amp_scale'] = torch.tensor(self.scaler.get_scale(), dtype=torch.float64, device=self.device)
        for name, parameter in self.model.named_parameters():
            tensors['parameter.' + name] = parameter
            for key, value in self.optimizer.state.get(parameter, {}).items():
                if isinstance(value, torch.Tensor):
                    tensors['optimizer.' + name + '.' + key] = value
        self.check(stage, tensors)

    def gradients(self):
        if not self.enabled:
            return False, None
        self.scaler.unscale_(self.optimizer)
        tensors = {name: p.grad for name, p in self.model.named_parameters() if p.grad is not None}
        bad = self._bad(tensors)
        self.bad_gradients = {name: tensor_stats(value) for name, value in list(bad.items())[:4]}
        ranks = self._ranks(bad)
        if ranks and (not self.scaler.is_enabled() or len(ranks) != self.world):
            if bad:
                self._write_failure('gradient', bad, ranks)
            self._raise('gradient', ranks)
        norm = None
        interval = self.options['log_every_n_steps']
        if not ranks and (self.context['global_step']==1 or interval and self.context['global_step']%interval==0):
            norm = math.sqrt(sum(float(value.detach().double().square().sum().item()) for value in tensors.values()))
        return bool(ranks), norm

    def after_step(self, overflow, gradient_norm, scale_before):
        if not self.enabled:
            return
        self.state('optimizer_update')
        scale_after = self.scaler.get_scale()
        if overflow:
            self.skipped += 1
            self.emit('amp_overflow', scale_before=_number(scale_before), scale_after=_number(scale_after),
                      optimizer_step_skipped=True, learning_rate=_number(self.optimizer.param_groups[0]['lr']),
                      bad_gradients=self.bad_gradients, samples=self._samples()[:2])
        interval = self.options['log_every_n_steps']
        if self.context['global_step']==1 or interval and self.context['global_step']%interval==0:
            self.emit('numerics_step', learning_rate=_number(self.optimizer.param_groups[0]['lr']),
                      gradient_norm=None if gradient_norm is None else _number(gradient_norm),
                      amp_scale=_number(scale_after), amp_skipped_steps=self.skipped, task_loss=self.last_loss)
        self.batch = None
