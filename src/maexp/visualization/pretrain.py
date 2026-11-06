"""Render actual TaskExp inputs, supervision and full-checkpoint predictions."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from maexp.agents.vehicle import VehicleSpec
from maexp.data.collection import load_sample_metadata
from maexp.data.snapshot import completed_rows
from maexp.data.taskexp import CollectionDataset, digest
from maexp.models.checkpoint import load_tensor_file
from maexp.models.taskexp import TaskExpModel, loss_terms, target_masks
from maexp.policies.preprocessors.vit_crossatt import ViTCrossAttPreprocessor


def unpatchify(patches):
    """Inverse of training patchify, retaining channel,x,y axis order."""
    return np.asarray(patches).reshape(-1, 8, 8, 16, 16, 3).transpose(0, 5, 1, 3, 2, 4).reshape(-1, 3, 128, 128)


def local_points(regions, offsets):
    regions = np.asarray(regions)
    cells = np.stack((regions // 8, regions % 8), axis=-1)
    return (2 * cells + 1 - np.asarray(offsets)) * (125. / 16.)


def select_records(roots, count, seed):
    """Map-balanced, source-balanced preview; this is not an evaluation sample."""
    rng = np.random.RandomState(seed)
    groups = defaultdict(lambda: defaultdict(list))
    sources = []
    for supplied in roots:
        root = Path(supplied).resolve()
        meta = json.loads((root / 'metadata.json').read_text())
        config = yaml.safe_load((root / 'config.resolved.yaml').read_text())
        vehicle = {key: config['agents'][key] for key in VehicleSpec.__dataclass_fields__}
        rows = completed_rows(root)
        sources.append(dict(root=str(root), status=meta.get('status'), completed_saved_episodes=len(rows),
                            reported_samples=sum(r.get('summary', {}).get('collection', {}).get('saved_samples', 0) for r in rows)))
        for row in rows:
            name = row['map_name']
            map_meta = meta.get('maps', {}).get(name, {})
            group = digest(dict(scene=meta['scene'], map=map_meta.get('map_sha256', name)))
            episode = root / 'episodes' / ('episode_{:06d}_map{}'.format(row['index'], name))
            groups[group][str(root)].append((episode, row, vehicle, meta['scene']))
    selected = []
    used = set()
    source_counts = Counter()
    order = sorted(groups)
    rng.shuffle(order)
    while len(selected) < count:
        progress = False
        for group in order:
            if len(selected) == count:
                break
            source_order = sorted(groups[group], key=lambda key: (source_counts[key], key))
            for root in source_order:
                candidates = groups[group][root]
                rng.shuffle(candidates)
                picked = False
                for episode, row, vehicle, scene in candidates:
                    paths = [p for p in sorted(episode.rglob('step_*.npz'))
                             if '.pending' not in p.parts and str(p) not in used]
                    if not paths:
                        continue
                    path = paths[int(rng.randint(len(paths)))]
                    metadata = load_sample_metadata(path)
                    if metadata.get('schema_version') != 2 or metadata.get('sharing') != 'none':
                        raise ValueError('Preview requires schema 2 individual histories')
                    selected.append(dict(path=str(path), metadata=metadata, vehicle=vehicle, group=group,
                                         scene=scene, source=root, episode_index=row['index']))
                    used.add(str(path))
                    source_counts[root] += 1
                    picked = progress = True
                    break
                if picked:
                    break
        if not progress:
            raise ValueError('Only {} unique completed samples available; requested {}'.format(len(selected), count))
    return selected, dict(sources=sources, selected_maps=len({r['group'] for r in selected}),
                         selected_per_source=dict(source_counts), selection='map-balanced then source-balanced, seeded; not a random evaluation set')


def render(item, outputs, record, output_path, number, epoch, mean, std):
    image = item['images'] * std[None, :, None, None] + mean[None, :, None, None]
    truth = item['gt'] * std[None, :, None, None] + mean[None, :, None, None]
    prediction = unpatchify(outputs['patches']) * std[None, :, None, None] + mean[None, :, None, None]
    actions = outputs['actions']
    logits = actions[:, :64] - actions[:, :64].max(axis=1, keepdims=True)
    probability = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    regions = probability.argmax(axis=1)
    label_points = local_points(item['region_target'], item['point_target'])
    pred_points = local_points(regions, np.clip(actions[:, 64:66], -1, 1))
    figure = Figure(figsize=(19.5, 19.8), dpi=115)
    FigureCanvasAgg(figure)
    axes = figure.subplots(6, 6)
    channels = ('Free', 'Boundary', 'Vehicles')

    def grid(axis, values, title, vmax=.5, mask=None):
        shown = np.ma.masked_where(~mask.astype(bool), values) if mask is not None else values
        cmap = __import__('matplotlib').colormaps['viridis'].copy()
        cmap.set_bad('#c9cdd3')
        axis.imshow(shown.T, origin='lower', extent=(0, 125, 0, 125),
                    cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest')
        axis.set_title(title, fontsize=9)
        axis.set_xticks([0, 62.5, 125]); axis.set_yticks([0, 62.5, 125])
        axis.tick_params(labelsize=6)

    for agent in range(3):
        top, bottom = axes[2 * agent], axes[2 * agent + 1]
        eligible = bool(item['training_mask'][agent])
        supervised_region = eligible and bool(outputs['allowed'][agent, item['region_target'][agent]])
        neighbors = item['neighbor_indices'][agent, item['neighbor_valid'][agent]].tolist()
        for channel in range(3):
            vmax = .8 if channel == 2 else .5
            grid(top[channel], image[agent, channel], 'Input: ' + channels[channel], vmax)
            grid(bottom[channel], truth[agent, channel], 'Label: ' + channels[channel], vmax, item['gt_mask'][agent, channel])
            raw = prediction[agent, channel]
            grid(bottom[channel + 3], raw, 'Output: {} [{:.2f}, {:.2f}]'.format(channels[channel], raw.min(), raw.max()), vmax)
        top[0].set_ylabel('Agent {} | {}\nneighbors={}\nlocal y'.format(agent, 'supervised' if eligible else 'MASKED', neighbors), fontsize=9)
        bottom[0].set_ylabel('Agent {} | label mask\ngray = no map supervision'.format(agent), fontsize=8)
        axis = top[3]
        axis.imshow(probability[agent].reshape(8, 8).T, origin='lower', extent=(0,125,0,125),
                    cmap='magma', vmin=0, vmax=1)
        label_region = int(item['region_target'][agent])
        lx, ly = label_region // 8, label_region % 8
        axis.add_patch(Rectangle((lx*125/8, ly*125/8),125/8,125/8,fill=False,edgecolor='#35d6d0',lw=2))
        axis.scatter(*label_points[agent], marker='*', s=90, c='#35d6d0', edgecolors='black', linewidths=.4)
        axis.scatter(*pred_points[agent], marker='x', s=55, c='#ff6d43', linewidths=2)
        axis.set_title('Region P [0,1]: label {} / pred {}\nregion+point {} | goal clipped={}'.format(
            label_region, regions[agent], 'ON' if supervised_region else 'MASKED', bool(item['clipped'][agent])), fontsize=8)
        axis.set_xlim(0,125); axis.set_ylim(0,125); axis.tick_params(labelsize=6)
        axis = top[4]
        mu = actions[agent, 64:66]
        sigma = np.exp(np.clip(actions[agent, 66:68], -10, 5))
        label = item['point_target'][agent]
        axis.add_patch(Rectangle((-1,-1),2,2,fill=False,edgecolor='#aaaaaa',linestyle='--'))
        axis.scatter(*label,marker='*',s=100,c='#168f91',label='label')
        axis.scatter(*mu,marker='x',s=60,c='#e34b25',label='pred mean')
        limit = max(1.25, float(np.abs(mu).max())*1.15)
        axis.set_xlim(-limit,limit); axis.set_ylim(-limit,limit); axis.set_aspect('equal')
        axis.set_title('Point offset (raw mean)\nlabel=({:.2f},{:.2f})\npred=({:.2f},{:.2f}), sigma=({:.2f},{:.2f})'.format(
            *label, *mu, *sigma),fontsize=8)
        axis.grid(alpha=.2); axis.tick_params(labelsize=6)
        axis = top[5]
        label, pred = item['state_target'][agent], outputs['state'][agent]
        axis.plot([label[0],pred[0]],[label[1],pred[1]],color='#aaaaaa',linewidth=1)
        axis.scatter(*label,marker='*',s=100,c='#168f91',label='label')
        axis.scatter(*pred,marker='x',s=60,c='#e34b25',label='pred')
        axis.set_xlim(min(-.05,float(pred[0])-.05),max(1.05,float(pred[0])+.05))
        axis.set_ylim(min(-.05,float(pred[1])-.05),max(1.05,float(pred[1])+.05))
        axis.set_aspect('equal'); axis.grid(alpha=.2); axis.tick_params(labelsize=6)
        axis.set_title('State (global normalized x,y)\nlabel=({:.3f},{:.3f})\npred=({:.3f},{:.3f})'.format(*label,*pred),fontsize=8)
    path = Path(record['path'])
    figure.suptitle('Sample {:03d} | {} / {} / {} | checkpoint epoch {}\n'.format(
        number, Path(record['source']).name, path.parent.name, path.stem, epoch)
        + 'All 3 agents | actual network tensors shown after inverse normalization | star/cyan=label; x/orange=prediction', fontsize=12)
    figure.text(.5,.012,'Free / boundary display: 0 (purple) to 0.5 (yellow); vehicles: 0 to 0.8. '
                'Only display colors are clipped; NPZ stores raw normalized tensors.\n'
                'Map labels: gray = gt_mask=0. MASKED agents have no loss. Region goal uses clipped [-1,1] mean; '
                'point panel shows raw mean. Axes retain x,y orientation.',ha='center',fontsize=9)
    figure.tight_layout(rect=(0,.04,1,.955),h_pad=2,w_pad=1)
    figure.savefig(output_path)
    figure.clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots', nargs='+', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--seed', type=int, default=4)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error('--count must be positive')
    torch.set_num_threads(args.threads)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'samples').mkdir(); (output / 'tensors').mkdir(); (output / 'thumbs').mkdir()
    records, selection = select_records(args.roots, args.count, args.seed)
    checkpoint_path = Path(args.checkpoint).resolve()
    payload = load_tensor_file(checkpoint_path)
    if payload.get('format') != 'maexp_pretrain_v1' or 'model' not in payload:
        raise ValueError('A full last.pt checkpoint including trained decoder weights is required')
    weights = payload['model']
    depth = len({key.split('.')[1] for key in weights if key.startswith('decoder_blocks.')})
    model = TaskExpModel(depth, payload['metadata']['region_threshold']).eval()
    model.load_state_dict(weights, strict=True)
    dataset = CollectionDataset.__new__(CollectionDataset)
    dataset.fit_map = payload['metadata']['input_contract']['fit_map']
    dataset.records = records
    normalizer = ViTCrossAttPreprocessor(dict(origin=[0.,0.],shape=[125,125],resolution=1.,sharing='none'),3)
    mean, std = normalizer.mean, normalizer.std
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), checkpoint=str(checkpoint_path),
                    checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                    checkpoint_completed_epochs=payload['next_epoch'], checkpoint_global_step=payload['global_step'],
                    fit_map=dataset.fit_map, seed=args.seed, joint_samples=args.count, agents_per_sample=3,
                    selection=selection, array_axes='joint_sample: agent,channel,x,y; images/gt/output_map are normalized',
                    display_mean=mean.tolist(), display_std=std.tolist(), samples=[])
    from PIL import Image, ImageDraw
    thumbs = []
    for index, record in enumerate(records):
        item = dataset[index]
        batch = {key: torch.from_numpy(value).unsqueeze(0) for key, value in item.items()}
        with torch.no_grad():
            result = model(batch)
            sums, counts = loss_terms(result,batch)
            eligible, region_eligible = target_masks(result['allowed'],batch)
        predicted = {key: value.cpu().numpy() for key,value in result.items()}
        if any(not np.isfinite(value).all() for value in predicted.values()):
            raise ValueError('Non-finite prediction: ' + record['path'])
        stem = 'sample_{:03d}'.format(index+1)
        png = output / 'samples' / (stem+'.png')
        render(item,predicted,record,png,index+1,payload['next_epoch'],mean,std)
        np.savez_compressed(output/'tensors'/(stem+'.npz'), **item,
                            **{'output_'+key:value for key,value in predicted.items()},
                            output_map=unpatchify(predicted['patches']),
                            region_supervision_mask=region_eligible.numpy(), state_map_supervision_mask=eligible.numpy())
        with Image.open(png) as full:
            full.thumbnail((390,396))
            thumb = full.convert('RGB')
            thumb.save(output/'thumbs'/(stem+'.jpg'),quality=88)
            thumb.thumbnail((195,198)); thumbs.append(thumb.copy())
        manifest['samples'].append(dict(number=index+1, source=record['source'], path=record['path'],
                                        map=record['metadata']['map_name'], group=record['group'],
                                        png='samples/'+stem+'.png', tensors='tensors/'+stem+'.npz',
                                        training_mask=item['training_mask'].tolist(),
                                        region_supervision_mask=region_eligible.tolist(),
                                        losses={key:float(sums[key]/counts[key].clamp_min(1)) for key in sums}))
        print(json.dumps(dict(rendered=index+1,total=args.count,map=record['metadata']['map_name'],path=str(png))),flush=True)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    rows = (len(thumbs)+9)//10
    sheet=Image.new('RGB',(200*10,225*rows),'#e8ebef')
    draw=ImageDraw.Draw(sheet)
    for i,thumb in enumerate(thumbs):
        x,y=(i%10)*200,(i//10)*225
        sheet.paste(thumb,(x,y));draw.text((x+6,y+200),'Sample {:03d}'.format(i+1),fill='#152536')
    sheet.save(output/'overview.jpg',quality=90)
    cards='\n'.join('<article><a href="{png}"><img loading="lazy" src="thumbs/sample_{number:03d}.jpg"></a>'
                    '<p>#{number:03d} · {map}</p><a href="{tensors}">原始张量 NPZ</a></article>'.format(**row)
                    for row in manifest['samples'])
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>TaskExp 100 samples</title>
<style>body{font:16px system-ui;margin:30px;background:#edf0f4;color:#172334}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px}article{background:white;padding:12px;border-radius:10px}img{width:100%}p{line-height:1.6}a{color:#1469a7}</style>
<h1>TaskExp 输入 / 标签 / 网络输出</h1><p>__COUNT__ 个联合样本，每个包含全部 3 个 agent。点击图片查看高清图。<br>
使用原训练第 __EPOCH__ 轮的完整 last.pt；这是旧模型对所选数据的预测，不代表新配置已训练。<br>
每个 agent 两行：第一行是三通道输入、区域概率、区域内偏移、位置回归；第二行是三通道标签、三通道预测。<br>
图像张量按训练代码逆归一化显示；灰色标签区域没有地图监督；MASKED agent 不参与 loss。青色星号是标签，橙色叉号是预测。<br>
样本按地图和批次均衡选择，用于检查数据；不是无偏验证集。地图颜色范围固定，越界预测只在显示时截断，NPZ 保留原值。</p>
<p>Checkpoint: <code>__CHECKPOINT__</code><br><a href="manifest.json">样本清单与逐项 loss</a> · <a href="overview.jpg">100 张总览</a></p>
<main>__CARDS__</main></html>'''
    page=page.replace('__COUNT__',str(args.count)).replace('__EPOCH__',str(payload['next_epoch'])).replace('__CHECKPOINT__',html.escape(str(checkpoint_path))).replace('__CARDS__',cards)
    (output/'index.html').write_text(page,encoding='utf-8')
    print(json.dumps(dict(done=True,output=str(output),selection=selection)),flush=True)


if __name__ == '__main__':
    main()
