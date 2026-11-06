"""TaskExp region, state and map pretraining around the existing policy actor."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from maexp.models.vit_crossatt import ViTCrossAttModel, Block


def position_embedding():
    # 8x8 2-D sinusoidal embedding, with three zero special-token positions.
    # Avoid version-dependent meshgrid orientation.
    x=torch.arange(8).repeat(8); y=torch.arange(8).repeat_interleave(8)
    frequency=10000.**(-torch.arange(32,dtype=torch.float64)/32.)
    pieces=[]
    for grid in (x,y):
        angle=grid.reshape(-1,1)*frequency
        pieces.extend([angle.sin(),angle.cos()])
    return torch.cat([torch.zeros(3,128),torch.cat(pieces,1).float()],0).unsqueeze(0)


class TaskExpModel(nn.Module):
    def __init__(self,decoder_depth=8,region_threshold=100.):
        super().__init__()
        self.actor=ViTCrossAttModel(region_threshold)
        self.decoder_embed=nn.Linear(128,128)
        self.decoder_pos_embed=nn.Parameter(position_embedding(),requires_grad=False)
        self.decoder_blocks=nn.ModuleList([Block() for _ in range(decoder_depth)])
        self.decoder_norm=nn.LayerNorm(128)
        self.decoder_pred=nn.Linear(128,16*16*3)
        self.apply(self._initialize)
        nn.init.xavier_uniform_(self.actor.patch_embed.proj.weight.view(128,-1))
        nn.init.normal_(self.actor.action_token,std=.02)
        with torch.no_grad():
            self.actor.pos_embed.copy_(position_embedding())
            self.actor.mask_conv.weight.fill_(1.)
        self.actor.mask_conv.weight.requires_grad_(False)

    @staticmethod
    def _initialize(module):
        if isinstance(module,nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None: nn.init.zeros_(module.bias)
        elif isinstance(module,nn.LayerNorm):
            nn.init.ones_(module.weight); nn.init.zeros_(module.bias)

    def forward(self,batch):
        images=batch['images'].flatten(0,1)
        count=batch['images'].shape[0]
        offsets=torch.arange(count,device=images.device)[:,None,None]*3
        indices=(batch['neighbor_indices']+offsets).flatten(0,1)
        valid=batch['neighbor_valid'].flatten(0,1)
        features=self.actor.encode(images,indices,valid)
        x=self.decoder_embed(features)+self.decoder_pos_embed
        for block in self.decoder_blocks: x=block(x)
        patches=self.decoder_pred(self.decoder_norm(x))[:,3:]
        return dict(actions=self.actor.action_head(features,images),state=self.actor.to_local_state(features[:,2]),
                    patches=patches,allowed=self.actor.region_mask(images))


def patchify(images):
    return images.reshape(-1,3,8,16,8,16).permute(0,2,4,3,5,1).reshape(-1,64,768)


def target_masks(allowed,batch):
    eligible=batch['training_mask'].flatten().bool()
    target=batch['region_target'].flatten()
    region=eligible & allowed.gather(1,target[:,None]).squeeze(1)
    return eligible,region


def loss_terms(outputs,batch):
    eligible,region=target_masks(outputs['allowed'],batch)
    actions=outputs['actions'].float()
    state=(outputs['state'].float()-batch['state_target'].flatten(0,1)).square().mean(1)
    mask=patchify(batch['gt_mask'])
    error=(outputs['patches'].float()-patchify(batch['gt'])).square()*mask
    map_loss=error.sum((1,2))/mask.sum((1,2)).clamp_min(1)
    region_loss=F.cross_entropy(actions[:,:64],batch['region_target'].flatten(),reduction='none')
    logstd=actions[:,66:68].clamp(-10,5)
    point=((batch['point_target'].flatten(0,1)-actions[:,64:66])*torch.exp(-logstd)).square()*.5+logstd+.5*math.log(2*math.pi)
    sums=dict(region=(region_loss*region).sum(),state=(state*eligible).sum(),map=(map_loss*eligible).sum(),point=(point.mean(1)*region).sum())
    counts=dict(region=region.sum(),state=eligible.sum(),map=eligible.sum(),point=region.sum())
    return sums,counts
