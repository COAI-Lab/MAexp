"""Inference actor migrated from model_vit/actor_mae_crossatt_IL.py.

Attention operations and parameter names follow the repository's modified
env_utils/Changed_file/vision_transformer.py (timm, Copyright Ross Wightman,
Apache-2.0). The RL actor originated in the MAexp / Replicable-MARL code.
No dependency on the legacy Ray/MARLlib/timm wrappers is required.
"""

import torch
from torch import nn


class Mlp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim=128, heads=16):
        super().__init__()
        self.num_heads = heads
        self.scale = (dim // heads) ** -.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        batch, length, dim = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.num_heads, dim // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Even scaled QK logits can exceed FP16 range. Keep logits and
        # softmax in FP32, casting probabilities back for the value product.
        if q.dtype in (torch.float16, torch.bfloat16):
            with torch.cuda.amp.autocast(enabled=False):
                scores = (q.float() @ k.float().transpose(-2, -1)) * self.scale
                attn = scores.softmax(dim=-1).to(v.dtype)
        else:
            attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(batch, length, dim)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class CrossAttention(nn.Module):
    def __init__(self, dim=128, heads=16):
        super().__init__()
        self.num_heads = heads
        self.scale = (dim // heads) ** -.5
        self.q = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, k, v, mask):
        batch, length, dim = x.shape
        q = self.q(x)
        q, k, v = [item.reshape(batch, -1, self.num_heads, dim // self.num_heads).permute(0, 2, 1, 3)
                   for item in (q, k, v)]
        # A fully disconnected agent skips the cross-agent residual. A safe
        # softmax avoids NaN for that row without admitting any neighbor data.
        available = mask.any(dim=1)
        safe = mask.clone()
        safe[~available, 0] = True
        if q.dtype in (torch.float16, torch.bfloat16):
            with torch.cuda.amp.autocast(enabled=False):
                scores = (q.float() @ k.float().transpose(-2, -1)) * self.scale
                scores = scores.masked_fill(~safe[:, None, None, :], float('-inf'))
                attn = scores.softmax(dim=-1).to(v.dtype)
        else:
            scores = (q @ k.transpose(-2, -1)) * self.scale
            scores = scores.masked_fill(~safe[:, None, None, :], float('-inf'))
            attn = scores.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(batch, length, dim)
        return self.proj(x) * available[:, None, None].to(x.dtype)


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp_kv = nn.Linear(dim, dim * 2)
        self.cross_attn = CrossAttention(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.mlp2 = Mlp(dim)

    def forward(self, x, others, mask):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        x = self.norm3(x)
        k, v = self.mlp_kv(others).chunk(2, dim=-1)
        x = x + self.cross_attn(x, k, v, mask)
        return x + self.mlp2(self.norm4(x))


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 128, kernel_size=16, stride=16)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class ViTCrossAttModel(nn.Module):
    def __init__(self, region_threshold=125.):
        super().__init__()
        self.region_threshold = float(region_threshold)
        self.patch_embed = PatchEmbed()
        self.state_token = nn.Parameter(torch.zeros(1, 1, 128))
        self.action_token = nn.Parameter(torch.zeros(1, 2, 128))
        self.pos_embed = nn.Parameter(torch.zeros(1, 67, 128), requires_grad=False)
        self.blocks = nn.ModuleList([Block() for _ in range(4)])
        self.ca_blocks = nn.ModuleList([CrossAttentionBlock() for _ in range(2)])
        self.norm = nn.LayerNorm(128)
        self.others_norm = nn.LayerNorm(128)
        self.to_local_region = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 64))
        self.to_local_point = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 4))
        # This head is part of the trained actor, although not used for goals.
        self.to_local_state = nn.Linear(128, 2)
        self.mask_conv = nn.Conv2d(1, 1, kernel_size=16, stride=16, bias=False)

    def load_actor_weights(self, weights):
        expected = self.state_dict()
        ignored = sorted(key for key in weights if key.startswith(
            ('critic_blocks.', 'critic_norm.', 'to_value.', 'mixer.', 'fc_group.', 'central_head.')))
        missing = sorted(set(expected) - set(weights))
        unexpected = sorted(set(weights) - set(expected) - set(ignored))
        wrong = [key for key in expected if key in weights and tuple(weights[key].shape) != tuple(expected[key].shape)]
        if missing or unexpected or wrong:
            raise ValueError('Actor weights mismatch: missing={} unexpected={} wrong_shape={}'.format(missing, unexpected, wrong))
        self.load_state_dict({key: torch.tensor(weights[key], dtype=expected[key].dtype) for key in expected}, strict=True)
        return ignored

    def region_mask(self, images):
        # Keep eligibility identical between denominator counting and AMP forward.
        with torch.cuda.amp.autocast(enabled=False):
            boundary = images[:, 1].float() * .3323 + .171
            return self.mask_conv(boundary.unsqueeze(1)).flatten(1) < self.region_threshold

    def encode(self, images, neighbor_indices, neighbor_valid):
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, 128, 128):
            raise ValueError('vit_crossatt expects (agents,3,128,128) normalized images')
        count = len(images)
        if tuple(neighbor_indices.shape) != (count, 2) or tuple(neighbor_valid.shape) != (count, 2):
            raise ValueError('vit_crossatt expects two neighbor slots per agent')
        patches = self.patch_embed(images)
        actions = (self.action_token + self.pos_embed[:, :2]).expand(count, -1, -1)
        state = (self.state_token + self.pos_embed[:, 2]).expand(count, -1, -1)
        x = torch.cat((actions, state, patches), dim=1)
        # Each agent's patch/self-attention encoding is shared with neighbors;
        # the legacy implementation recomputed the identical encoding per slot.
        for block in self.blocks:
            x = block(x)
        others = self.others_norm(x[neighbor_indices].reshape(count, -1, 128))
        mask = neighbor_valid.repeat_interleave(67, dim=1)
        for block in self.ca_blocks:
            x = block(x, others, mask)
        return self.norm(x)

    def action_head(self, x, images):
        regions = self.to_local_region(x[:, 0])
        regions = torch.where(self.region_mask(images), regions, torch.full_like(regions, -1.e4))
        return torch.cat((regions, self.to_local_point(x[:, 1])), dim=1)

    def forward(self, images, neighbor_indices, neighbor_valid):
        return self.action_head(self.encode(images, neighbor_indices, neighbor_valid), images)
