"""A small conditional U-Net for 128x128 (or any power-of-two) occupancy maps.

Inputs : x_s (current state) concatenated with condition channels [o, m, dm]
Extras : time s in [0, 1] and an integer source flag (0 = noise, 1 = previous hypothesis)
Outputs: 2 channels -> [velocity head v, denoiser head eta]
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(c):
    return nn.GroupNorm(min(32, c // 4) if c >= 8 else 1, c)


def timestep_embedding(s, dim):
    """Sinusoidal embedding of continuous time s in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=s.device) / half)
    args = 1000.0 * s.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, dropout=0.0):
        super().__init__()
        self.n1, self.c1 = _norm(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2, self.c2 = _norm(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(temb))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = _norm(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        out = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.proj(out.transpose(-1, -2).reshape(B, C, H, W))


class UNet(nn.Module):
    def __init__(self, in_ch=4, out_ch=2, ch=64, mults=(1, 2, 2, 4), n_res=2,
                 attn_res=(16,), img_size=128, dropout=0.0, n_flags=2):
        super().__init__()
        tdim = 4 * ch
        self.ch = ch
        self.temb = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.flag = nn.Embedding(n_flags, tdim)
        self.inp = nn.Conv2d(in_ch, ch, 3, padding=1)

        self.down = nn.ModuleList()
        chans, c, res = [ch], ch, img_size
        for i, m in enumerate(mults):
            for _ in range(n_res):
                blk = nn.ModuleList([ResBlock(c, ch * m, tdim, dropout)])
                c = ch * m
                if res in attn_res:
                    blk.append(Attention(c))
                self.down.append(blk)
                chans.append(c)
            if i < len(mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                chans.append(c)
                res //= 2

        self.mid = nn.ModuleList([ResBlock(c, c, tdim, dropout), Attention(c), ResBlock(c, c, tdim, dropout)])

        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(n_res + 1):
                blk = nn.ModuleList([ResBlock(c + chans.pop(), ch * m, tdim, dropout)])
                c = ch * m
                if res in attn_res:
                    blk.append(Attention(c))
                self.up.append(blk)
            if i > 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"),
                                              nn.Conv2d(c, c, 3, padding=1)]))
                res *= 2
        self.out = nn.Sequential(_norm(c), nn.SiLU(), nn.Conv2d(c, out_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, s, flag):
        temb = self.temb(timestep_embedding(s, self.ch)) + self.flag(flag)
        h = self.inp(x)
        hs = [h]
        for blk in self.down:
            if isinstance(blk[0], ResBlock):
                h = blk[0](h, temb)
                for extra in blk[1:]:
                    h = extra(h)
            else:
                h = blk[0](h)
            hs.append(h)
        h = self.mid[0](h, temb)
        h = self.mid[1](h)
        h = self.mid[2](h, temb)
        for blk in self.up:
            if isinstance(blk[0], ResBlock):
                h = blk[0](torch.cat([h, hs.pop()], dim=1), temb)
                for extra in blk[1:]:
                    h = extra(h)
            else:
                h = blk[1](blk[0](h))
        return self.out(h)


def build_model(cfg):
    return UNet(in_ch=4, out_ch=2, ch=cfg.get("ch", 64), mults=tuple(cfg.get("mults", (1, 2, 2, 4))),
                n_res=cfg.get("n_res", 2), attn_res=tuple(cfg.get("attn_res", (16,))),
                img_size=cfg.get("img_size", 128), dropout=cfg.get("dropout", 0.0))
