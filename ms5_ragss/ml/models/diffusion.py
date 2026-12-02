"""Conditional U-Net: well raster (6 ch) + text tokens -> RGB section figure (no noisy image input)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(8, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = F.silu(self.n2(self.c2(h)))
        return h + self.skip(x)


class TextAttn(nn.Module):
    def __init__(self, ch, text_dim, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.kv = nn.Linear(text_dim, ch)
        self.att = nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x, text, mask):
        b, c, h, w = x.shape
        q = self.norm(x).flatten(2).transpose(1, 2)
        kv = self.kv(text)
        pad = ~mask
        pad = pad.clone()
        pad[:, 0] = False                      # keep one (zero) token so softmax stays defined
        out, _ = self.att(q, kv, kv, key_padding_mask=pad)
        return x + out.transpose(1, 2).reshape(b, c, h, w)


class FigureUNet(nn.Module):
    def __init__(self, cond_ch=6, text_dim=64, base=48):
        super().__init__()
        self.inp = nn.Conv2d(cond_ch, base, 3, padding=1)
        self.d1 = Block(base, base)
        self.d2 = Block(base, base * 2)
        self.mid = Block(base * 2, base * 4)
        self.attn = TextAttn(base * 4, text_dim)
        self.mid2 = Block(base * 4, base * 4)
        self.u2 = Block(base * 4 + base * 2, base * 2)
        self.u1 = Block(base * 2 + base, base)
        self.out = nn.Conv2d(base, 3, 1)

    def forward(self, cond, text, mask):
        h1 = self.d1(self.inp(cond))
        h2 = self.d2(F.avg_pool2d(h1, 2))
        m = self.mid(F.avg_pool2d(h2, 2))
        m = self.mid2(self.attn(m, text, mask))
        u = self.u2(torch.cat([F.interpolate(m, scale_factor=2), h2], 1))
        u = self.u1(torch.cat([F.interpolate(u, scale_factor=2), h1], 1))
        return self.out(u)


class Generator:
    """Direct regression of the figure from the conditioning inputs."""

    def __init__(self, net, device="cpu"):
        self.net, self.device = net, device

    def loss(self, x0, cond, text, mask):
        return F.mse_loss(self.net(cond, text, mask), x0)

    @torch.no_grad()
    def sample(self, cond, text, mask, generator=None):
        return self.net(cond, text, mask)
