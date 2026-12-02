"""Model B: grid U-Net inpainting conditioned on text (the practical core of the gemini diffusion sketch).

Context wells are rasterised (differentiable-free splat) onto an (x, z) grid as lithology one-hot + occupancy
channels; a small U-Net with text cross-attention fills the grid with class logits; queries are read with
bilinear sampling. Same interface as the other models: forward(batch) -> (logits, kl).
A diffusion head can later wrap this U-Net (add noisy-grid input channels and a timestep embedding).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def splat(xyz, lith, mask, n_lith, H, W):
    """Rasterise observations into (B, n_lith + 1, H, W): one-hot lithology and occupancy."""
    B, N, _ = xyz.shape
    ix = ((xyz[..., 0] + 1) / 2 * (W - 1)).round().long().clamp(0, W - 1)
    iz = ((xyz[..., 2] + 1) / 2 * (H - 1)).round().long().clamp(0, H - 1)
    grid = xyz.new_zeros(B, n_lith + 1, H, W)
    b_idx = torch.arange(B, device=xyz.device)[:, None].expand(B, N)
    m = mask.float()
    grid.index_put_((b_idx, lith, iz, ix), m, accumulate=True)
    grid.index_put_((b_idx, torch.full_like(lith, n_lith), iz, ix), m, accumulate=True)
    return grid.clamp(max=1.0)


class GridUNet(nn.Module):
    def __init__(self, n_lith=5, text_dim=32, d=64, grid=(64, 64), heads=4):
        super().__init__()
        self.n_lith, self.grid = n_lith, grid
        c = n_lith + 1
        self.enc1 = nn.Sequential(nn.Conv2d(c, d, 3, padding=1), nn.GELU(), nn.Conv2d(d, d, 3, padding=1), nn.GELU())
        self.enc2 = nn.Sequential(nn.Conv2d(d, 2 * d, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(2 * d, 2 * d, 3, padding=1), nn.GELU())
        self.enc3 = nn.Sequential(nn.Conv2d(2 * d, 2 * d, 3, stride=2, padding=1), nn.GELU())
        self.text = nn.Linear(text_dim, 2 * d)
        self.attn = nn.MultiheadAttention(2 * d, heads, batch_first=True)
        self.up2 = nn.ConvTranspose2d(2 * d, 2 * d, 4, stride=2, padding=1)
        self.dec2 = nn.Sequential(nn.Conv2d(4 * d, 2 * d, 3, padding=1), nn.GELU())
        self.up1 = nn.ConvTranspose2d(2 * d, d, 4, stride=2, padding=1)
        self.dec1 = nn.Sequential(nn.Conv2d(2 * d, d, 3, padding=1), nn.GELU(), nn.Conv2d(d, n_lith, 1))

    def forward(self, b):
        H, W = self.grid
        g = splat(b["obs_xyz"], b["obs_lith"], b["obs_mask"], self.n_lith, H, W)
        # dilate sparse wells laterally so the U-Net sees a continuous signal
        g = torch.maximum(g, F.max_pool2d(g, (1, 5), stride=1, padding=(0, 2)) * 0.5)
        e1 = self.enc1(g)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        B, C, h, w = e3.shape
        t = self.text(b["site_text"])
        flat = e3.flatten(2).transpose(1, 2)
        a, _ = self.attn(flat, t, t, key_padding_mask=~b["site_text_mask"], need_weights=False)
        a = torch.where(b["site_text_mask"].any(1)[:, None, None], a, torch.zeros_like(a))
        e3 = e3 + a.transpose(1, 2).reshape(B, C, h, w)
        d2 = self.dec2(torch.cat([self.up2(e3), e2], 1))
        out = self.dec1(torch.cat([self.up1(d2), e1], 1))              # (B, n_lith, H, W)
        q = b["q_xyz"][..., [0, 2]].unsqueeze(2)                        # (B, M, 1, 2) as (x, z)
        samp = F.grid_sample(out, q, align_corners=True, padding_mode="border")
        return samp.squeeze(-1).transpose(1, 2), out.new_zeros(())    # (B, M, n_lith)
