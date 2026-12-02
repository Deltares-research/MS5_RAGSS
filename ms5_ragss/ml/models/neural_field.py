"""Model C: conditional neural field.

A permutation-invariant DeepSets encoder pools observed wells and geology text into one latent code;
a coordinate network (sine activations) is FiLM-modulated by that code and outputs lithology logits at
any (x, y, z). Same interface as the Perceiver model: forward(batch) -> (logits, kl).
"""
import math

import torch
import torch.nn as nn

from ms5_ragss.ml.models.perceiver import Fourier


class FiLMSine(nn.Module):
    def __init__(self, d_in, d_out, d_latent, w0=1.0):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        self.film = nn.Linear(d_latent, 2 * d_out)
        self.w0 = w0
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h, z):
        gamma, beta = self.film(z).chunk(2, dim=-1)
        return torch.sin(self.w0 * (1 + gamma.unsqueeze(1)) * self.lin(h) + beta.unsqueeze(1))


class NeuralFieldModel(nn.Module):
    def __init__(self, n_lith=5, text_dim=32, d=128, d_latent=128, depth=4, n_freq=6, z_dim=0):
        super().__init__()
        self.fourier = Fourier(3, n_freq)
        self.obs_mlp = nn.Sequential(
            nn.Linear(self.fourier.out_dim + n_lith, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.text_mlp = nn.Sequential(nn.Linear(text_dim, d), nn.GELU(), nn.Linear(d, d))
        self.n_lith = n_lith
        self.to_latent = nn.Sequential(nn.Linear(3 * d, d_latent), nn.GELU(), nn.Linear(d_latent, d_latent))
        self.inp = nn.Linear(self.fourier.out_dim, d)
        self.layers = nn.ModuleList([FiLMSine(d, d, d_latent) for _ in range(depth)])
        self.head = nn.Linear(d, n_lith)

    @staticmethod
    def _masked_mean_max(h, mask):
        m = mask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
        mx = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
        mx = torch.where(mask.any(1, keepdim=True), mx, torch.zeros_like(mx))
        return mean, mx

    def forward(self, b):
        onehot = torch.nn.functional.one_hot(b["obs_lith"], self.n_lith).float()
        obs = self.obs_mlp(torch.cat([self.fourier(b["obs_xyz"]), onehot], -1))
        mean, mx = self._masked_mean_max(obs, b["obs_mask"])
        t_mean, _ = self._masked_mean_max(self.text_mlp(b["site_text"]), b["site_text_mask"])
        z = self.to_latent(torch.cat([mean, mx, t_mean], -1))
        h = torch.sin(self.inp(self.fourier(b["q_xyz"])))
        for layer in self.layers:
            h = layer(h, z)
        return self.head(h), z.new_zeros(())
