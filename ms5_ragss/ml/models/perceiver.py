"""
Minimal skeleton: Perceiver-style set encoder + coordinate cross-attention decoder
for predicting lithology along a geological cross-section.

Inputs per site
  - observations: (x, y, z, lithology, source) from CPTs / boreholes, any number
  - optional per-observation text embedding (zeros if none)
  - optional site-level text embeddings (any number)
Output
  - lithology logits at arbitrary query points (x, y, z)

Training = mask whole wells: some wells are context, the rest are targets.
Coordinates must be normalised to roughly [-1, 1] before use.

NOTE: written without being executed in the authoring environment; run the
smoke test (python section_model.py) and fix any shape issues first.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

N_LITH = 5          # number of lithology classes (e.g. Robertson SBT groups)
TEXT_DIM = 32       # dimension of your geology-description embeddings


# ----------------------------------------------------------------- building blocks
class Fourier(nn.Module):
    """Fourier features for coordinates in [-1, 1]."""
    def __init__(self, in_dim=3, n_freq=8):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freq)) * math.pi)
        self.out_dim = in_dim + 2 * in_dim * n_freq

    def forward(self, x):                                  # (..., in_dim)
        xf = (x.unsqueeze(-1) * self.freqs).flatten(-2)    # (..., in_dim * n_freq)
        return torch.cat([x, xf.sin(), xf.cos()], dim=-1)


class CrossBlock(nn.Module):
    """q attends to kv, then MLP. kv_pad_mask: True = ignore (padding)."""
    def __init__(self, d, heads, ff=4):
        super().__init__()
        self.nq, self.nkv, self.nf = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d))

    def forward(self, q, kv, kv_pad_mask=None):
        k = self.nkv(kv)
        a, _ = self.attn(self.nq(q), k, k, key_padding_mask=kv_pad_mask, need_weights=False)
        q = q + a
        return q + self.ff(self.nf(q))


class SelfBlock(nn.Module):
    def __init__(self, d, heads, ff=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.ff(self.n2(x))


# ----------------------------------------------------------------- encoder
class SectionEncoder(nn.Module):
    SRC_CPT, SRC_BOREHOLE, SRC_SITE_TEXT = 0, 1, 2

    def __init__(self, n_lith=N_LITH, text_dim=TEXT_DIM, d=128, n_latents=64,
                 heads=4, depth=3, n_freq=8, z_dim=0):
        super().__init__()
        self.fourier = Fourier(3, n_freq)
        self.pos = nn.Linear(self.fourier.out_dim, d)
        self.lith_emb = nn.Embedding(n_lith, d)
        self.src_emb = nn.Embedding(3, d)
        self.text_proj = nn.Linear(text_dim, d)
        self.latents = nn.Parameter(torch.randn(n_latents, d) * 0.02)
        self.cross = nn.ModuleList([CrossBlock(d, heads) for _ in range(depth)])
        self.selfs = nn.ModuleList([SelfBlock(d, heads) for _ in range(depth)])
        self.z_dim = z_dim
        if z_dim > 0:                                      # optional VAE-style global latent
            self.to_z = nn.Linear(d, 2 * z_dim)
            self.from_z = nn.Linear(z_dim, d)

    def forward(self, b):
        obs = (self.pos(self.fourier(b["obs_xyz"]))
               + self.lith_emb(b["obs_lith"])
               + self.src_emb(b["obs_src"])
               + self.text_proj(b["obs_text"]))            # (B, N, d)
        site = self.text_proj(b["site_text"]) + self.src_emb.weight[self.SRC_SITE_TEXT]
        tokens = torch.cat([obs, site], dim=1)             # (B, N+T, d)
        pad = ~torch.cat([b["obs_mask"], b["site_text_mask"]], dim=1)

        lat = self.latents.unsqueeze(0).expand(tokens.size(0), -1, -1)
        for cross, sa in zip(self.cross, self.selfs):
            lat = sa(cross(lat, tokens, pad))

        kl = lat.new_zeros(())
        if self.z_dim > 0:
            mu, logvar = self.to_z(lat.mean(1)).chunk(2, dim=-1)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
            lat = lat + self.from_z(z).unsqueeze(1)
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return lat, kl


# ----------------------------------------------------------------- decoder
class SectionDecoder(nn.Module):
    def __init__(self, n_lith=N_LITH, d=128, heads=4, depth=2, n_freq=8):
        super().__init__()
        self.fourier = Fourier(3, n_freq)
        self.q_proj = nn.Linear(self.fourier.out_dim, d)
        self.blocks = nn.ModuleList([CrossBlock(d, heads) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_lith))

    def forward(self, q_xyz, lat):
        q = self.q_proj(self.fourier(q_xyz))
        for blk in self.blocks:
            q = blk(q, lat)
        return self.head(q)                                # (B, M, n_lith)


class SectionModel(nn.Module):
    def __init__(self, z_dim=0, n_lith=N_LITH, **kw):
        super().__init__()
        self.enc = SectionEncoder(z_dim=z_dim, n_lith=n_lith, **kw)
        self.dec = SectionDecoder(n_lith=n_lith)

    def forward(self, b):
        lat, kl = self.enc(b)
        return self.dec(b["q_xyz"], lat), kl


def loss_fn(logits, b, kl, beta=1e-3):
    ce = F.cross_entropy(logits.transpose(1, 2), b["q_lith"], reduction="none")
    m = b["q_mask"].float()
    ce = (ce * m).sum() / m.sum()
    acc = ((logits.argmax(-1) == b["q_lith"]).float() * m).sum() / m.sum()
    return ce + beta * kl, ce.item(), acc.item()


# ----------------------------------------------------------------- synthetic data
def make_batch(B=16, n_wells=8, pts=40, n_lith=N_LITH, text_dim=TEXT_DIM):
    """Dipping layered geology. Wells are split into context and target wells."""
    sites = []
    for _ in range(B):
        dip = (torch.rand(()) - 0.5) * 0.6
        thr = torch.sort(torch.rand(n_lith - 1) * 1.6 - 0.8).values
        wx = torch.rand(n_wells) * 2 - 1
        wy = (torch.rand(n_wells) - 0.5) * 0.2
        z = torch.linspace(-1, 1, pts)

        xyz = torch.stack([wx[:, None].expand(-1, pts), wy[:, None].expand(-1, pts),
                           z[None].expand(n_wells, -1)], -1)          # (W, pts, 3)
        s = xyz[..., 2] - dip * xyz[..., 0] - 0.1 * torch.sin(3 * xyz[..., 0])
        lith = torch.bucketize(s.contiguous(), thr)                   # (W, pts)
        src = torch.randint(0, 2, (n_wells,))[:, None].expand(-1, pts)

        n_ctx = int(torch.randint(2, n_wells - 1, ()))
        perm = torch.randperm(n_wells)
        c, t = perm[:n_ctx], perm[n_ctx:]
        text = torch.randn(1, text_dim) * 0.1
        text[0, 0] = dip                    # dummy text that leaks dip -> ablation should show a gain
        sites.append(dict(
            obs_xyz=xyz[c].reshape(-1, 3), obs_lith=lith[c].reshape(-1), obs_src=src[c].reshape(-1),
            q_xyz=xyz[t].reshape(-1, 3), q_lith=lith[t].reshape(-1), site_text=text))
    return collate(sites, text_dim)


def collate(sites, text_dim=TEXT_DIM):
    """Pad variable-length sites into one batch with masks."""
    B = len(sites)
    N = max(s["obs_xyz"].size(0) for s in sites)
    M = max(s["q_xyz"].size(0) for s in sites)
    T = max(s["site_text"].size(0) for s in sites)
    b = dict(
        obs_xyz=torch.zeros(B, N, 3), obs_lith=torch.zeros(B, N, dtype=torch.long),
        obs_src=torch.zeros(B, N, dtype=torch.long), obs_text=torch.zeros(B, N, text_dim),
        obs_mask=torch.zeros(B, N, dtype=torch.bool),
        site_text=torch.zeros(B, T, text_dim), site_text_mask=torch.zeros(B, T, dtype=torch.bool),
        q_xyz=torch.zeros(B, M, 3), q_lith=torch.zeros(B, M, dtype=torch.long),
        q_mask=torch.zeros(B, M, dtype=torch.bool))
    for i, s in enumerate(sites):
        n, m, t = s["obs_xyz"].size(0), s["q_xyz"].size(0), s["site_text"].size(0)
        b["obs_xyz"][i, :n], b["obs_lith"][i, :n] = s["obs_xyz"], s["obs_lith"]
        b["obs_src"][i, :n], b["obs_mask"][i, :n] = s["obs_src"], True
        b["q_xyz"][i, :m], b["q_lith"][i, :m], b["q_mask"][i, :m] = s["q_xyz"], s["q_lith"], True
        b["site_text"][i, :t], b["site_text_mask"][i, :t] = s["site_text"], True
    return b


# ----------------------------------------------------------------- inference
@torch.no_grad()
def predict_section(model, b, i=0, nx=200, nz=100, y=0.0):
    """Render one site's section: returns probs of shape (nz, nx, n_lith)."""
    model.eval()
    one = {k: v[i:i + 1] for k, v in b.items()}
    lat, _ = model.enc(one)
    xs, zs = torch.linspace(-1, 1, nx), torch.linspace(-1, 1, nz)
    gz, gx = torch.meshgrid(zs, xs, indexing="ij")
    q = torch.stack([gx, torch.full_like(gx, y), gz], -1).reshape(1, -1, 3)
    probs = model.dec(q, lat).softmax(-1).reshape(nz, nx, -1)
    return probs


def plot_section(probs, b=None, i=0, path="section.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    ax[0].imshow(probs.argmax(-1), origin="lower", extent=[-1, 1, -1, 1], cmap="tab10", vmin=0, vmax=9)
    ax[0].set_title("Most likely lithology")
    ax[1].imshow(-(probs * probs.clamp_min(1e-9).log()).sum(-1), origin="lower",
                 extent=[-1, 1, -1, 1], cmap="magma")
    ax[1].set_title("Entropy (uncertainty)")
    if b is not None:                                      # overlay context wells
        m = b["obs_mask"][i]
        for a in ax:
            a.scatter(b["obs_xyz"][i][m][:, 0], b["obs_xyz"][i][m][:, 2], s=2, c="w")
    for a in ax:
        a.set_xlabel("x (along section)")
    ax[0].set_ylabel("z (depth)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# ----------------------------------------------------------------- smoke test
if __name__ == "__main__":
    torch.manual_seed(0)
    model = SectionModel(z_dim=0)          # set z_dim=16 to try the VAE-style latent
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for step in range(1, 501):
        b = make_batch()
        model.train()
        logits, kl = model(b)
        loss, ce, acc = loss_fn(logits, b, kl)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"step {step:4d}  ce {ce:.3f}  held-out-well acc {acc:.3f}")

    b = make_batch(B=1)
    plot_section(predict_section(model, b), b)
    print("saved section.png")
