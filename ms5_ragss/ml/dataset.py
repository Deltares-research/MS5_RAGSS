"""PyTorch dataset: sections -> batches compatible with the section models (obs_*, site_text*, q_*)."""
import numpy as np
import torch
from torch.utils.data import Dataset

SRC_CPT = 0


def normalise(sample, pad=0.05):
    """Per-section normalisation of along-section distance, offset and elevation to ~[-1, 1]."""
    wells = sample["wells"]
    a = np.concatenate([[w["along"]] for w in wells])
    zmin = min(w["z"].min() for w in wells)
    zmax = max(w["z"].max() for w in wells)
    ac, asc = (a.max() + a.min()) / 2, max((a.max() - a.min()) / 2, 1.0) * (1 + pad)
    zc, zsc = (zmax + zmin) / 2, max((zmax - zmin) / 2, 1.0) * (1 + pad)
    return dict(ac=ac, asc=asc, zc=zc, zsc=zsc)


def well_xyz(w, nrm):
    x = np.full_like(w["z"], (w["along"] - nrm["ac"]) / nrm["asc"])
    y = np.full_like(w["z"], w["offset"] / nrm["asc"])
    z = (w["z"] - nrm["zc"]) / nrm["zsc"]
    return torch.tensor(np.stack([x, y, z], -1), dtype=torch.float32)


class SectionDataset(Dataset):
    """One item = one random context/target well split of a section.

    text_levels selects which geology text levels feed `site_text` (subset of section/site/unit);
    an empty tuple gives the no-text ablation.
    """

    def __init__(self, samples, text_dim, text_levels=("section", "site", "unit"),
                 max_text=12, n_ctx_range=(2, None), seed=None, epoch_len=None, max_q_per_well=80):
        self.samples, self.text_dim = samples, text_dim
        self.levels, self.max_text = text_levels, max_text
        self.n_ctx_range, self.max_q = n_ctx_range, max_q_per_well
        self.epoch_len = epoch_len or len(samples)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.epoch_len

    def site_text(self, s):
        arrs = [s["text"][lv] for lv in self.levels if lv in s.get("text", {}) and len(s["text"][lv])]
        if not arrs:
            return torch.zeros(1, self.text_dim)
        t = np.concatenate(arrs)[: self.max_text]
        return torch.tensor(t, dtype=torch.float32)

    def get(self, idx, n_ctx=None):
        s = self.samples[idx % len(self.samples)]
        nrm = normalise(s)
        W = len(s["wells"])
        lo, hi = self.n_ctx_range
        hi = min(hi or W - 1, W - 1)
        k = n_ctx if n_ctx is not None else int(self.rng.integers(max(1, min(lo, hi)), hi + 1))
        perm = self.rng.permutation(W)
        ctx, tgt = perm[:k], perm[k:]
        cat = lambda ws, f: torch.cat([f(s["wells"][i]) for i in ws])
        obs_xyz = cat(ctx, lambda w: well_xyz(w, nrm))
        obs_lith = cat(ctx, lambda w: torch.tensor(w["lith"], dtype=torch.long))
        q_xyz, q_lith = [], []
        for i in tgt:
            xyz, lith = well_xyz(s["wells"][i], nrm), torch.tensor(s["wells"][i]["lith"], dtype=torch.long)
            if len(lith) > self.max_q:
                sel = torch.tensor(np.sort(self.rng.choice(len(lith), self.max_q, replace=False)))
                xyz, lith = xyz[sel], lith[sel]
            q_xyz.append(xyz), q_lith.append(lith)
        return dict(
            obs_xyz=obs_xyz, obs_lith=obs_lith, obs_src=torch.full_like(obs_lith, SRC_CPT),
            q_xyz=torch.cat(q_xyz), q_lith=torch.cat(q_lith), site_text=self.site_text(s),
            report=s["report"], fig_id=s["fig_id"], ctx_idx=list(map(int, ctx)), tgt_idx=list(map(int, tgt)),
        )

    def __getitem__(self, idx):
        return self.get(idx)


def collate(items, text_dim):
    """Pad variable-length items into one batch with masks (same keys as section_model.collate)."""
    B = len(items)
    N = max(i["obs_xyz"].size(0) for i in items)
    M = max(i["q_xyz"].size(0) for i in items)
    T = max(i["site_text"].size(0) for i in items)
    b = dict(
        obs_xyz=torch.zeros(B, N, 3), obs_lith=torch.zeros(B, N, dtype=torch.long),
        obs_src=torch.zeros(B, N, dtype=torch.long), obs_text=torch.zeros(B, N, text_dim),
        obs_mask=torch.zeros(B, N, dtype=torch.bool),
        site_text=torch.zeros(B, T, text_dim), site_text_mask=torch.zeros(B, T, dtype=torch.bool),
        q_xyz=torch.zeros(B, M, 3), q_lith=torch.zeros(B, M, dtype=torch.long),
        q_mask=torch.zeros(B, M, dtype=torch.bool))
    for k, s in enumerate(items):
        n, m, t = s["obs_xyz"].size(0), s["q_xyz"].size(0), s["site_text"].size(0)
        b["obs_xyz"][k, :n], b["obs_lith"][k, :n] = s["obs_xyz"], s["obs_lith"]
        b["obs_src"][k, :n], b["obs_mask"][k, :n] = s["obs_src"], True
        b["q_xyz"][k, :m], b["q_lith"][k, :m], b["q_mask"][k, :m] = s["q_xyz"], s["q_lith"], True
        b["site_text"][k, :t], b["site_text_mask"][k, :t] = s["site_text"], True
    return b


def make_collate(text_dim):
    return lambda items: collate(items, text_dim)


def leave_one_report_out(samples):
    """Yield (held_out_report, train_samples, test_samples) - no well/section leakage across reports."""
    for rep in sorted({s["report"] for s in samples}):
        yield rep, [s for s in samples if s["report"] != rep], [s for s in samples if s["report"] == rep]
