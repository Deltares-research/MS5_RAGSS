"""Non-neural baseline: Gaussian-kernel interpolation of observed lithology (soft nearest wells)."""
import torch


class KernelBaseline:
    """Predicts class probabilities at query points from context observations.

    Anisotropic kernel: lateral length scale lx (wells are far apart), vertical scale lz (layers are thin).
    """

    def __init__(self, n_lith=5, lx=0.5, lz=0.03):
        self.n_lith, self.lx, self.lz = n_lith, lx, lz

    @torch.no_grad()
    def __call__(self, b):
        q, o = b["q_xyz"], b["obs_xyz"]
        dx = (q[:, :, None, 0] - o[:, None, :, 0]) / self.lx
        dz = (q[:, :, None, 2] - o[:, None, :, 2]) / self.lz
        w = torch.exp(-(dx ** 2 + dz ** 2))
        w = w * b["obs_mask"][:, None, :].float()
        onehot = torch.nn.functional.one_hot(b["obs_lith"], self.n_lith).float()
        votes = torch.einsum("bqn,bnk->bqk", w, onehot) + 1e-3  # small prior avoids empty votes
        probs = votes / votes.sum(-1, keepdim=True)
        return probs.log(), torch.zeros(())

    def eval(self):
        return self

    def train(self, *_):
        return self
