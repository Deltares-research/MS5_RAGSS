import numpy as np
import torch

from ms5_ragss.ml.cpt_lithology import N_LITH, cpt_to_profile, robertson_ic, ic_to_class
from ms5_ragss.ml.dataset import SectionDataset, collate
from ms5_ragss.ml.models.baseline import KernelBaseline
from ms5_ragss.ml.models.grid_unet import GridUNet
from ms5_ragss.ml.models.neural_field import NeuralFieldModel
from ms5_ragss.ml.models.perceiver import SectionModel
from ms5_ragss.ml.sections import project_wells

TEXT_DIM = 8


def fake_samples(n=3, wells=5, pts=30):
    out = []
    for i in range(n):
        ws = []
        for j in range(wells):
            z = np.linspace(2, -12, pts)
            ws.append(dict(name=f"w{j}", along=j * 100.0, offset=0.0, z=z, lith=(z < -3).astype(int) + (z < -8)))
        out.append(dict(report="r", fig_id=str(i), wells=ws,
                        text={"section": np.random.rand(2, TEXT_DIM).astype("float32"),
                              "site": np.zeros((0, TEXT_DIM), "float32"), "unit": np.zeros((0, TEXT_DIM), "float32")}))
    return out


def test_ic_classes_order():
    depth = np.array([5.0, 5.0])
    ic = robertson_ic(depth, np.array([20.0, 0.3]), np.array([0.5, 4.0]))
    cls = ic_to_class(ic)
    assert cls[0] < cls[1]  # dense sand -> low class, soft clay -> high class


def test_cpt_profile_shapes():
    cpt = dict(surface=1.0, depth=np.linspace(0.1, 10, 100), qc=np.full(100, 5.0), rf=np.full(100, 1.0))
    z, c = cpt_to_profile(cpt, 0.5)
    assert len(z) == len(c) and c.max() < N_LITH


def test_projection_orders_wells():
    along, offset, az = project_wells([[0, 0], [100, 0], [200, 1]])
    assert np.all(np.diff(along) > 0) and abs(az - 90) < 5


def test_models_forward():
    ds = SectionDataset(fake_samples(), TEXT_DIM, seed=0)
    b = collate([ds.get(i) for i in range(3)], TEXT_DIM)
    models = [SectionModel(n_lith=N_LITH, text_dim=TEXT_DIM), NeuralFieldModel(n_lith=N_LITH, text_dim=TEXT_DIM),
              GridUNet(n_lith=N_LITH, text_dim=TEXT_DIM), KernelBaseline(n_lith=N_LITH)]
    for m in models:
        logits, _ = m(b)
        assert logits.shape == (*b["q_lith"].shape, N_LITH)
        assert torch.isfinite(logits).all()
