"""Visual comparison of real vs predicted lithology for a held-out section.

    python -m ms5_ragss.ml.visual --held-out Eemshaven --steps 300 --out ml_visual.png

Trains each model on all other reports, then for one test section hides some wells (targets),
shows the real CPT lithology of all wells (left) and each model's predicted section (+ entropy),
with context wells outlined in black and held-out wells outlined in white.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from ms5_ragss.ml.cpt_lithology import LITH_NAMES, N_LITH
from ms5_ragss.ml.dataset import SectionDataset, collate, make_collate, normalise
from ms5_ragss.ml.train import TEXT_VARIANTS, load_samples, make_model, train
from ms5_ragss.ml.text import TextEmbedder

COLORS = ["#8c564b", "#2ca02c", "#bcbd22", "#ff9f40", "#ffe14d"]  # peat, clay, silt, sand mix, sand
CMAP = ListedColormap(COLORS)


def draw_wells(ax, wells, nrm_free, idx, edge, lw, width):
    for i in idx:
        w = wells[i]
        ax.scatter(np.full_like(w["z"], w["along"]), w["z"], c=w["lith"], cmap=CMAP, vmin=0, vmax=N_LITH - 1,
                   marker="s", s=width, edgecolors=edge, linewidths=lw)


@torch.no_grad()
def predict_grid(model, item, nrm, text_dim, n_x=220, n_z=110):
    xs, zs = torch.linspace(-1, 1, n_x), torch.linspace(-1, 1, n_z)
    gz, gx = torch.meshgrid(zs, xs, indexing="ij")
    q = torch.stack([gx, torch.zeros_like(gx), gz], -1).reshape(-1, 3)
    b = collate([item], text_dim)
    b["q_xyz"], b["q_mask"] = q[None], torch.ones(1, q.size(0), dtype=torch.bool)
    model.eval()
    p = model(b)[0].softmax(-1)[0].reshape(n_z, n_x, -1)
    ent = -(p * p.clamp_min(1e-9).log()).sum(-1)
    extent = [nrm["ac"] - nrm["asc"], nrm["ac"] + nrm["asc"], nrm["zc"] - nrm["zsc"], nrm["zc"] + nrm["zsc"]]
    return p.argmax(-1).numpy(), ent.numpy(), extent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-alignments", default="map_alignments.json")
    ap.add_argument("--cpt-dir", default="cpts")
    ap.add_argument("--docling-dir", default=r"P:\11212711-ragsms5\finegrained_cross_sections\docling")
    ap.add_argument("--cache", default="ml_sections_cache.pkl")
    ap.add_argument("--embedder", default="hash")
    ap.add_argument("--held-out", default="Eemshaven", help="substring of the report name to hold out")
    ap.add_argument("--section", type=int, default=0, help="index among that report's sections")
    ap.add_argument("--models", nargs="+", default=["baseline", "grid_unet", "neural_field", "perceiver"])
    ap.add_argument("--text", default="all", choices=list(TEXT_VARIANTS))
    ap.add_argument("--n-ctx", type=int, default=3)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default="ml_visual.png")
    a = ap.parse_args()

    torch.manual_seed(0)
    emb = TextEmbedder(a.embedder)
    samples = load_samples(a, emb)
    test = [s for s in samples if a.held_out.lower() in s["report"].lower()]
    train_s = [s for s in samples if a.held_out.lower() not in s["report"].lower()]
    sample = test[a.section]
    levels = TEXT_VARIANTS[a.text]
    td = emb.dim

    ds_test = SectionDataset([sample], td, levels, seed=1)
    item = ds_test.get(0, n_ctx=min(a.n_ctx, len(sample["wells"]) - 1))
    nrm = normalise(sample)
    wells = sample["wells"]
    sx = (max(w["along"] for w in wells) - min(w["along"] for w in wells)) / 300.0

    fig, axes = plt.subplots(2, 1 + len(a.models), figsize=(5.2 * (1 + len(a.models)), 7), sharey=True, sharex=True)
    ax = axes[0, 0]
    draw_wells(ax, wells, nrm, range(len(wells)), "none", 0, 60)
    ax.set_title(f"Real CPT lithology (all {len(wells)} wells)\n{sample['fig_id']}")
    axes[1, 0].axis("off")
    axes[1, 0].legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, LITH_NAMES)]
                      + [Patch(facecolor="none", edgecolor="k", label="context well (given)"),
                         Patch(facecolor="none", edgecolor="gray", label="held-out well (truth)")], loc="center")

    for j, name in enumerate(a.models, start=1):
        model = make_model(name, td)
        train(model, SectionDataset(train_s, td, levels, seed=0), make_collate(td), a.steps)
        pred, ent, extent = predict_grid(model, item, nrm, td)
        ax = axes[0, j]
        ax.imshow(pred, origin="lower", extent=extent, cmap=CMAP, vmin=0, vmax=N_LITH - 1, aspect="auto", alpha=0.85)
        draw_wells(ax, wells, nrm, item["tgt_idx"], "white", 0.3, 22)
        draw_wells(ax, wells, nrm, item["ctx_idx"], "black", 0.6, 22)
        ax.set_title(f"{name} - predicted")
        im = axes[1, j].imshow(ent, origin="lower", extent=extent, cmap="magma", aspect="auto")
        draw_wells(axes[1, j], wells, nrm, item["ctx_idx"], "white", 0.3, 15)
        axes[1, j].set_title(f"{name} - entropy")
        fig.colorbar(im, ax=axes[1, j], fraction=0.046)
    for ax in axes[:, 0:1].ravel()[:1]:
        ax.set_ylabel("elevation (m NAP)")
    axes[1, 1].set_ylabel("elevation (m NAP)")
    for ax in axes[1, 1:]:
        ax.set_xlabel("along section (m)")
    axes[0, 0].set_xlabel("along section (m)")
    fig.suptitle(f"Held-out: {sample['report'][:40]} | context wells: {len(item['ctx_idx'])}, "
                 f"hidden: {len(item['tgt_idx'])} | text: {a.text} | steps: {a.steps}")
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("saved", a.out)


if __name__ == "__main__":
    main()
