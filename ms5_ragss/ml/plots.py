"""Plots for model comparison.

    python -m ms5_ragss.ml.plots --results ml_results.json --out ml_comparison.png
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

METRICS = [("acc", "Accuracy (higher better)"), ("miou", "mIoU (higher better)"),
           ("nll", "NLL (lower better)"), ("entropy", "Mean entropy (uncertainty)")]


def plot_comparison(results_path, out):
    df = pd.DataFrame(json.loads(open(results_path).read()))
    df["variant"] = df["model"] + "/" + df["text"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    for j, (m, title) in enumerate(METRICS):
        mean = df.groupby("variant")[m].mean().sort_index()
        axes[0, j].barh(mean.index, mean.values)
        axes[0, j].set_title(title)
        piv = df.pivot_table(index="held_out", columns="variant", values=m)
        for c in piv.columns:
            axes[1, j].plot(range(len(piv)), piv[c], "o-", label=c)
        axes[1, j].set_xticks(range(len(piv)))
        axes[1, j].set_xticklabels([h[14:22] for h in piv.index], rotation=45)
        axes[1, j].set_title(f"{m} per held-out report")
    axes[1, 3].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


@torch.no_grad()
def plot_section(models, dataset, idx, out, n_ctx=None, n_x=150, n_z=80):
    """Predicted lithology section for one sample: ground-truth wells vs. each model's prediction."""
    item = dataset.get(idx, n_ctx=n_ctx)
    from ms5_ragss.ml.dataset import collate

    b = collate([item], dataset.text_dim)
    xs, zs = torch.linspace(-1, 1, n_x), torch.linspace(-1, 1, n_z)
    gz, gx = torch.meshgrid(zs, xs, indexing="ij")
    q = torch.stack([gx, torch.zeros_like(gx), gz], -1).reshape(1, -1, 3)
    b["q_xyz"], b["q_mask"] = q, torch.ones(1, q.size(1), dtype=torch.bool)
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), sharey=True, squeeze=False)
    for ax, (name, model) in zip(axes[0], models.items()):
        model.eval()
        pred = model(b)[0].argmax(-1).reshape(n_z, n_x)
        ax.imshow(pred, origin="lower", extent=[-1, 1, -1, 1], cmap="tab10", vmin=0, vmax=9, aspect="auto")
        ax.scatter(item["obs_xyz"][:, 0], item["obs_xyz"][:, 2], c=item["obs_lith"], cmap="tab10", vmin=0, vmax=9,
                   s=8, edgecolors="w", linewidths=0.3)
        ax.set_title(name)
        ax.set_xlabel("along section (norm.)")
    axes[0, 0].set_ylabel("elevation (norm.)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="ml_results.json")
    ap.add_argument("--out", default="ml_comparison.png")
    a = ap.parse_args()
    plot_comparison(a.results, a.out)
