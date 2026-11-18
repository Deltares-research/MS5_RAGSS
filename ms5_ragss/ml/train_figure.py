"""Train the figure generator on N-1 section figures and generate the held-out one.

python -m ms5_ragss.ml.train_figure --holdout 9 --steps 3000
Input per section: text embeddings + list of [x_pixel, y, z_nap, lithology]; output: the section figure.
"""
import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cpt_lithology import N_LITH
from figure_data import N_COND, attach_surfaces, build_figure_samples, cond_raster
from models.diffusion import FigureUNet, Generator
from text import TextEmbedder, attach_descriptions

DOCLING = os.environ.get("MS5_DOCLING_DIR", "docling")


def tensors(samples, dim):
    """Images, well rasters and the description-sentence tokens (padded) with their mask."""
    img = torch.tensor(np.stack([s["image"] for s in samples])).permute(0, 3, 1, 2).float() / 127.5 - 1
    cond = torch.tensor(np.stack([cond_raster(s) for s in samples]))
    n_tok = max(max(len(s["tokens"]) for s in samples), 1)
    text = torch.zeros(len(samples), n_tok, dim)
    mask = torch.zeros(len(samples), n_tok, dtype=torch.bool)
    for i, s in enumerate(samples):
        n = len(s["tokens"])
        text[i, :n] = torch.tensor(s["tokens"])
        mask[i, :n] = True
    return img, cond, text, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=int, default=None,
                    help="index of a section to hold out; default: none, train on every section/CPT")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--embedder", default="hash")
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--no-surfaces", action="store_true", help="do not download the DTM / bathymetry")
    ap.add_argument("--out", default="ml_figure.png")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-root", default=os.environ.get("MS5_DATA_ROOT", "."),
                    help="folder containing linked_section_cpt_images/, map_alignments.json, cpts/")
    ap.add_argument("--descriptions", default=None,
                    help="section_descriptions.json (default: <data-root>/section_descriptions.json)")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    print("device:", dev)
    torch.manual_seed(0)
    os.environ["MS5_DATA_ROOT"] = a.data_root
    root = a.data_root
    S = build_figure_samples(f"{root}/map_alignments.json", f"{root}/cpts")
    emb = TextEmbedder(a.embedder)
    attach_descriptions(S, a.descriptions or f"{root}/section_descriptions.json", emb)
    attach_surfaces(S, offline=a.no_surfaces)
    img, cond, text, mask = (t.to(dev) for t in tensors(S, emb.dim))
    if a.no_text:
        text.zero_()
        mask.zero_()
    h = None if a.holdout is None else a.holdout % len(S)
    tr = [i for i in range(len(S)) if i != h]
    print(f"{len(S)} sections; holdout {S[h]['key'] if h is not None else 'none (train on all)'}; train {len(tr)}")
    print("text tokens (description sentences) per section:", [len(s["tokens"]) for s in S],
          "| source:", [s["description_source"] for s in S])
    net = FigureUNet(cond_ch=N_COND, text_dim=emb.dim).to(dev)
    dif = Generator(net, device=dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-4)
    t0 = time.time()
    for step in range(a.steps):
        idx = np.random.choice(tr, a.batch)
        x, c, tx, mk = img[idx], cond[idx], text[idx], mask[idx]
        if np.random.rand() < 0.5:   # horizontal flip of image and wells together
            x, c = x.flip(-1), c.flip(-1)
        loss = dif.loss(x, c, tx, mk)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(step, f"{loss.item():.4f}", f"{time.time() - t0:.0f}s", flush=True)
    net.eval()
    g = None
    show = [h] if h is not None else list(range(len(S)))
    gens = dif.sample(cond[show], text[show], mask[show], g).clamp(-1, 1).cpu()
    img, cond = img.cpu(), cond.cpu()
    to = lambda t: ((t + 1) / 2).permute(1, 2, 0).numpy()
    fig, ax = plt.subplots(len(show), 3, figsize=(18, 4.5 * len(show)), squeeze=False)
    metrics = []
    for r, (i, gen) in enumerate(zip(show, gens)):
        real = img[i]
        mse = ((gen - real) ** 2).mean().item() / 4
        psnr = float(-10 * np.log10(mse))
        base = ((img[tr].mean(0) - real) ** 2).mean().item() / 4
        metrics.append(dict(key=list(S[i]["key"]), heldout=i == h, mse=mse, psnr=psnr, mean_image_mse=base))
        print(S[i]["key"], f"MSE {mse:.4f} PSNR {psnr:.1f} dB, mean-image MSE {base:.4f}")
        ax[r, 0].imshow(to(real)); ax[r, 0].set_title(f"real {S[i]['key'][1]}")
        ax[r, 1].imshow(to(gen)); ax[r, 1].set_title(f"generated (PSNR {psnr:.1f} dB)")
        ax[r, 2].imshow(to(real) * 0.4 + 0.6)
        for k, col in ((N_LITH + 1, "tab:green"), (N_LITH + 2, "tab:blue")):   # below-DTM / below-bed edges
            m = cond[i, k].numpy()
            top = np.where(m.any(0), m.argmax(0), np.nan)
            ax[r, 2].plot(top, color=col, lw=1.5)
        ys, xs = np.nonzero(cond[i, N_LITH].numpy())
        ax[r, 2].scatter(xs, ys, c=cond[i, :N_LITH].argmax(0).numpy()[ys, xs], cmap="tab10", s=4, vmin=0, vmax=9)
        ax[r, 2].set_title("input: CPT lithology, DTM (green), bathymetry (blue)")
    for x in ax.ravel():
        x.axis("off")
    fig.tight_layout()
    fig.savefig(a.out, dpi=90)
    json.dump(dict(steps=a.steps, sections=metrics), open(a.out.replace(".png", ".json"), "w"))


if __name__ == "__main__":
    main()
