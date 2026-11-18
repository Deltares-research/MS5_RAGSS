"""Train and compare models with leave-one-report-out evaluation.

Usage:
    python -m ms5_ragss.ml.train --map-alignments map_alignments.json --cpt-dir cpts \
        --docling-dir P:/.../docling --steps 300 --models baseline perceiver neural_field grid_unet
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ms5_ragss.ml.cpt_lithology import N_LITH
from ms5_ragss.ml.dataset import SectionDataset, leave_one_report_out, make_collate
from ms5_ragss.ml.models.baseline import KernelBaseline
from ms5_ragss.ml.models.grid_unet import GridUNet
from ms5_ragss.ml.models.neural_field import NeuralFieldModel
from ms5_ragss.ml.models.perceiver import SectionModel
from ms5_ragss.ml.sections import build_sections
from ms5_ragss.ml.text import TextEmbedder, attach_text

TEXT_VARIANTS = {"none": (), "section": ("section",), "all": ("section", "site", "unit")}


def make_model(name, text_dim):
    if name == "perceiver":
        return SectionModel(n_lith=N_LITH, text_dim=text_dim)
    if name == "neural_field":
        return NeuralFieldModel(n_lith=N_LITH, text_dim=text_dim)
    if name == "grid_unet":
        return GridUNet(n_lith=N_LITH, text_dim=text_dim)
    if name == "baseline":
        return KernelBaseline(n_lith=N_LITH)
    raise ValueError(name)


def loss_fn(logits, b):
    ce = F.cross_entropy(logits.transpose(1, 2), b["q_lith"], reduction="none")
    m = b["q_mask"].float()
    return (ce * m).sum() / m.sum()


@torch.no_grad()
def metrics(logits, b, n_lith=N_LITH):
    m = b["q_mask"]
    pred, tgt = logits.argmax(-1)[m], b["q_lith"][m]
    probs = logits.softmax(-1)[m]
    ious = []
    for c in range(n_lith):
        inter = ((pred == c) & (tgt == c)).sum().item()
        union = ((pred == c) | (tgt == c)).sum().item()
        if union:
            ious.append(inter / union)
    ent = -(probs * probs.clamp_min(1e-9).log()).sum(-1).mean().item()
    return dict(acc=(pred == tgt).float().mean().item(), miou=float(np.mean(ious)),
                nll=F.cross_entropy(logits[m], tgt).item(), entropy=ent)


def train(model, ds, collate, steps, bs=8, lr=3e-4):
    if isinstance(model, KernelBaseline):
        return
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    model.train()
    for step in range(1, steps + 1):
        b = collate([ds.get(int(ds.rng.integers(len(ds.samples)))) for _ in range(bs)])
        logits, kl = model(b)
        loss = loss_fn(logits, b) + 1e-3 * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


@torch.no_grad()
def evaluate(model, test, text_dim, levels, n_ctx=None, repeats=10, seed=0):
    ds = SectionDataset(test, text_dim, levels, seed=seed)
    collate = make_collate(text_dim)
    model.eval()
    rows = []
    for _ in range(repeats):
        for i in range(len(test)):
            if len(test[i]["wells"]) <= (n_ctx or 2):
                continue
            b = collate([ds.get(i, n_ctx=n_ctx)])
            rows.append(metrics(model(b)[0], b))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}


def load_samples(args, embedder):
    cache = Path(args.cache)
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    samples, _ = build_sections(args.map_alignments, args.cpt_dir)
    attach_text(samples, args.docling_dir, embedder)
    cache.write_bytes(pickle.dumps(samples))
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-alignments", default="map_alignments.json")
    ap.add_argument("--cpt-dir", default="cpts")
    ap.add_argument("--docling-dir", default=r"P:\11212711-ragsms5\finegrained_cross_sections\docling")
    ap.add_argument("--cache", default="ml_sections_cache.pkl")
    ap.add_argument("--models", nargs="+", default=["baseline", "perceiver", "neural_field", "grid_unet"])
    ap.add_argument("--text", nargs="+", default=["none", "all"], choices=list(TEXT_VARIANTS))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--embedder", default="intfloat/multilingual-e5-large", help="'hash' = offline fallback")
    ap.add_argument("--out", default="ml_results.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    embedder = TextEmbedder(args.embedder)
    samples = load_samples(args, embedder)
    text_dim = embedder.dim
    print(f"{len(samples)} sections, {len({s['report'] for s in samples})} reports, text_dim={text_dim}")
    results = []
    for held_out, train_s, test_s in leave_one_report_out(samples):
        if not test_s or len(train_s) < 2:
            continue
        for name in args.models:
            for tv in (["none"] if name == "baseline" else args.text):
                levels = TEXT_VARIANTS[tv]
                model = make_model(name, text_dim)
                ds = SectionDataset(train_s, text_dim, levels, seed=0)
                train(model, ds, make_collate(text_dim), args.steps)
                res = evaluate(model, test_s, text_dim, levels)
                res.update(model=name, text=tv, held_out=held_out[:30])
                print(res)
                results.append(res)
    Path(args.out).write_text(json.dumps(results, indent=1))
    import pandas as pd

    df = pd.DataFrame(results)
    print(df.groupby(["model", "text"])[["acc", "miou", "nll", "entropy"]].mean().round(3))


if __name__ == "__main__":
    main()
