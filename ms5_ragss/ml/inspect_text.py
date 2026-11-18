"""Print/save the LLM description and sentence embeddings of every section.

From ms5_ragss/ml: python inspect_text.py --data-root <folder> [--embedder hash|<model>] [--out text_embeddings.npz]
"""
import argparse
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figure_data import build_figure_samples
from text import TextEmbedder, attach_descriptions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.environ.get("MS5_DATA_ROOT", "."))
    ap.add_argument("--descriptions", default=None)
    ap.add_argument("--embedder", default="hash")
    ap.add_argument("--out", default="text_embeddings.npz")
    ap.add_argument("--plot", default="text_embeddings.png")
    a = ap.parse_args()
    root = a.data_root
    os.environ["MS5_DATA_ROOT"] = root
    S = build_figure_samples(f"{root}/map_alignments.json", f"{root}/cpts")
    emb = TextEmbedder(a.embedder)
    attach_descriptions(S, a.descriptions or f"{root}/section_descriptions.json", emb)

    for i, s in enumerate(S):
        print(f"\n=== [{i}] {s['key']} | source: {s['description_source']} | tokens {s['tokens'].shape}")
        print(s["description"] or "(none)")
        for j, (sent, v) in enumerate(zip(s["sentences"], s["tokens"])):
            print(f"  s{j}: {sent[:90]!r}  |v|={np.linalg.norm(v):.2f}  v[:5]={np.round(v[:5], 3)}")

    # one mean-pooled vector per section, to compare sections
    M = np.stack([s["tokens"].mean(0) if len(s["tokens"]) else np.zeros(emb.dim, np.float32) for s in S])
    Mn = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    sim = Mn @ Mn.T
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(sim, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_title("cosine similarity of mean description embeddings")
    fig.colorbar(im)
    fig.savefig(a.plot, dpi=120, bbox_inches="tight")
    np.savez(a.out, keys=np.array([s["key"] for s in S]), descriptions=np.array([s["description"] for s in S]),
             mean_embeddings=M, **{f"tokens_{i}": s["tokens"] for i, s in enumerate(S)})
    print(f"\nsaved {a.out} and {a.plot}")


if __name__ == "__main__":
    main()
