"""Draw the architecture figure: python plot_model_schema.py  ->  figure_model_schema.png"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, ORANGE, PURPLE, GREEN = "#dae8f5", "#fde7c8", "#e9e0f2", "#d5eed4"


def box(ax, x, y, w, h, text, color, bold=False, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=color, ec="#333", lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(ax, p, q, style="-", color="#333", label=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.6,
                                 linestyle=style, color=color))
    if label:
        ax.text((p[0] + q[0]) / 2 + 0.1, (p[1] + q[1]) / 2, label, fontsize=8.5, color="#555", va="center")


def main(out="figure_model_schema.png"):
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.text(8, 7.6, "Conditional generator: CPT lithology + DTM / bathymetry + section description  ->  cross-section figure",
            ha="center", fontsize=14, fontweight="bold")
    ax.text(0.2, 6.9, "INPUTS", fontsize=12, fontweight="bold")
    ax.text(4.3, 6.9, "FigureUNet", fontsize=12, fontweight="bold")
    ax.text(4.3, 2.55, "OUTPUT", fontsize=12, fontweight="bold")

    box(ax, 0.2, 4.7, 3.4, 1.6, "CPT points [x_pixel, y, z, lith]\nx: label box on figure\nz: axis calibration", BLUE, fs=9)
    box(ax, 0.2, 2.6, 3.4, 1.6, "Well raster  cond\n6 x 64 x 128\n5 lithology columns\n+ occupancy channel", BLUE)
    box(ax, 0.2, 0.5, 3.4, 1.6, "DTM / bathymetry\nbelow-DTM and below-bed\nedge channels (in cond)", BLUE, fs=9)

    box(ax, 4.3, 4.9, 2.6, 1.6, "Conv3x3\n6 -> 48 ch\n64 x 128", ORANGE)
    box(ax, 7.2, 4.9, 2.6, 1.6, "Down1: Block(48)\n64 x 128\nthen AvgPool /2", ORANGE)
    box(ax, 10.1, 4.9, 2.6, 1.6, "Down2: Block(96)\n32 x 64\nthen AvgPool /2", ORANGE)
    box(ax, 13.0, 4.9, 2.8, 1.6, "Mid: Block(192) 16 x 32\n+ text cross-attention\n+ Mid2: Block(192)", ORANGE, fs=9)
    box(ax, 4.3, 2.9, 2.6, 1.6, "Conv1x1\n48 -> 3 ch", ORANGE)
    box(ax, 7.2, 2.9, 2.6, 1.6, "Up1: upsample x2\nconcat skip Down1\nBlock(48)  64 x 128", ORANGE, fs=9)
    box(ax, 10.1, 2.9, 2.6, 1.6, "Up2: upsample x2\nconcat skip Down2\nBlock(96)  32 x 64", ORANGE, fs=9)
    box(ax, 13.0, 2.9, 2.8, 1.6, "Text tokens (n, dim)\nLLM description (<=200 words)\n1 embedding per sentence + mask", PURPLE, fs=8)

    box(ax, 4.3, 0.5, 2.6, 1.6, "Generated figure\nRGB, 3 x 64 x 128", GREEN, bold=True)
    box(ax, 7.2, 0.5, 5.5, 1.6, "Training: MSE(generated, real figure), no noise input, no timestep\n"
                                "Inference: single forward pass, compared with real (MSE, PSNR)", GREEN, fs=9)

    arrow(ax, (3.6, 3.4), (4.3, 5.4))
    arrow(ax, (1.9, 4.7), (1.9, 4.2))
    arrow(ax, (1.9, 2.1), (1.9, 2.6), style=":")
    arrow(ax, (6.9, 5.7), (7.2, 5.7))
    arrow(ax, (9.8, 5.7), (10.1, 5.7))
    arrow(ax, (12.7, 5.7), (13.0, 5.7))
    arrow(ax, (13.4, 4.9), (12.5, 4.5))
    arrow(ax, (14.4, 4.5), (14.4, 4.9), style="--", label="cross-attention")
    arrow(ax, (10.1, 3.7), (9.8, 3.7))
    arrow(ax, (7.2, 3.7), (6.9, 3.7))
    arrow(ax, (8.5, 4.9), (8.5, 4.5), style=":", color="#777", label="skip")
    arrow(ax, (11.4, 4.9), (11.4, 4.5), style=":", color="#777", label="skip")
    arrow(ax, (5.6, 2.9), (5.6, 2.1))
    arrow(ax, (6.9, 1.3), (7.2, 1.3))
    fig.savefig(out, dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
