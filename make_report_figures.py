"""Build compact figures for the LaTeX report."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIGS = ROOT / "figs"
FIGS.mkdir(exist_ok=True)


def hconcat(paths, dest, gap=18):
    ims = [Image.open(p).convert("RGB") for p in paths]
    h = max(im.height for im in ims)
    scaled = [im.resize((round(im.width * h / im.height), h)) for im in ims]
    total = sum(im.width for im in scaled) + gap * (len(scaled) - 1)
    canvas = Image.new("RGB", (total, h), "white")
    x = 0
    for im in scaled:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    canvas.save(dest, dpi=(200, 200))


def pipeline(dest):
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    boxes = [
        (0.3, 1.15, 2.2, 1.1, "Iris data\n150 flowers, 3 species", "#E6F1FB", "#185FA5"),
        (3.0, 1.15, 2.2, 1.1, "Split + scale\n105 train / 45 val", "#F1EFE8", "#5F5E5A"),
        (5.7, 1.15, 2.2, 1.1, "Fit classifiers\nLR and RF", "#EEEDFE", "#534AB7"),
        (8.4, 1.15, 2.2, 1.1, "Probe grid\nPredict + color", "#E1F5EE", "#0F6E56"),
    ]
    for x, y, w, h, text, fill, edge in boxes:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            linewidth=1.2, edgecolor=edge, facecolor=fill,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=11, color="#222222")

    for x1, x2 in [(2.5, 3.0), (5.2, 5.7), (7.9, 8.4)]:
        arrow = FancyArrowPatch(
            (x1, 1.7), (x2, 1.7), arrowstyle="-|>",
            mutation_scale=14, linewidth=1.4, color="#555555",
        )
        ax.add_patch(arrow)

    ax.text(5.5, 3.05, "What the project does: turn model predictions into visible maps",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#222222")
    ax.text(5.5, 0.45, "tasks.py only plots; main.py and task4_extension.py prepare data and models",
            ha="center", va="center", fontsize=10, color="#555555")

    fig.savefig(dest, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    hconcat([OUT / "logistic_regions.png", OUT / "forest_regions.png"],
            FIGS / "regions_compare.png")
    hconcat([OUT / "logistic_probabilities.png", OUT / "forest_probabilities.png"],
            FIGS / "probabilities_compare.png")
    hconcat([OUT / "boundary_3d.png", OUT / "probability_3d.png"],
            FIGS / "3d_compare.png")
    pipeline(FIGS / "pipeline.png")
    print("Report figures written to", FIGS)


if __name__ == "__main__":
    main()
