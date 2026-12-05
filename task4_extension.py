"""Task 4 extension: where is the boundary, and how certain is the model?"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from tasks import plot_boundary_probability_3d


def plot_probability_slice(ax, model):
    """Show P(virginica) while x4 changes and x2, x3 are held fixed."""
    w = np.asarray(model.coef_[0], dtype=float)
    b = float(np.asarray(model.intercept_).ravel()[0])
    col = int(np.flatnonzero(np.asarray(model.classes_) == 2)[0])

    x2, x3 = 3.0, 5.0
    x4 = np.linspace(0.6, 2.8, 200)
    probes = np.column_stack((np.full_like(x4, x2), np.full_like(x4, x3), x4))
    q = model.predict_proba(probes)[:, col]

    ax.fill_between(x4, 0.0, q, where=q >= 0.5, color="#cae9dc", alpha=0.9,
                    interpolate=True)
    ax.fill_between(x4, 0.0, q, where=q < 0.5, color="#fbe3c4", alpha=0.9,
                    interpolate=True)
    ax.plot(x4, q, color="#534AB7", linewidth=2, label="P(virginica)")
    ax.axhline(0.5, color="#5F5E5A", linestyle="--", linewidth=1, label="0.5 tie")

    cross = -(w[0] * x2 + w[1] * x3 + b) / w[2]
    ax.axvline(cross, color="#0F6E56", linestyle=":", linewidth=1.5,
               label=f"plane at x₄ = {cross:.2f} cm")
    ax.annotate(
        "near 0.5 = uncertain", xy=(cross, 0.5), xytext=(cross + 0.35, 0.22),
        fontsize=9, color="#5F5E5A",
        arrowprops=dict(arrowstyle="->", color="#5F5E5A", linewidth=0.8),
    )

    ax.set_xlim(x4.min(), x4.max())
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("x₄ · petal width (cm), x₂ = 3.0, x₃ = 5.0")
    ax.set_ylabel("P(virginica)")
    ax.set_title("Slice through the plane")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.2)
    return cross


def main():
    out = Path("outputs")
    out.mkdir(exist_ok=True, parents=True)

    iris = load_iris()
    mask = iris.target > 0
    X3 = iris.data[mask][:, [1, 2, 3]]
    y3 = iris.target[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    print("binary model classes", model3.classes_)

    fig = plt.figure(figsize=(13, 5.5))
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.12, top=0.88, wspace=0.32)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    plot_boundary_probability_3d(ax1, model3, X3, y3)
    ax2 = fig.add_subplot(1, 2, 2)
    cross = plot_probability_slice(ax2, model3)

    fig.suptitle(
        "Task 4 extension — boundary and confidence together "
        f"(slice crosses the plane at x₄ ≈ {cross:.2f} cm)",
        fontsize=12,
    )
    path = out / "boundary_probability_3d.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("SAVED", path.name)


if __name__ == "__main__":
    main()
