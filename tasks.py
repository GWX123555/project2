"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# Consistent class styling: setosa, versicolor, virginica.
CLASS_COLORS = ("#7B68AE", "#E69F00", "#009E73")
CLASS_LABELS = ("setosa", "versicolor", "virginica")
REGION_COLORS = ("#ded7ee", "#fbe3c4", "#cae9dc")


def _labels_2d(ax):
    ax.set_xlabel("x₃ · petal length (cm)")
    ax.set_ylabel("x₄ · petal width (cm)")


def _labels_3d(ax):
    ax.set_xlabel("x₂ · sepal width (cm)")
    ax.set_ylabel("x₃ · petal length (cm)")
    ax.set_zlabel("x₄ · petal width (cm)")


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Fill the predicted class regions and overlay the measured flowers."""
    ax.contourf(
        xx, yy, region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=ListedColormap(REGION_COLORS),
        alpha=0.85,
    )
    ax.contour(xx, yy, region, levels=[0.5, 1.5], colors="#333333", linewidths=0.9)

    ax.scatter(
        X[:, 0], X[:, 1], c=y,
        cmap=ListedColormap(CLASS_COLORS), vmin=-0.5, vmax=2.5,
        s=26, edgecolors="white", linewidths=0.5, zorder=3,
    )
    ax.legend(
        handles=[Patch(facecolor=c, edgecolor="white", label=name)
                 for c, name in zip(CLASS_COLORS, CLASS_LABELS)],
        loc="upper left", fontsize=8, framealpha=0.9, title="Observed species",
    )
    _labels_2d(ax)
    ax.set_title("Predicted class regions")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one probability panel per species on a shared 0–1 scale."""
    levels = np.linspace(0.0, 1.0, 11)
    for k, ax in enumerate(axes):
        im = ax.contourf(
            xx, yy, probabilities[..., k],
            levels=levels, cmap="viridis", vmin=0.0, vmax=1.0,
        )
        ax.set_title(f"P({class_names[k]})")
        _labels_2d(ax)
        cbar = ax.figure.colorbar(im, ax=ax, label="Predicted probability")
        cbar.set_ticks([0.0, 0.5, 1.0])


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """Show observed flowers and the plane where P(virginica) = 0.5."""
    w = np.asarray(model.coef_[0], dtype=float)
    b = float(np.asarray(model.intercept_).ravel()[0])

    g2 = np.linspace(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1, 24)
    g3 = np.linspace(X[:, 1].min() - 0.1, X[:, 1].max() + 0.1, 24)
    S2, S3 = np.meshgrid(g2, g3)
    S4 = -(w[0] * S2 + w[1] * S3 + b) / w[2]
    S4 = np.clip(S4, X[:, 2].min() - 0.15, X[:, 2].max() + 0.15)

    ax.plot_surface(
        S2, S3, S4, color="#9a9a9a", alpha=0.38,
        linewidth=0, antialiased=True, shade=True,
    )
    for label, value, color in (
        ("versicolor", 1, CLASS_COLORS[1]),
        ("virginica", 2, CLASS_COLORS[2]),
    ):
        mask = y == value
        ax.scatter(
            X[mask, 0], X[mask, 1], X[mask, 2],
            c=color, s=28, alpha=0.9, depthshade=False,
            edgecolors="white", linewidths=0.4, label=label,
        )
    _labels_3d(ax)
    ax.set_title("P(virginica) = 0.5 decision plane")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.view_init(elev=22, azim=-58)


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """Color a 3D probe grid by P(virginica) around the observed flowers."""
    g2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 11)
    g3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 15)
    g4 = np.linspace(X[:, 2].min(), X[:, 2].max(), 11)
    S2, S3, S4 = np.meshgrid(g2, g3, g4, indexing="ij")
    probes = np.column_stack((S2.ravel(), S3.ravel(), S4.ravel()))

    virginica_col = int(np.flatnonzero(np.asarray(model.classes_) == 2)[0])
    q = model.predict_proba(probes)[:, virginica_col]
    sc = ax.scatter(
        probes[:, 0], probes[:, 1], probes[:, 2], c=q,
        cmap="viridis", vmin=0.0, vmax=1.0, s=8, alpha=0.55,
        marker="s", depthshade=False,
    )
    for label, value, color in (
        ("versicolor", 1, CLASS_COLORS[1]),
        ("virginica", 2, CLASS_COLORS[2]),
    ):
        mask = y == value
        ax.scatter(
            X[mask, 0], X[mask, 1], X[mask, 2],
            c=color, s=30, depthshade=False,
            edgecolors="white", linewidths=0.5, label=f"{label} (observed)",
        )

    cbar = ax.figure.colorbar(sc, ax=ax, shrink=0.65, pad=0.08)
    cbar.set_label("P(virginica) at probe")
    cbar.set_ticks([0.0, 0.5, 1.0])
    _labels_3d(ax)
    ax.set_title("P(virginica) on a 3D probe grid")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.view_init(elev=22, azim=-58)


# Task #4 extension — combine the 3D boundary and probability views
def plot_boundary_probability_3d(ax, model, X, y):
    """Overlay the 0.5 plane and colored probability probes on the same axes."""
    w = np.asarray(model.coef_[0], dtype=float)
    b = float(np.asarray(model.intercept_).ravel()[0])
    virginica_col = int(np.flatnonzero(np.asarray(model.classes_) == 2)[0])

    # The same 0.5 decision plane as in Task 2.
    g2 = np.linspace(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1, 20)
    g3 = np.linspace(X[:, 1].min() - 0.1, X[:, 1].max() + 0.1, 20)
    S2, S3 = np.meshgrid(g2, g3)
    S4 = -(w[0] * S2 + w[1] * S3 + b) / w[2]
    S4 = np.clip(S4, X[:, 2].min() - 0.15, X[:, 2].max() + 0.15)
    ax.plot_surface(
        S2, S3, S4, color="#9a9a9a", alpha=0.30,
        linewidth=0, antialiased=True, shade=True,
    )

    # Probability probes, as in Task 3, now sharing the axes with the plane.
    pg2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 9)
    pg3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 11)
    pg4 = np.linspace(X[:, 2].min(), X[:, 2].max(), 9)
    P2, P3, P4 = np.meshgrid(pg2, pg3, pg4, indexing="ij")
    probes = np.column_stack((P2.ravel(), P3.ravel(), P4.ravel()))
    q = model.predict_proba(probes)[:, virginica_col]
    sc = ax.scatter(
        probes[:, 0], probes[:, 1], probes[:, 2], c=q,
        cmap="viridis", vmin=0.0, vmax=1.0, s=10, alpha=0.65,
        marker="s", depthshade=False,
    )

    # Observed flowers for reference.
    for label, value, color in (
        ("versicolor", 1, CLASS_COLORS[1]),
        ("virginica", 2, CLASS_COLORS[2]),
    ):
        mask = y == value
        ax.scatter(
            X[mask, 0], X[mask, 1], X[mask, 2],
            c=color, s=32, depthshade=False,
            edgecolors="white", linewidths=0.6, label=f"{label} (observed)",
        )

    cbar = ax.figure.colorbar(sc, ax=ax, shrink=0.62, pad=0.02)
    cbar.set_label("P(virginica)")
    cbar.set_ticks([0.0, 0.5, 1.0])
    _labels_3d(ax)
    ax.set_xticks([2.0, 2.5, 3.0, 3.5, 3.8])
    ax.set_yticks([3.0, 4.0, 5.0, 6.0, 7.0])
    ax.set_zlabel("x₄ (cm)")
    ax.tick_params(axis="x", labelsize=8)
    ax.set_title("Boundary + probability")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
    ax.view_init(elev=22, azim=-58)
    return sc


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")
