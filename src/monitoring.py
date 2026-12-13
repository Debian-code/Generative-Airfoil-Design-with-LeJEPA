"""Monitoring for training runs: metrics log, loss curves, embedding snapshots, PCA and reconstruction plots."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                     # write files only, no window: safe in background runs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, CONTEXT = "#191919", "#666666", "#c4c4c4"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_ramp", ["#b6d5f8", "#519ced", "#2370cd", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "axes.labelcolor": INK_2, "axes.edgecolor": CONTEXT,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2,
})


class MetricsLogger:
    """One row per epoch, rewritten to CSV after every epoch so the file is always complete."""

    def __init__(self, path):
        self.path = Path(path)
        self.rows = []

    def log(self, row: dict):
        self.rows.append(row)
        with open(self.path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)


def plot_loss_curves(rows, out):
    """One panel per loss term (train vs val), plus the validation reconstruction error in chord units."""
    terms = [k[len("train_"):] for k in rows[0] if k.startswith("train_")]
    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, len(terms) + 1, figsize=(3.6 * (len(terms) + 1), 3.0), squeeze=False)
    for ax, term in zip(axes[0], terms):
        train = np.array([r[f"train_{term}"] for r in rows])
        val = np.array([r[f"val_{term}"] for r in rows])
        ax.plot(epochs, train, color=BLUE, label="train")
        ax.plot(epochs, val, color=ORANGE, label="val")
        if (train > 0).all() and (val > 0).all():
            ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel(term)
    axes[0, 0].legend(labelcolor=INK_2)
    ax = axes[0, -1]
    ax.plot(epochs, [r["val_rmse_chord"] * 1e3 for r in rows], color=ORANGE)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val reconstruction RMSE (10⁻³ c)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def save_embeddings(path, z):
    np.savez_compressed(path, z=np.asarray(z, dtype=np.float32))


def plot_pca(z, split, color_by: dict, out):
    """
    PCA fitted on the training embeddings. Training airfoils in gray, validation airfoils colored
    by each geometric quantity in color_by (one panel each). Test airfoils are not shown.

    split: array of "train" / "val" / "test", one per row of z.
    """
    train, val = split == "train", split == "val"
    pca = PCA(n_components=2).fit(z[train])
    p = pca.transform(z)
    var = pca.explained_variance_ratio_ * 100
    fig, axes = plt.subplots(1, len(color_by), figsize=(4.6 * len(color_by), 3.8), squeeze=False)
    for ax, (label, values) in zip(axes[0], color_by.items()):
        ax.scatter(p[train, 0], p[train, 1], s=6, color=CONTEXT, linewidths=0, label="train")
        sc = ax.scatter(p[val, 0], p[val, 1], s=14, c=values[val], cmap=SEQUENTIAL, linewidths=0, label="val")
        fig.colorbar(sc, ax=ax, label=f"{label} (val)")
        ax.set_xlabel(f"PC1 ({var[0]:.0f} % var.)")
        ax.set_ylabel(f"PC2 ({var[1]:.0f} % var.)")
    axes[0, 0].legend(loc="best", labelcolor=INK_2, markerscale=1.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_reconstructions(x, y_true, y_reco, names, out):
    """Fixed airfoils (rows of x, y_true, y_reco) and their reconstruction, side by side."""
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 2.4), squeeze=False)
    for ax, xi, yt, yr, name in zip(axes[0], x, y_true, y_reco, names):
        ax.plot(xi, yt, color=BLUE, label="original")
        ax.plot(xi, yr, color=ORANGE, lw=1.5, ls="--", label="reconstruction")
        rmse = np.sqrt(np.mean((yr - yt) ** 2))
        ax.text(0.02, 0.97, f"{name}\nRMSE {rmse * 1e3:.2f}·10⁻³ c", transform=ax.transAxes,
                va="top", fontsize=8, color=INK)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel("x / c")
    axes[0, 0].set_ylabel("y / c")
    axes[0, 0].legend(loc="lower right", fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
