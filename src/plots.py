"""Figures for the report. Run from anywhere:  python src/plots.py
Every figure is saved in report/."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from load_data import LE_INDEX, add_noise, mask_contiguous, split_surfaces

SRC = Path(__file__).resolve().parent
REPORT = SRC.parent / "report"
DATASET = SRC / "airfoil_dataset.npz"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, CONTEXT = "#191919", "#666666", "#c4c4c4"

plt.rcParams.update({
    "font.size": 9, "axes.labelcolor": INK_2,
    "axes.edgecolor": CONTEXT, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2,
})


def _contour_axes(ax):
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("x / c")


def plot_augmentations(names=("naca0021", "goe531"), seed=0, out=REPORT / "augmentations.png"):
    """One row per airfoil: original, contiguous masking, upper view, lower view, added noise."""
    data = np.load(DATASET)
    all_names = list(data["names"])
    coords = data["coords"]
    y_mean = coords[:, :, 1].mean(0)                      # per-point mean, used as mask fill
    rng = np.random.default_rng(seed)

    fig, axes = plt.subplots(len(names), 5, figsize=(19, 3.0 * len(names)), squeeze=False)

    for row, name in enumerate(names):
        i = all_names.index(name)
        x, y = coords[i, :, 0], coords[i, :, 1]
        ax = axes[row]

        ax[0].plot(x, y, color=BLUE)

        y_masked, mask = mask_contiguous(y[None], fill_value=y_mean, rng=rng)
        y_masked, mask = y_masked[0], mask[0]
        start = np.argmax(mask & ~np.roll(mask, 1))       # chunk indices in contour order, even if it wraps the TE
        hidden = np.roll(np.arange(len(y)), -start)[: mask.sum()]
        ax[1].plot(x, np.where(mask, np.nan, y), color=BLUE, label="visible")
        ax[1].plot(x[hidden], y[hidden], color=CONTEXT, lw=1.5, ls="--", label="hidden (true shape)")
        ax[1].plot(x[hidden], y_masked[hidden], "o", color=ORANGE, ms=3, label="mean fill")

        upper, lower = split_surfaces(np.stack([x, y], axis=1)[None])
        upper, lower = upper[0], lower[0]
        ax[2].plot(lower[:, 0], lower[:, 1], color=CONTEXT, lw=1.5, ls="--", label="other surface")
        ax[2].plot(upper[:, 0], upper[:, 1], color=BLUE, label="upper (view)")
        ax[3].plot(upper[:, 0], upper[:, 1], color=CONTEXT, lw=1.5, ls="--", label="other surface")
        ax[3].plot(lower[:, 0], lower[:, 1], color=AQUA, label="lower (view)")

        dy = add_noise(y, rng=rng) - y                    # invisible on the contour: show the perturbation itself
        ax[4].axhline(0, color=CONTEXT, lw=1)
        ax[4].plot(x[: LE_INDEX + 1], dy[: LE_INDEX + 1] * 1e4, "o", color=BLUE, ms=3, label="upper")
        ax[4].plot(x[LE_INDEX:], dy[LE_INDEX:] * 1e4, "o", color=AQUA, ms=3, label="lower")
        ax[4].set_xlim(-0.03, 1.03)
        ax[4].set_ylim(-4.5, 4.5)
        ax[4].set_xlabel("x / c")
        ax[4].set_ylabel("δy added  (10⁻⁴ c)")

        for a in ax[:4]:
            _contour_axes(a)
        t, cam = data["t_over_c"][i], data["max_camber"][i]
        ax[0].set_ylabel(f"{name}\nt/c = {t:.0%}, camber = {cam:.1%}\n\ny / c", color=INK)
        if row == 0:
            for a in ax[1:]:
                a.legend(loc="upper right", fontsize=8, labelcolor=INK_2)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    plot_augmentations()
