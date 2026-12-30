"""Compare the prediction heads of every run (after train_heads.py). Run:  python src/Regression_Head/compare_heads.py

Reads runs/*/heads/results.csv and writes to report/heads/:
    r2_heatmap.png        test R², one row per encoder, one column per target (MLP head | linear probe)
    r2_by_size.png        mean test R² over the aerodynamic and the geometric targets, vs model size
    probe_vs_mlp.png      per target: probe R² vs MLP R² (how non-linear the information is)
    heads_comparison.csv  every run x head x split x target
"""

import csv
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402

from evaluate import FAMILY_COLORS, LABELS, SIZES  # noqa: E402
from monitoring import CONTEXT, INK, INK_2, SEQUENTIAL  # noqa: E402
from train import ROOT  # noqa: E402
from train_heads import AERO, DERIVED, GEOMETRY  # noqa: E402

OUT = ROOT / "report" / "heads"
COLUMNS = AERO + [DERIVED] + GEOMETRY
SPLIT = "test"                                   # val was used for early stopping: test is the fair split


def load():
    """Latest run per (family, size) that has heads."""
    runs = {}
    for f in sorted((ROOT / "runs").glob("*/heads/results.csv")):
        run = f.parents[1].name
        family, size = run.split("_", 2)[2].rsplit("_", 1)
        runs[(family, size)] = (run, list(csv.DictReader(open(f))))
    order = [(fam, s) for fam in LABELS for s in SIZES if (fam, s) in runs]
    return order, runs


def r2_table(order, runs, head, split=SPLIT):
    R = np.full((len(order), len(COLUMNS)), np.nan)
    for i, key in enumerate(order):
        for r in runs[key][1]:
            if r["model"] == head and r["split"] == split and r["target"] in COLUMNS:
                R[i, COLUMNS.index(r["target"])] = float(r["R2"])
    return R


def plot_heatmap(order, runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(17, 0.42 * len(order) + 1.8), sharey=True)
    for ax, head in zip(axes, ("mlp", "probe")):
        R = r2_table(order, runs, head)
        ax.imshow(np.clip(R, 0, 1), cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                v = R[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.55 else INK)
        ax.set_xticks(range(len(COLUMNS)))
        ax.set_xticklabels(COLUMNS, rotation=60, ha="right")
        ax.axvline(len(AERO) + 0.5, color="white", lw=3)                 # aero | geometry
        for k in range(1, len(LABELS)):
            ax.axhline(k * len(SIZES) - 0.5, color="white", lw=3)        # between families
        ax.set_xlabel(f"{'MLP head' if head == 'mlp' else 'linear probe'}  ·  test R²")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([f"{LABELS[f]} {s}" for f, s in order])
    for t, (f, _) in zip(axes[0].get_yticklabels(), order):
        t.set_color(FAMILY_COLORS[f])
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_by_size(order, runs, out):
    groups = {"aerodynamic targets": AERO + [DERIVED], "geometric targets": GEOMETRY}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (group, cols) in zip(axes, groups.items()):
        idx = [COLUMNS.index(c) for c in cols]
        for head, ls in (("mlp", "-"), ("probe", "--")):
            R = r2_table(order, runs, head)[:, idx].mean(1)
            for fam in LABELS:
                rows = [i for i, (f, _) in enumerate(order) if f == fam]
                xs = [SIZES.index(order[i][1]) for i in rows]
                ax.plot(xs, R[rows], ls, marker="o", color=FAMILY_COLORS[fam], ms=5,
                        label=f"{LABELS[fam]}" if head == "mlp" else None)
        ax.set_xticks(range(len(SIZES)))
        ax.set_xticklabels(SIZES)
        ax.set_xlim(-0.3, len(SIZES) - 0.7)
        ax.set_xlabel(f"model size  ·  {group}")
        ax.grid(axis="y", color=CONTEXT, lw=0.5, alpha=0.6)
    axes[0].set_ylabel(f"mean {SPLIT} R²")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=INK_2, ls="-"), plt.Line2D([], [], color=INK_2, ls="--")]
    labels += ["MLP head", "linear probe"]
    axes[1].legend(handles, labels, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8,
                   labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_probe_vs_mlp(order, runs, out):
    P, M = r2_table(order, runs, "probe"), r2_table(order, runs, "mlp")
    fig, axes = plt.subplots(3, 5, figsize=(16, 9.5), sharex=True, sharey=True)
    for ax, (j, col) in zip(axes.flat, enumerate(COLUMNS)):
        ax.plot([0, 1], [0, 1], color=CONTEXT, lw=1, zorder=1)
        for i, (fam, size) in enumerate(order):
            ax.scatter(np.clip(P[i, j], -0.1, 1), np.clip(M[i, j], -0.1, 1), s=[18, 34, 56][SIZES.index(size)],
                       color=FAMILY_COLORS[fam], lw=0, zorder=2)
        ax.text(0.04, 0.96, col, transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
        ax.set_xlim(-0.1, 1.02)
        ax.set_ylim(-0.1, 1.02)
    for ax in axes[-1]:
        ax.set_xlabel("probe R²")
    for ax in axes[:, 0]:
        ax.set_ylabel("MLP R²")
    legend_ax = list(axes.flat)[len(COLUMNS)]
    legend_ax.axis("off")
    handles = [plt.Line2D([], [], ls="", marker="o", color=FAMILY_COLORS[f], label=LABELS[f]) for f in LABELS]
    handles += [plt.Line2D([], [], ls="", marker="o", color=INK_2, ms=m, label=s) for s, m in zip(SIZES, (4, 6, 7.5))]
    legend_ax.legend(handles=handles, loc="center", fontsize=9, labelcolor=INK_2)
    for ax in list(axes.flat)[len(COLUMNS) + 1:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def shade(hex_color, size):
    """Same hue per family, lighter for S, full for M, darker for L."""
    rgb = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    mix = {"S": (rgb + 2 * np.ones(3)) / 3 * 0.55 + rgb * 0.45, "M": rgb, "L": rgb * 0.6}[size]
    return tuple(np.clip(mix, 0, 1))


def plot_r2_bars(order, runs, out, head="mlp"):
    """One panel per target: test R² of the head on every encoder, grouped by family, S/M/L side by side."""
    R = r2_table(order, runs, head)
    n_cols = 5
    n_rows = int(np.ceil((len(COLUMNS) + 1) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.3 * n_cols, 2.7 * n_rows), sharey=True)
    fams = [f for f in LABELS if any(o[0] == f for o in order)]
    width, gap = 0.8, 0.6
    xs = {key: fams.index(key[0]) * (len(SIZES) * width + gap) + SIZES.index(key[1]) * width for key in order}
    for ax, (j, col) in zip(axes.flat, enumerate(COLUMNS)):
        for i, key in enumerate(order):
            v = R[i, j]
            ax.bar(xs[key], max(v, 0), width=width * 0.92, color=shade(FAMILY_COLORS[key[0]], key[1]))
            ax.text(xs[key], max(v, 0) + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5,
                    color=INK_2, rotation=90)
        ax.text(0.02, 1.0, col, transform=ax.transAxes, va="bottom", fontsize=9, color=INK)
        ax.set_xticks([fams.index(f) * (len(SIZES) * width + gap) + width for f in fams])
        ax.set_xticklabels([LABELS[f] for f in fams], fontsize=8)
        for t, f in zip(ax.get_xticklabels(), fams):
            t.set_color(FAMILY_COLORS[f])
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 1.25)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="y", color=CONTEXT, lw=0.5, alpha=0.6)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"{SPLIT} R²")
    legend_ax = list(axes.flat)[len(COLUMNS)]
    legend_ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=shade(FAMILY_COLORS[f], s)) for f in fams for s in SIZES]
    legend_ax.legend(handles, [f"{LABELS[f]} {s}" for f in fams for s in SIZES], loc="center", ncol=len(fams),
                     fontsize=8, labelcolor=INK_2, columnspacing=1.0)
    for ax in list(axes.flat)[len(COLUMNS) + 1:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    order, runs = load()
    OUT.mkdir(parents=True, exist_ok=True)
    plot_r2_bars(order, runs, OUT / "r2_per_target_mlp.png")
    plot_heatmap(order, runs, OUT / "r2_heatmap.png")
    plot_by_size(order, runs, OUT / "r2_by_size.png")
    plot_probe_vs_mlp(order, runs, OUT / "probe_vs_mlp.png")
    with open(OUT / "heads_comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "size", "run", "head", "split", "target", "R2", "MAE", "n_valid"])
        for fam, size in order:
            run, rows = runs[(fam, size)]
            for r in rows:
                w.writerow([fam, size, run, r["model"], r["split"], r["target"], r["R2"], r["MAE"], r["n_valid"]])

    aero = [COLUMNS.index(c) for c in AERO + [DERIVED]]
    geo = [COLUMNS.index(c) for c in GEOMETRY]
    print(f"mean {SPLIT} R²            aero probe  aero MLP | geom probe  geom MLP")
    P, M = r2_table(order, runs, "probe"), r2_table(order, runs, "mlp")
    for i, (fam, size) in enumerate(order):
        print(f"  {LABELS[fam] + ' ' + size:16s}  {P[i, aero].mean():9.3f} {M[i, aero].mean():9.3f} | "
              f"{P[i, geo].mean():10.3f} {M[i, geo].mean():9.3f}")
    print(f"saved figures in {OUT}")


if __name__ == "__main__":
    main()
