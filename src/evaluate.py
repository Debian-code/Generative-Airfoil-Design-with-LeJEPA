"""Evaluate trained runs on the test split, compare the models at each size, and compare the sizes.

    python src/evaluate.py                                   # every finished run in runs/
    python src/evaluate.py runs/2026-12-11_093845_lejepa_S runs/2026-12-11_095456_vae_S

Each run is evaluated with its best checkpoint (checkpoints/best.pt). Runs are grouped by size (the
"name" in their config: S, M, L); if a model has several runs of the same size, the latest is used.

report/evaluation/<size>/          the three models at one size
    reconstructions.png        the same test airfoils reconstructed by every model
    error_distribution.png     per-airfoil RMSE: histogram and cumulative distribution
    error_along_contour.png    mean absolute error at each contour point
    thickness_error.png        cumulative distribution of the max-thickness error
    val_rmse_curves.png        validation RMSE during training
    metrics.csv                one row per model
report/evaluation/scaling/         the sizes compared, one panel per model
    rmse_by_size.png           per-airfoil RMSE: histograms (top) and cumulative distributions (bottom)
    rmse_vs_parameters.png     median RMSE (25-75 % band) against the number of parameters
    error_along_contour_by_size.png
    pca_by_size.png            test embeddings in the plane of the first two principal components
    latent_spectrum.png        cumulative explained variance of the embeddings: how many dimensions are used
report/evaluation/metrics_all.csv  every run, plus the effective latent dimension
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_data import LE_INDEX
from monitoring import CONTEXT, INK, INK_2, SEQUENTIAL  # also applies the shared plot style
from train import ROOT, build_model, encode_all, prepare_data, reconstruct

OUT = ROOT / "report" / "evaluation"
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]      # fixed categorical order
LABELS = {"lejepa": "LeJEPA", "sigreg_ae": "SIGReg-AE", "vae": "β-VAE", "ae": "AE (no reg.)"}
FAMILY_COLORS = dict(zip(LABELS, MODEL_COLORS))                  # a model keeps its color in every figure
SIZES = ["S", "M", "L"]
SIZE_COLORS = {"S": "#84b9f3", "M": "#257de0", "L": "#0e3d7e"}   # ordered sizes: light -> dark


def colored(models):
    return [(m, m["color"]) for m in models]


def plain_log(ax, which):
    """Log scale with plain tick labels (1, 2, 5, 10, ...) instead of 2×10⁰."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    (ax.set_xscale if which == "x" else ax.set_yscale)("log")
    axis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
    axis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(ticker.NullFormatter())


def load_run(run):
    with open(run / "run.yaml") as f:
        doc = yaml.safe_load(f)
    ckpt = torch.load(run / "checkpoints" / "best.pt")
    cfg = ckpt["config"]
    encoder, decoder = build_model(cfg, ckpt["decoder"]["net.4.weight"].shape[0])
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    encoder.eval()
    decoder.eval()
    label = LABELS[cfg["model"]] + (f" {cfg['name']}" if cfg.get("name") else "")
    n_params = sum(p.numel() for net in (encoder, decoder) for p in net.parameters())
    return {"run": run, "cfg": cfg, "doc": doc, "encoder": encoder, "decoder": decoder,
            "label": label, "best_epoch": ckpt["epoch"], "family": cfg["model"],
            "size": cfg.get("name", "?"), "color": FAMILY_COLORS[cfg["model"]], "n_params": n_params}


def max_thickness(x, y):
    """Max of upper minus lower surface, both interpolated on the upper surface's x."""
    xu, yu = x[:, LE_INDEX::-1], y[:, LE_INDEX::-1]
    xl, yl = x[:, LE_INDEX:], y[:, LE_INDEX:]
    return np.array([np.max(yu[i] - np.interp(xu[i], xl[i], yl[i])) for i in range(len(x))])


def evaluate_run(m, data):
    test = data.idx["test"]
    reco = reconstruct(m["cfg"], m["encoder"], m["decoder"], data, test)
    err = reco - data.y[test]
    rmse = np.sqrt((err ** 2).mean(1))
    t_err = np.abs(max_thickness(data.x[test], reco) - max_thickness(data.x[test], data.y[test]))
    z = encode_all(m["cfg"], m["encoder"], data).numpy()         # embeddings of every airfoil
    eig = np.clip(np.linalg.eigvalsh(np.cov(z[data.idx["train"]], rowvar=False))[::-1], 0, None)
    m.update(reco=reco, err=err, rmse=rmse, t_err=t_err, z=z, eig=eig)
    test_losses = m["doc"]["results"].get("test_at_best_epoch", {})
    return {
        "model": m["label"], "family": m["family"], "size": m["size"], "run": m["run"].name,
        "best_epoch": m["best_epoch"], "n_params": m["n_params"],
        "latent_dim": m["cfg"]["architecture"]["latent_dim"],
        "effective_dim": eig.sum() ** 2 / (eig ** 2).sum(),          # participation ratio of the spectrum
        "n_test": len(test),
        "rmse_mean_1e-3c": rmse.mean() * 1e3, "rmse_median_1e-3c": np.median(rmse) * 1e3,
        "rmse_p90_1e-3c": np.quantile(rmse, 0.9) * 1e3, "rmse_max_1e-3c": rmse.max() * 1e3,
        "max_abs_err_median_1e-3c": np.median(np.abs(err).max(1)) * 1e3,
        "thickness_err_median_1e-3c": np.median(t_err) * 1e3,
        "thickness_err_p90_1e-3c": np.quantile(t_err, 0.9) * 1e3,
        **{f"test_{k}": v for k, v in test_losses.items() if k != "rmse_chord"},
    }


def pick_examples(data, n=3):
    """Test airfoils at the 10th, 50th and 90th percentile of thickness: thin, typical, thick."""
    test = data.idx["test"]
    t = data.t_over_c[test]
    return [int(np.argmin(np.abs(t - q))) for q in np.quantile(t, np.linspace(0.1, 0.9, n))]


def plot_reconstructions(models, data, picks, out):
    test = data.idx["test"]
    fig, axes = plt.subplots(len(models), len(picks), figsize=(4.2 * len(picks), 2.3 * len(models)),
                             squeeze=False)
    for row, (m, color) in enumerate(colored(models)):
        for col, j in enumerate(picks):
            ax = axes[row, col]
            i = test[j]
            ax.plot(data.x[i], data.y[i], color=CONTEXT, lw=2.5, label="original")
            ax.plot(data.x[i], m["reco"][j], color=color, lw=1.5, ls="--", label="reconstruction")
            ax.text(0.02, 0.96, f"{m['label']} · {data.names[i]}\nRMSE {m['rmse'][j] * 1e3:.2f}·10⁻³ c",
                    transform=ax.transAxes, va="top", fontsize=8, color=INK)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xlim(-0.03, 1.03)
            if row == len(models) - 1:
                ax.set_xlabel("x / c")
            if col == 0:
                ax.set_ylabel("y / c")
            if col == len(picks) - 1:
                ax.legend(loc="lower right", fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_error_distribution(models, out):
    all_rmse = np.concatenate([m["rmse"] for m in models]) * 1e3
    bins = np.geomspace(all_rmse.min() * 0.9, all_rmse.max() * 1.1, 40)
    fig, (ax_h, ax_c) = plt.subplots(1, 2, figsize=(10, 3.6))
    for m, color in colored(models):
        r = np.sort(m["rmse"] * 1e3)
        ax_h.hist(r, bins=bins, histtype="step", lw=2, color=color, label=m["label"])
        ax_c.plot(r, np.arange(1, len(r) + 1) / len(r), color=color, label=m["label"])
        ax_c.axvline(np.median(r), color=color, lw=1, ls=":")
    for ax in (ax_h, ax_c):
        plain_log(ax, "x")
        ax.set_xlabel("per-airfoil reconstruction RMSE (10⁻³ c)")
    ax_h.set_ylabel("test airfoils")
    ax_c.set_ylabel("fraction of test airfoils with RMSE ≤ x")
    ax_c.set_ylim(0, 1.01)
    ax_h.legend(labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_error_along_contour(models, data, out):
    """Mean |error| at each contour point, plotted against the point index so the leading edge,
    where the points are packed in x, stays readable. Tick labels give the mean x/c there."""
    test = data.idx["test"]
    x_mean = data.x[test].mean(0)
    points = np.arange(data.y.shape[1])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for m, color in colored(models):
        mae = np.abs(m["err"]).mean(0) * 1e3
        keep = points != LE_INDEX                      # the LE is y = 0 for every airfoil: no error there
        ax.plot(points[keep], mae[keep], color=color, label=m["label"])
    ticks = {int(np.argmin(np.abs(x_mean[s] - v))) + s.start: f"{v:g}"
             for s in (slice(0, LE_INDEX + 1), slice(LE_INDEX, None))
             for v in (1.0, 0.5, 0.2, 0.05, 0.0)}
    ax.set_xticks(list(ticks))
    ax.set_xticklabels(list(ticks.values()))
    ax.axvline(LE_INDEX, color=CONTEXT, lw=1)
    ax.text(LE_INDEX / 2, 1.02, "upper surface (TE → LE)", transform=ax.get_xaxis_transform(),
            ha="center", color=INK_2, fontsize=8)
    ax.text(LE_INDEX * 1.5, 1.02, "lower surface (LE → TE)", transform=ax.get_xaxis_transform(),
            ha="center", color=INK_2, fontsize=8)
    ax.set_xlabel("x / c along the contour")
    ax.set_ylabel("mean |error| (10⁻³ c)")
    plain_log(ax, "y")
    ax.legend(labelcolor=INK_2, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_thickness_error(models, out):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for m, color in colored(models):
        e = np.sort(m["t_err"] * 1e3)
        ax.plot(np.maximum(e, 1e-3), np.arange(1, len(e) + 1) / len(e), color=color, label=m["label"])
    plain_log(ax, "x")
    ax.set_xlabel("|max thickness error| (10⁻³ c)")
    ax.set_ylabel("fraction of test airfoils with error ≤ x")
    ax.set_ylim(0, 1.01)
    ax.legend(labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_val_curves(models, out):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for m, color in colored(models):
        with open(m["run"] / "metrics.csv") as f:
            rows = list(csv.DictReader(f))
        ax.plot([int(r["epoch"]) for r in rows], [float(r["val_rmse_chord"]) * 1e3 for r in rows],
                color=color, label=m["label"])
        ax.plot(m["best_epoch"], float(rows[m["best_epoch"] - 1]["val_rmse_chord"]) * 1e3, "o",
                color=color, ms=6, markeredgecolor="white")
    plain_log(ax, "y")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val reconstruction RMSE (10⁻³ c)")
    ax.legend(labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------- scaling: sizes compared
def by_family(models):
    """{family: [its models ordered S, M, L]}, families in the usual order."""
    out = {}
    for fam in LABELS:
        ms = sorted((m for m in models if m["family"] == fam), key=lambda m: SIZES.index(m["size"]))
        if ms:
            out[fam] = ms
    return out


def size_legend(ax):
    ax.legend(labelcolor=INK_2, fontsize=8)


def family_tag(ax, fam):
    ax.text(0.02, 0.97, LABELS[fam], transform=ax.transAxes, va="top", color=INK, fontsize=10)


def plot_rmse_by_size(models, out):
    fams = by_family(models)
    all_rmse = np.concatenate([m["rmse"] for m in models]) * 1e3
    bins = np.geomspace(all_rmse.min() * 0.9, all_rmse.max() * 1.1, 40)
    fig, axes = plt.subplots(2, len(fams), figsize=(4.6 * len(fams), 6.4), squeeze=False, sharex=True)
    for col, (fam, ms) in enumerate(fams.items()):
        ax_h, ax_c = axes[0, col], axes[1, col]
        for m in ms:
            r = np.sort(m["rmse"] * 1e3)
            color = SIZE_COLORS[m["size"]]
            ax_h.hist(r, bins=bins, histtype="step", lw=2, color=color, label=m["size"])
            ax_c.plot(r, np.arange(1, len(r) + 1) / len(r), color=color, label=m["size"])
            ax_c.axvline(np.median(r), color=color, lw=1, ls=":")
        family_tag(ax_h, fam)
        plain_log(ax_c, "x")
        ax_c.set_ylim(0, 1.01)
        ax_c.set_xlabel("per-airfoil reconstruction RMSE (10⁻³ c)")
        size_legend(ax_h)
    axes[0, 0].set_ylabel("test airfoils")
    axes[1, 0].set_ylabel("fraction of test airfoils with RMSE ≤ x")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_rmse_vs_parameters(models, out):
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for fam, ms in by_family(models).items():
        n = np.array([m["n_params"] for m in ms]) / 1e3
        q25, q50, q75 = (np.array([np.quantile(m["rmse"], q) for m in ms]) * 1e3 for q in (0.25, 0.5, 0.75))
        color = FAMILY_COLORS[fam]
        ax.fill_between(n, q25, q75, color=color, alpha=0.15, linewidth=0)
        ax.plot(n, q50, "-o", color=color, ms=6, markeredgecolor="white", label=LABELS[fam])
        for m, x, y in zip(ms, n, q50):
            ax.annotate(m["size"], (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8, color=INK_2)
    plain_log(ax, "x")
    plain_log(ax, "y")
    ax.set_xlabel("parameters (thousands, encoder + decoder)")
    ax.set_ylabel("median test RMSE (10⁻³ c)")
    ax.legend(labelcolor=INK_2, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_error_along_contour_by_size(models, data, out):
    fams = by_family(models)
    x_mean = data.x[data.idx["test"]].mean(0)
    points = np.arange(data.y.shape[1])
    keep = points != LE_INDEX
    fig, axes = plt.subplots(len(fams), 1, figsize=(10, 2.9 * len(fams)), squeeze=False, sharex=True, sharey=True)
    for ax, (fam, ms) in zip(axes[:, 0], fams.items()):
        for m in ms:
            ax.plot(points[keep], np.abs(m["err"]).mean(0)[keep] * 1e3, color=SIZE_COLORS[m["size"]], label=m["size"])
        ax.axvline(LE_INDEX, color=CONTEXT, lw=1)
        family_tag(ax, fam)
        plain_log(ax, "y")
        ax.set_ylabel("mean |error| (10⁻³ c)")
        size_legend(ax)
    ticks = {int(np.argmin(np.abs(x_mean[s] - v))) + s.start: f"{v:g}"
             for s in (slice(0, LE_INDEX + 1), slice(LE_INDEX, None)) for v in (1.0, 0.5, 0.2, 0.05, 0.0)}
    ax = axes[-1, 0]
    ax.set_xticks(list(ticks))
    ax.set_xticklabels(list(ticks.values()))
    ax.set_xlabel("x / c along the contour (upper surface TE → LE, then lower surface LE → TE)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_pca_by_size(models, data, out):
    """Rows: models; columns: sizes. PCA fitted on the training embeddings; training airfoils in gray,
    test airfoils colored by thickness."""
    from sklearn.decomposition import PCA
    fams = by_family(models)
    sizes = [s for s in SIZES if any(m["size"] == s for m in models)]
    train, test = data.idx["train"], data.idx["test"]
    t = data.t_over_c
    fig, axes = plt.subplots(len(fams), len(sizes), figsize=(4.0 * len(sizes) + 1.0, 3.6 * len(fams)),
                             squeeze=False)
    sc = None
    for row, (fam, ms) in enumerate(fams.items()):
        for m in ms:
            ax = axes[row, sizes.index(m["size"])]
            pca = PCA(n_components=2).fit(m["z"][train])
            p = pca.transform(m["z"])
            var = pca.explained_variance_ratio_ * 100
            ax.scatter(p[train, 0], p[train, 1], s=5, color=CONTEXT, linewidths=0)
            sc = ax.scatter(p[test, 0], p[test, 1], s=10, c=t[test], cmap=SEQUENTIAL, linewidths=0,
                            vmin=t.min(), vmax=np.quantile(t, 0.99))
            ax.text(0.02, 0.97, f"{LABELS[fam]} {m['size']} (latent {m['cfg']['architecture']['latent_dim']})",
                    transform=ax.transAxes, va="top", color=INK, fontsize=9)
            ax.set_xlabel(f"PC1 ({var[0]:.0f} % var.)")
            ax.set_ylabel(f"PC2 ({var[1]:.0f} % var.)")
        for s in sizes:                                # a size this model has not been trained at
            if not any(m["size"] == s for m in ms):
                axes[row, sizes.index(s)].axis("off")
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    cax = fig.add_axes((0.945, 0.15, 0.012, 0.7))
    fig.colorbar(sc, cax=cax, label="t/c of test airfoils (train in gray)")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_latent_spectrum(models, out):
    fams = by_family(models)
    fig, axes = plt.subplots(1, len(fams), figsize=(4.6 * len(fams), 3.6), squeeze=False, sharey=True)
    for ax, (fam, ms) in zip(axes[0], fams.items()):
        for m in ms:
            frac = np.cumsum(m["eig"]) / m["eig"].sum()
            k = np.arange(1, len(frac) + 1)
            ax.plot(k, frac, color=SIZE_COLORS[m["size"]],
                    label=f"{m['size']}: latent {len(frac)}, effective {m['eig'].sum() ** 2 / (m['eig'] ** 2).sum():.1f}")
        ax.axhline(0.95, color=CONTEXT, lw=1, ls=":")
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("number of principal components")
        family_tag(ax, fam)
        ax.legend(labelcolor=INK_2, fontsize=8, loc="lower right")
    axes[0, 0].set_ylabel("cumulative explained variance")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", help="run folders (default: every finished run in runs/)")
    args = p.parse_args()
    runs = [Path(r) for r in args.runs] or sorted((ROOT / "runs").iterdir())
    runs = [r for r in runs if (r / "checkpoints" / "best.pt").exists()
            and yaml.safe_load(open(r / "run.yaml"))["status"] == "finished"]
    latest = {}
    for m in map(load_run, runs):                     # folders sort by date: a later run replaces an earlier one
        latest[(m["family"], m["size"])] = m
    models = sorted(latest.values(), key=lambda m: (SIZES.index(m["size"]) if m["size"] in SIZES else 99,
                                                    list(LABELS).index(m["family"])))

    data_cfgs = {json.dumps(m["cfg"]["data"], sort_keys=True) + str(m["cfg"]["seed"]) for m in models}
    assert len(data_cfgs) == 1, "runs use different data splits: their test sets are not comparable"
    data = prepare_data(models[0]["cfg"])
    for m in models:                                  # the rebuilt split must be the one used in training
        with open(m["run"] / "split.json") as f:
            assert json.load(f)["test"]["names"] == data.names[data.idx["test"]].tolist(), m["run"]

    rows = [evaluate_run(m, data) for m in models]
    picks = pick_examples(data)
    for size in dict.fromkeys(m["size"] for m in models):
        group = [m for m in models if m["size"] == size]
        out = OUT / size
        out.mkdir(parents=True, exist_ok=True)
        write_csv([r for r in rows if r["size"] == size], out / "metrics.csv")
        plot_reconstructions(group, data, picks, out / "reconstructions.png")
        plot_error_distribution(group, out / "error_distribution.png")
        plot_error_along_contour(group, data, out / "error_along_contour.png")
        plot_thickness_error(group, out / "thickness_error.png")
        plot_val_curves(group, out / "val_rmse_curves.png")

    write_csv(rows, OUT / "metrics_all.csv")
    scaling = OUT / "scaling"
    scaling.mkdir(parents=True, exist_ok=True)
    plot_rmse_by_size(models, scaling / "rmse_by_size.png")
    plot_rmse_vs_parameters(models, scaling / "rmse_vs_parameters.png")
    plot_error_along_contour_by_size(models, data, scaling / "error_along_contour_by_size.png")
    plot_pca_by_size(models, data, scaling / "pca_by_size.png")
    plot_latent_spectrum(models, scaling / "latent_spectrum.png")

    print(f"{'model':<14}{'params':>8}{'eff.dim':>9}{'mean':>8}{'median':>8}{'p90':>8}{'max':>8}"
          f"   RMSE (1e-3 c) on {rows[0]['n_test']} test airfoils")
    for r in rows:
        print(f"{r['model']:<14}{r['n_params'] / 1e3:7.0f}k{r['effective_dim']:9.1f}{r['rmse_mean_1e-3c']:8.2f}"
              f"{r['rmse_median_1e-3c']:8.2f}{r['rmse_p90_1e-3c']:8.2f}{r['rmse_max_1e-3c']:8.2f}")
    print(f"saved figures in {OUT}")


if __name__ == "__main__":
    main()
