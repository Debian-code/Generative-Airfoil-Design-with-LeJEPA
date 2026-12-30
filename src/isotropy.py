"""How isotropic is each encoder's latent space, and does it matter?

For every run in runs/ (best checkpoint), on the test airfoils' embeddings z (VAE: the mean mu):
    eigenvalues of cov(z), normalized by their mean      1 everywhere = perfectly isotropic
    effective rank / d = exp(entropy of lambda / sum lambda) / d    1 = all directions used equally
    log10 condition number lambda_max / lambda_min
    SIGReg statistic of z vs N(0, I) (the quantity SIGReg-AE and LeJEPA minimize; averaged over random directions)
    |mean(z)| and mean variance                          location / scale mismatch with N(0, I)
and relates them to how useful the space is: MLP-head test R² (runs/*/heads/results.csv) and, when the run has
one, the hybrid design gain at n = 24 anchors (report/design/<run>_cst12_neuralfoil_n24).

Usage:  python src/isotropy.py
Outputs: report/isotropy/  spectrum.png, isotropy_vs_performance.png, isotropy.csv
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "Regression_Head"))

import matplotlib.pyplot as plt  # noqa: E402

from compare_heads import shade  # noqa: E402
from evaluate import LABELS, load_run  # noqa: E402
from monitoring import CONTEXT, INK, INK_2  # noqa: E402
from train import ROOT  # noqa: E402
from train_heads import AERO, encode, load_split  # noqa: E402
from VAE.losses import SIGReg  # noqa: E402

OUT = ROOT / "report" / "isotropy"
GEOMETRY_FILE = SRC / "data" / "airfoil_dataset.npz"
SIZE_ORDER = {"S": 0, "M": 1, "L": 2}


def sigreg_stat(z, n_rep=20, n_dirs=1024):
    f = SIGReg(n_dirs=n_dirs)
    g = torch.Generator().manual_seed(0)
    zt = torch.as_tensor(z, dtype=torch.float32)
    return float(np.mean([f(zt, generator=g).item() for _ in range(n_rep)]))


def metrics(z):
    lam = np.clip(np.linalg.eigvalsh(np.cov(z.T))[::-1], 1e-12, None)
    p = lam / lam.sum()
    return {"d": z.shape[1], "spectrum": lam / lam.mean(), "eff_rank_ratio": float(np.exp(-(p * np.log(p)).sum()) / len(lam)),
            "log10_cond": float(np.log10(lam[0] / lam[-1])), "sigreg": sigreg_stat(z),
            "mean_norm": float(np.linalg.norm(z.mean(0))), "mean_var": float(lam.mean())}


def head_r2(run):
    f = run / "heads" / "results.csv"
    if not f.exists():
        return np.nan
    rows = [r for r in csv.DictReader(open(f)) if r["model"] == "mlp" and r["split"] == "test" and r["target"] in AERO]
    return float(np.mean([float(r["R2"]) for r in rows])) if rows else np.nan


def design_gain(run, stat=np.nanmean):
    """Hybrid design L/D vs original over the 24 anchors (stat = np.nanmedian is robust to XFOIL outliers)."""
    folder = ROOT / "report" / "design" / f"{run.name}_cst12_neuralfoil_n24"
    if not (folder / "designs.npz").exists():
        return np.nan
    from compare_designs import gain_vs_orig, load
    return float(stat([gain_vs_orig(r) for r in load(folder).values()]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = []
    for run in sorted((ROOT / "runs").iterdir()):
        if not (run / "checkpoints" / "best.pt").exists():
            continue
        m = load_run(run)
        Z, names = encode(m, GEOMETRY_FILE)
        idx = load_split(run, names)
        r = {"run": run.name, "label": m["label"], "family": m["family"], "size": m["size"], "color": m["color"],
             **metrics(Z[idx["test"]]), "head_R2_aero": head_r2(run), "design_gain_vs_orig": design_gain(run),
             "design_gain_median": design_gain(run, np.nanmedian)}
        models.append(r)
        print(f"  {r['label']:18s} d={r['d']:3d}  eff.rank/d {r['eff_rank_ratio']:.2f}  log10 cond {r['log10_cond']:.1f}  "
              f"SIGReg {r['sigreg']:7.2f}  |mean| {r['mean_norm']:.2f}  var {r['mean_var']:.3g}  "
              f"R2 {r['head_R2_aero']:.2f}  design {r['design_gain_vs_orig']:+.1f}%")
    fams = list(LABELS)
    models.sort(key=lambda r: (fams.index(r["family"]), SIZE_ORDER.get(r["size"], 9)))

    keys = ["run", "label", "d", "eff_rank_ratio", "log10_cond", "sigreg", "mean_norm", "mean_var", "head_R2_aero",
            "design_gain_vs_orig", "design_gain_median"]
    with open(OUT / "isotropy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        w.writerows([[r[k] for k in keys] for r in models])

    # --- eigenvalue spectra, one panel per family
    present = [f for f in fams if any(r["family"] == f for r in models)]
    fig, axes = plt.subplots(1, len(present), figsize=(4 * len(present), 3.4), sharey=True, squeeze=False)
    for ax, fam in zip(axes[0], present):
        ax.axhline(1, color=CONTEXT, lw=1, ls=":")
        for r in models:
            if r["family"] != fam:
                continue
            d = r["d"]
            ax.plot((np.arange(d) + 0.5) / d, r["spectrum"], color=shade(r["color"], r["size"][:1]), lw=1.6,
                    marker="o" if d <= 16 else None, ms=3, label=f"{r['size']} (d = {d})")
        ax.set_yscale("log")
        ax.set_xlabel("eigenvalue rank / d")
        ax.text(0.97, 0.97, LABELS[fam], transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK)
        ax.legend(loc="lower left", fontsize=8, labelcolor=INK_2)
    axes[0, 0].set_ylabel("eigenvalue of cov(z) / mean eigenvalue")
    fig.tight_layout()
    fig.savefig(OUT / "spectrum.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- isotropy vs usefulness
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, ylabel in ((axes[0], "head_R2_aero", "MLP heads: mean test R² (aerodynamic targets)"),
                            (axes[1], "design_gain_vs_orig", "hybrid design: mean XFOIL L/D vs original (%)")):
        for r in models:
            if np.isfinite(r[key]):
                ax.scatter(r["eff_rank_ratio"], r[key], s=[30, 55, 85][SIZE_ORDER.get(r["size"][:1], 0)],
                           color=shade(r["color"], r["size"][:1]), edgecolor="white", lw=0.6, zorder=3)
                ax.annotate(r["label"], (r["eff_rank_ratio"], r[key]), xytext=(5, 3), textcoords="offset points",
                            fontsize=7.5, color=INK_2)
        ax.set_xlabel("effective rank / d   (1 = isotropic)")
        ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(OUT / "isotropy_vs_performance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- everything vs model size (full-data runs only), one line per family
    base = [r for r in models if r["size"] in SIZE_ORDER]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True)
    for ax, key, ylabel in ((axes[0], "eff_rank_ratio", "effective rank / d"),
                            (axes[1], "head_R2_aero", "MLP heads: mean test R² (aero)"),
                            (axes[2], "design_gain_median", "hybrid design: median XFOIL L/D vs original (%)")):
        for fam in present:
            rs = sorted([r for r in base if r["family"] == fam and np.isfinite(r[key])],
                        key=lambda r: SIZE_ORDER[r["size"]])
            if rs:
                ax.plot([SIZE_ORDER[r["size"]] for r in rs], [r[key] for r in rs], "-o", color=rs[0]["color"],
                        lw=1.6, ms=5, label=LABELS[fam])
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{s}\n(d = {d})" for s, d in zip(SIZE_ORDER, (8, 32, 64))])
        ax.set_ylabel(ylabel)
    axes[0].legend(fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(OUT / "by_size.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved in {OUT}")


if __name__ == "__main__":
    main()
