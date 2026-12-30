"""Are the heads limited by the number of aerodynamic labels? Learning curve over labels, encoder fixed.

For each encoder (frozen), MLP heads (same recipe as train_heads.py) are trained on a random 10 / 25 / 50 / 100 % of
the train airfoils' XFOIL labels (3 random subsets + inits per fraction; same val set for early stopping, same test
set). Test R² per target vs number of labels. Reference: NeuralFoil (xlarge, trained by its authors on a far larger
XFOIL corpus) predicting the same test labels from the original shapes (CST fit -> alpha at CL = 0.5 on a fine grid).

Usage:  python src/Regression_Head/heads_label_curve.py
Outputs: report/heads/label_curve.png, label_curve.csv
"""

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import matplotlib.pyplot as plt  # noqa: E402

from evaluate import load_run  # noqa: E402
from monitoring import CONTEXT, INK_2  # noqa: E402
from train import ROOT  # noqa: E402
from train_heads import (AERO, DERIVED, TARGETS, MLPHead, encode, fit, load_split, load_targets, metrics,  # noqa: E402
                         to_model_space, to_physical)

LABELS_FILE = ROOT / "src" / "data" / "xfoil_labels.npz"
GEOMETRY_FILE = ROOT / "src" / "data" / "airfoil_dataset.npz"
OUT = ROOT / "report" / "heads"
RUNS = {"SIGReg-AE S": "2026-12-09_162401_sigreg_ae_S", "AE (no reg.) S": "2026-12-17_095804_ae_S",
        "LeJEPA S": "2026-12-11_093845_lejepa_S", "β-VAE S": "2026-12-11_095456_vae_S",
        "SIGReg-AE L": "2026-12-13_141948_sigreg_ae_L"}
COLORS = {"SIGReg-AE S": "#f47230", "AE (no reg.) S": "#f2a600", "LeJEPA S": "#257de0", "β-VAE S": "#00b894",
          "SIGReg-AE L": "#8a3a12"}
FRACTIONS = (0.1, 0.25, 0.5, 1.0)
SEEDS = (0, 1, 2)
SHOW = ("CD_design", DERIVED, "CLmax", "CM_design")


def head_curve(run, Y, ld, cl_design):
    m = load_run(ROOT / "runs" / run)
    Z, names = encode(m, GEOMETRY_FILE)
    idx = load_split(m["run"], names)
    T = to_model_space(Y)
    rows = []
    for frac in FRACTIONS:
        for seed in SEEDS:                                  # at 100 %: same labels, 3 inits
            rng = np.random.default_rng(seed)
            sub = np.sort(rng.choice(idx["train"], int(round(frac * len(idx["train"]))), replace=False))
            mu, sd = np.nanmean(T[sub], 0), np.nanstd(T[sub], 0)
            sd = np.where(sd > 0, sd, 1.0)
            Tn = (T - mu) / sd
            mask = np.isfinite(Tn).astype(np.float32)
            args = SimpleNamespace(epochs=500, patience=30, batch_size=64, lr=1e-3, weight_decay=1e-4, seed=seed)
            torch.manual_seed(seed)
            head, _ = fit(MLPHead(Z.shape[1], len(TARGETS)), Z, np.nan_to_num(Tn), mask,
                          {"train": sub, "val": idx["val"]}, args)
            with torch.no_grad():
                Yp = to_physical(head(torch.as_tensor(Z, dtype=torch.float32)).numpy() * sd + mu)
            s = idx["test"]
            r = {"n_labels": len(sub), "seed": seed}
            for k, name in enumerate(TARGETS):
                r[name] = metrics(Y[s, k], Yp[s, k])[0]
            r[DERIVED] = metrics(ld[s], cl_design / Yp[s, TARGETS.index("CD_design")])[0]
            r["aero_mean"] = float(np.mean([r[a] for a in AERO]))
            rows.append(r)
        print(f"  {run}  {frac:4.0%}: " + "  ".join(f"{k} {np.mean([r[k] for r in rows[-len(SEEDS):]]):.2f}"
                                                   for k in (*SHOW, "aero_mean")), flush=True)
    return rows, idx


def neuralfoil_reference(names, idx, Y, ld, cl_design):
    """NeuralFoil's test R² on the same XFOIL labels (Re = 1e6)."""
    from neuralfoil_torch import NeuralFoil, kulfan_matrix
    sys.path.insert(0, str(ROOT / "src"))
    import xfoil_labels as xl
    nf = NeuralFoil("xlarge").double()
    coords = np.load(GEOMETRY_FILE)["coords"]
    grid = torch.linspace(-4, 12, 129, dtype=torch.float64)
    s = idx["test"]
    pred = np.full((len(s), 3), np.nan)                     # CD, CM at CL = 0.5; CLmax over the XFOIL alphas
    for n, i in enumerate(s):
        k = kulfan_matrix(coords[i, :, 0]) @ torch.as_tensor(coords[i, :, 1])
        with torch.no_grad():
            out = nf(k, grid, Re=1e6)
            cl = out["CL"].numpy()
            top = int(cl.argmax())
            if cl[top] > cl_design:
                a = np.interp(cl_design, cl[: top + 1], grid[: top + 1].numpy())
                o = nf(k, torch.tensor([a], dtype=torch.float64), Re=1e6)
                pred[n, :2] = o["CD"].item(), o["CM"].item()
            pred[n, 2] = nf(k, torch.as_tensor(xl.ALPHA, dtype=torch.float64), Re=1e6)["CL"].max().item()
    return {"CD_design": metrics(Y[s, TARGETS.index("CD_design")], pred[:, 0])[0],
            "CM_design": metrics(Y[s, TARGETS.index("CM_design")], pred[:, 1])[0],
            "CLmax": metrics(Y[s, TARGETS.index("CLmax")], pred[:, 2])[0],
            DERIVED: metrics(ld[s], cl_design / pred[:, 0])[0]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = np.load(GEOMETRY_FILE)["names"].astype(str)
    Y, ld, cl_design, _, _ = load_targets(names, LABELS_FILE, GEOMETRY_FILE, 1e6)
    curves, idx = {}, None
    for label, run in RUNS.items():
        curves[label], idx = head_curve(run, Y, ld, cl_design)
    ref = neuralfoil_reference(names, idx, Y, ld, cl_design)
    print("  NeuralFoil reference test R²: " + "  ".join(f"{k} {v:.2f}" for k, v in ref.items()))

    keys = ["encoder", "n_labels", "seed", *TARGETS, DERIVED, "aero_mean"]
    with open(OUT / "label_curve.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for label, rows in curves.items():
            w.writerows([[label, *[r[k] for k in keys[1:]]] for r in rows])
        w.writerow(["NeuralFoil (reference)", "", "", *[ref.get(k, "") for k in TARGETS], ref[DERIVED], ""])

    fig, axes = plt.subplots(1, len(SHOW), figsize=(4.2 * len(SHOW), 3.6), sharex=True)
    for ax, key in zip(axes, SHOW):
        for label, rows in curves.items():
            ns = sorted({r["n_labels"] for r in rows})
            v = np.array([[r[key] for r in rows if r["n_labels"] == n] for n in ns])
            ax.fill_between(ns, v.min(1), v.max(1), color=COLORS[label], alpha=0.15, lw=0)
            ax.plot(ns, v.mean(1), "-o", color=COLORS[label], ms=4, lw=1.5, label=label)
        if key in ref:
            ax.axhline(ref[key], color=INK_2, lw=1.2, ls="--", label="NeuralFoil (reference)")
        ax.axhline(0, color=CONTEXT, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlabel("train airfoils with XFOIL labels")
        ax.set_ylabel(f"test R²  ·  {key}")
        ax.set_ylim(bottom=max(-0.2, ax.get_ylim()[0]))
    axes[-1].legend(fontsize=7.5, labelcolor=INK_2, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "label_curve.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved in {OUT}")


if __name__ == "__main__":
    main()
