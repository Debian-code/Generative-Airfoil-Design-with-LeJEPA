"""Learning curve of the small autoencoders: does more training data help, for reconstruction, prediction and design?

Runs: SIGReg-AE S and AE (no reg.) S trained on 25 %, 50 % and 100 % of the train set (configs/<AE|AE_plain>/S*.yaml,
same val / test, same number of gradient steps). For each: test reconstruction RMSE (run.yaml), MLP-head test R² on
the aerodynamic targets (heads trained on the FULL train labels), latent isotropy (effective rank / d), and the
24-anchor hybrid design gain (XFOIL L/D vs original, report/design/<run>_cst12_neuralfoil_n24).

Usage:  python src/learning_curve.py
Outputs: report/learning_curve/  learning_curve.png, learning_curve.csv
"""

import csv
import sys
from pathlib import Path

import numpy as np
import yaml

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "Regression_Head"))

import matplotlib.pyplot as plt  # noqa: E402

from evaluate import FAMILY_COLORS, LABELS, load_run  # noqa: E402
from isotropy import GEOMETRY_FILE, design_gain, head_r2, metrics  # noqa: E402
from monitoring import INK_2  # noqa: E402
from train import ROOT  # noqa: E402
from train_heads import encode, load_split  # noqa: E402

OUT = ROOT / "report" / "learning_curve"
FAMILIES = ("sigreg_ae", "ae")


def collect():
    rows = []
    for run in sorted((ROOT / "runs").iterdir()):
        f = run / "run.yaml"
        if not f.exists():
            continue
        doc = yaml.safe_load(open(f))
        hp = doc["hyperparameters"]
        if hp["model"] not in FAMILIES or not str(hp.get("name", "")).startswith("S") or doc["status"] != "finished":
            continue
        frac = hp["data"].get("train_fraction", 1.0)
        m = load_run(run)
        Z, names = encode(m, GEOMETRY_FILE)
        idx = load_split(run, names)
        iso = metrics(Z[idx["test"]])
        rows.append({"run": run.name, "family": hp["model"], "fraction": frac,
                     "n_train": int(round(frac * doc["data_split"]["sizes"]["train"])),
                     "rmse_1e-3c": 1e3 * doc["results"]["test_at_best_epoch"]["rmse_chord"],
                     "head_R2_aero": head_r2(run), "eff_rank_ratio": iso["eff_rank_ratio"],
                     "design_gain_vs_orig": design_gain(run)})
    return sorted(rows, key=lambda r: (r["family"], r["fraction"]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = collect()
    keys = list(rows[0])
    with open(OUT / "learning_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("  " + "  ".join(f"{k} {r[k]:.3g}" if isinstance(r[k], float) else f"{k} {r[k]}" for k in keys[1:]))

    panels = [("rmse_1e-3c", "test reconstruction RMSE (10⁻³ c)"),
              ("head_R2_aero", "MLP heads: mean test R² (aero)"),
              ("eff_rank_ratio", "effective rank / d"),
              ("design_gain_vs_orig", "hybrid design: XFOIL L/D vs original (%)")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    for ax, (key, ylabel) in zip(axes, panels):
        for fam in FAMILIES:
            rs = [r for r in rows if r["family"] == fam and np.isfinite(r[key])]
            if rs:
                ax.plot([r["n_train"] for r in rs], [r[key] for r in rs], "-o", color=FAMILY_COLORS[fam], lw=1.6,
                        ms=5, label=LABELS[fam] + " S")
        ax.set_xscale("log")
        ns = sorted({r["n_train"] for r in rows})
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlabel("airfoils seen by the encoder")
        ax.set_ylabel(ylabel)
    axes[0].legend(fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curve.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved in {OUT}")


if __name__ == "__main__":
    main()
