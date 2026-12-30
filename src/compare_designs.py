"""Compare design methods on the same anchors, judged by XFOIL (after design.py and baseline_neuralfoil.py).

Run:  python src/compare_designs.py
      python src/compare_designs.py --methods "Latent + heads=report/design/<run>_cst12" "NeuralFoil + CST=..."
      python src/compare_designs.py --preset n24      (24 anchors: baseline vs hybrid for each encoder)
Outputs in report/design/comparison/:
    gains.png        per anchor: XFOIL L/D gain at CL = 0.5 of each method (and its own predicted gain)
    tradeoffs.png    per anchor: change of CLmax, (L/D)max and CM in XFOIL, for each method
    summary.csv      per method: mean / median gain, anchors improved, prediction error, constraint violations
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import matplotlib.pyplot as plt  # noqa: E402

from aero_eval import features  # noqa: E402
from monitoring import CONTEXT, INK, INK_2  # noqa: E402

ROOT = SRC.parent
OUT = ROOT / "report" / "design" / "comparison"
DEFAULT = {"Latent + heads (ours)": ROOT / "report" / "design" / "2026-12-13_141948_sigreg_ae_L_cst12",
           "CST + NeuralFoil": ROOT / "report" / "design" / "neuralfoil_baseline",
           "Latent + NeuralFoil (hybrid)": ROOT / "report" / "design" / "2026-12-13_141948_sigreg_ae_L_cst12_neuralfoil"}
D = ROOT / "report" / "design"
PRESETS = {
    "n8": DEFAULT,
    "n24": {"CST + NeuralFoil": D / "neuralfoil_baseline_n24",
            "SIGReg-AE S + NeuralFoil": D / "2026-12-09_162401_sigreg_ae_S_cst12_neuralfoil_n24",
            "LeJEPA S + NeuralFoil": D / "2026-12-11_093845_lejepa_S_cst12_neuralfoil_n24",
            "β-VAE S + NeuralFoil": D / "2026-12-11_095456_vae_S_cst12_neuralfoil_n24",
            "SIGReg-AE L + NeuralFoil": D / "2026-12-13_141948_sigreg_ae_L_cst12_neuralfoil_n24",
            "AE (no reg.) S + NeuralFoil": D / "2026-12-17_095804_ae_S_cst12_neuralfoil_n24"},
    "n24_sizes": {"CST + NeuralFoil": D / "neuralfoil_baseline_n24",
                  **{f"{lab} + NeuralFoil": D / f"{run}_cst12_neuralfoil_n24" for lab, run in (
                      ("SIGReg-AE S", "2026-12-09_162401_sigreg_ae_S"), ("SIGReg-AE M", "2026-12-13_122020_sigreg_ae_M"),
                      ("SIGReg-AE L", "2026-12-13_141948_sigreg_ae_L"), ("LeJEPA S", "2026-12-11_093845_lejepa_S"),
                      ("LeJEPA M", "2026-12-13_123013_lejepa_M"), ("LeJEPA L", "2026-12-13_143338_lejepa_L"),
                      ("β-VAE S", "2026-12-11_095456_vae_S"), ("β-VAE M", "2026-12-13_125407_vae_M"),
                      ("β-VAE L", "2026-12-13_182013_vae_L"), ("AE (no reg.) S", "2026-12-17_095804_ae_S"))}},
}
COLORS = ["#f47230", "#257de0", "#00b894", "#f2a600", "#666666", "#0e3d7e", "#84b9f3", "#8a3a12", "#7fd8c2",
          "#c4c4c4", "#191919"]


def load(folder):
    d = np.load(Path(folder) / "designs.npz")
    out = {}
    for i, name in enumerate(d["names"].astype(str)):
        r = {"pred_gain": 100 * (float(d["pred_LD"][i]) / float(d["pred_LD0"][i]) - 1)}
        for k, key in enumerate(("orig", "anchor", "design")):
            f = features(d["CL"][i, k][None], d["CD"][i, k][None], d["CM"][i, k][None])
            r[key] = {n: float(v[0]) for n, v in f.items()}
            r[key]["converged"] = float(np.isfinite(d["CL"][i, k]).mean())
        if "seconds" in d.files:
            r["seconds"] = float(d["seconds"][i])
        out[name] = r
    return out


def gain(r, feat="LD_design"):
    return 100 * (r["design"][feat] / r["anchor"][feat] - 1)


def gain_vs_orig(r):
    return 100 * (r["design"]["LD_design"] / r["orig"]["LD_design"] - 1)


def plot_gains(methods, anchors, out):
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(anchors) + 1.4))
    n = len(methods)
    ax.axvline(0, color=CONTEXT, lw=1)
    for m, (label, res) in enumerate(methods.items()):
        off = (m - (n - 1) / 2) * min(0.28, 0.8 / n)
        for j, a in enumerate(anchors):
            r = res.get(a)
            if r is None:
                continue
            g = gain(r)
            ax.plot([r["pred_gain"]], [j + off], "o", mfc="white", mec=COLORS[m], ms=5, mew=1.2, zorder=2)
            if np.isfinite(g):
                ax.plot([r["pred_gain"], g], [j + off] * 2, color=COLORS[m], lw=1, alpha=0.35, zorder=1)
                ax.plot([g], [j + off], "o", color=COLORS[m], ms=7, zorder=3)
            else:
                ax.text(r["pred_gain"] + 1, j + off, "XFOIL failed", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(range(len(anchors)))
    ax.set_yticklabels(anchors)
    ax.invert_yaxis()
    ax.set_xlabel("L/D gain at C_L = 0.5 vs anchor (%)   ·   filled: XFOIL, open: predicted by the method's own model")
    handles = [plt.Line2D([], [], ls="", marker="o", color=COLORS[m], ms=7, label=label)
               for m, label in enumerate(methods)]
    ax.legend(handles=handles, loc="lower right", fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoffs(methods, anchors, out):
    specs = [("CLmax", "Δ C_L,max (XFOIL)", False), ("LDmax", "Δ (L/D)max (%) (XFOIL)", True),
             ("CM_design", "Δ C_M at C_L = 0.5 (XFOIL)", False)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.5 * len(anchors) + 1.6), sharey=True)
    n = len(methods)
    for ax, (feat, xlabel, rel) in zip(axes, specs):
        ax.axvline(0, color=CONTEXT, lw=1)
        for m, (label, res) in enumerate(methods.items()):
            off = (m - (n - 1) / 2) * min(0.28, 0.8 / n)
            for j, a in enumerate(anchors):
                r = res.get(a)
                if r is None:
                    continue
                v = gain(r, feat) if rel else r["design"][feat] - r["anchor"][feat]
                if np.isfinite(v):
                    ax.barh(j + off, v, height=min(0.26, 0.75 / n), color=COLORS[m])
        ax.set_xlabel(xlabel)
    axes[0].set_yticks(range(len(anchors)))
    axes[0].set_yticklabels(anchors)
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in range(n)]
    axes[-1].legend(handles, list(methods), loc="lower right", fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="*", help='"label=folder" pairs (default: ours vs the NeuralFoil baseline)')
    p.add_argument("--preset", choices=list(PRESETS), default="n8")
    p.add_argument("--out", help="output folder (default: report/design/comparison[_<preset>])")
    args = p.parse_args()
    spec = dict(m.split("=", 1) for m in args.methods) if args.methods else PRESETS[args.preset]
    global OUT
    OUT = Path(args.out) if args.out else OUT.with_name("comparison" + ("" if args.preset == "n8" else f"_{args.preset}"))
    methods = {label: load(folder) for label, folder in spec.items()}
    anchors = [a for a in next(iter(methods.values())) if all(a in res for res in methods.values())]
    OUT.mkdir(parents=True, exist_ok=True)
    plot_gains(methods, anchors, OUT / "gains.png")
    plot_tradeoffs(methods, anchors, OUT / "tradeoffs.png")

    rows = []
    for label, res in methods.items():
        g = np.array([gain(res[a]) for a in anchors])
        pg = np.array([res[a]["pred_gain"] for a in anchors])
        ok = np.isfinite(g)
        dclmax = np.array([res[a]["design"]["CLmax"] - res[a]["anchor"]["CLmax"] for a in anchors])
        dcm = np.array([res[a]["design"]["CM_design"] - res[a]["anchor"]["CM_design"] for a in anchors])
        rows.append({
            "method": label, "anchors": len(anchors), "evaluable (XFOIL converged on anchor & design)": int(ok.sum()),
            "improved (XFOIL gain > 0)": int((g[ok] > 0).sum()), "improved by > 5%": int((g[ok] > 5).sum()),
            "mean XFOIL gain %": np.mean(g[ok]), "median XFOIL gain %": np.median(g[ok]),
            # vs the ORIGINAL airfoil: each method starts from its own anchor (decoded shape or CST fit)
            "mean design L/D vs original %": np.nanmean(go := np.array([gain_vs_orig(res[a]) for a in anchors])),
            "median design L/D vs original %": np.nanmedian(go),
            "beats original (XFOIL)": int((go > 0).sum()),
            "anchor L/D vs original % (encoding loss)": np.nanmean([100 * (res[a]["anchor"]["LD_design"]
                                                                          / res[a]["orig"]["LD_design"] - 1)
                                                                   for a in anchors]),
            "mean predicted gain %": np.mean(pg[ok]), "mean |predicted - XFOIL| %": np.mean(np.abs(pg[ok] - g[ok])),
            "CLmax lost > 0.02 (XFOIL)": int((dclmax[ok] < -0.02).sum()),
            "CM more nose-down than 0.02 (XFOIL)": int((dcm[ok] < -0.02).sum()),
            "design convergence (XFOIL, mean)": np.mean([res[a]["design"]["converged"] for a in anchors]),
            "seconds per anchor": np.mean([res[a].get("seconds", np.nan) for a in anchors]),
        })
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k in rows[0]:
        print(f"  {k:48s}" + "".join(f"{r[k]:>30.3g}" if isinstance(r[k], float) else f"{str(r[k]):>30s}"
                                    for r in rows))
    print(f"saved in {OUT}")


if __name__ == "__main__":
    main()
