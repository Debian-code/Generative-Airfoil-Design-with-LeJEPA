"""How much does the reconstruction error change the aerodynamics?

Runs XFOIL on every model's reconstruction of the test airfoils and compares with the XFOIL labels of
the original airfoils (src/data/xfoil_labels.npz, computed with the same XFOIL settings).

    python src/aero_eval.py --xfoil /path/to/xfoil                                    # Re = 1e6
    python src/aero_eval.py --xfoil ... --re 2e5 5e5 1e6 3e6                            # all conditions (~4x longer)
    python src/aero_eval.py --analyze-only                                              # plots from saved sweeps

Progress is saved to report/aero_eval/xfoil_reconstructions.npz every 10 sweeps; rerunning resumes.
Outputs in report/aero_eval/ (Re = 1e6 when it was computed, otherwise the first Re):
    feature_differences.png     histograms of (reconstruction - original) for each aerodynamic feature
    error_vs_alpha.png          median pointwise error on CL, CD, CM at each angle of attack
    parity.png                  original vs reconstruction for CLmax, (L/D)max, CD at CL = 0.5
    geometry_vs_aero.png        shape error (RMSE) vs (L/D)max error, per airfoil
    polars.png                  lift curve and drag polar of 3 test airfoils, original and reconstructions
    aero_metrics.csv            convergence rates and error statistics, one row per model
"""

import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xfoil_labels as xl

SRC = Path(__file__).resolve().parent
OUT = SRC.parent / "report" / "aero_eval"
SWEEPS = OUT / "xfoil_reconstructions.npz"
KEYS = ["CL", "CD", "CM", "xtr_top", "xtr_bot"]

# (key, axis label, relative error in %?)
FEATURES = [
    ("CL0", "Δ C_L at α = 0°", False),
    ("CL_alpha", "Δ lift slope (1/deg)", False),
    ("CLmax", "Δ C_L,max (α ≤ 12°)", False),
    ("alpha_design", "Δ α at C_L = 0.5 (deg)", False),
    ("CD_design", "Δ C_D at C_L = 0.5 (%)", True),
    ("CM_design", "Δ C_M at C_L = 0.5", False),
    ("LDmax", "Δ (L/D)max (%)", True),
    ("alpha_LDmax", "Δ α at (L/D)max (deg)", False),
]


# ---------------------------------------------------------------------------- XFOIL on the reconstructions
def reconstructions(models, data):
    from train import reconstruct
    test = data.idx["test"]
    return np.stack([reconstruct(m["cfg"], m["encoder"], m["decoder"], data, test) for m in models])


def run_sweeps(args, models, data):
    test = data.idx["test"]
    reco = reconstructions(models, data)                       # (M, T, P)
    M, T, R, A = len(models), len(test), len(args.re), len(xl.ALPHA)
    store = {k: np.full((M, T, R, A), np.nan) for k in KEYS}
    done = np.zeros((M, T, R), dtype=bool)
    runs = np.array([m["run"].name for m in models])
    if SWEEPS.exists():
        old = np.load(SWEEPS)
        if list(old["runs"]) == list(runs) and np.allclose(old["Re"], args.re):
            done = old["done"]
            store = {k: old[k] for k in KEYS}
            print(f"resuming: {done.sum()} / {done.size} sweeps already done")

    tasks = [((mi, j), r, np.stack([data.x[test[j]], reco[mi, j]], 1), args.re[r], None)
             for mi in range(M) for j in range(T) for r in range(R) if not done[mi, j, r]]
    print(f"{len(tasks)} XFOIL sweeps to run on {args.workers} workers", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    init = (args.xfoil, xl.TIMEOUT, xl.MAX_ITER, xl.SUB_STEP, xl.N_PANELS)   # same settings as the labels
    t0 = time.time()
    with mp.Pool(args.workers, initializer=xl.init_worker, initargs=init) as pool:
        for n, ((mi, j), r, res) in enumerate(pool.imap_unordered(xl.run_one, tasks), 1):
            for k in KEYS:
                store[k][mi, j, r] = res[k]
            done[mi, j, r] = True
            if n % 10 == 0 or n == len(tasks):
                xl.save_checkpoint(str(SWEEPS), done=done, Re=np.array(args.re), runs=runs,
                                   names=data.names[test], reco=reco, **store)
                rate = (time.time() - t0) / n
                print(f"{n}/{len(tasks)} sweeps, ~{rate * (len(tasks) - n) / 60:.0f} min left", flush=True)


# ---------------------------------------------------------------------------- features
def features(cl, cd, cm):
    """Aerodynamic features per airfoil from (N, A) curves; NaN where XFOIL gave too few points."""
    f = {k: v[:, 0] for k, v in xl.summary_labels(cl[:, None], cd[:, None], cm[:, None]).items()}
    f["CL0"] = cl[:, list(xl.ALPHA).index(0.0)]
    lin = (xl.ALPHA >= -2) & (xl.ALPHA <= 6)
    slope = np.full(len(cl), np.nan)
    for i in range(len(cl)):
        ok = lin & np.isfinite(cl[i])
        if ok.sum() >= 3:
            slope[i] = np.polyfit(xl.ALPHA[ok], cl[i, ok], 1)[0]
    f["CL_alpha"] = slope
    return f


def difference(f_reco, f_orig, relative):
    d = f_reco - f_orig
    return 100 * d / np.abs(f_orig) if relative else d


# ---------------------------------------------------------------------------- plots
def plot_feature_differences(models, diffs, out, plt, colors):
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.2))
    for ax, (key, label, _) in zip(axes.flat, FEATURES):
        vals = [d[key][np.isfinite(d[key])] for d in diffs]
        allv = np.concatenate(vals)
        lim = np.quantile(np.abs(allv), 0.98) if len(allv) else 1.0
        bins = np.linspace(-lim, lim, 41)
        for m, v, color in zip(models, vals, colors):
            ax.hist(np.clip(v, -lim, lim), bins=bins, histtype="step", lw=2, color=color, label=m["label"])
        ax.axvline(0, color="#c4c4c4", lw=1)
        ax.set_xlabel(label)
    for ax in axes[:, 0]:
        ax.set_ylabel("test airfoils")
    axes[0, 0].legend(labelcolor="#666666", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_error_vs_alpha(models, reco, orig, out, plt, colors):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for m, rec, color in zip(models, reco, colors):
        d_cl = np.abs(rec["CL"] - orig["CL"])
        d_cd = 100 * np.abs(rec["CD"] - orig["CD"]) / orig["CD"]
        d_cm = np.abs(rec["CM"] - orig["CM"])
        for ax, d in zip(axes, (d_cl, d_cd, d_cm)):
            ax.plot(xl.ALPHA, np.nanmedian(d, 0), color=color, label=m["label"])
    for ax, label in zip(axes, ("median |Δ C_L|", "median |Δ C_D| (%)", "median |Δ C_M|")):
        ax.set_xlabel("α (deg)")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    axes[0].legend(labelcolor="#666666")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_parity(models, f_reco, f_orig, out, plt, colors):
    keys = [("CLmax", "C_L,max"), ("LDmax", "(L/D)max"), ("CD_design", "C_D at C_L = 0.5")]
    fig, axes = plt.subplots(len(keys), len(models), figsize=(3.6 * len(models), 3.4 * len(keys)), squeeze=False)
    for row, (key, label) in enumerate(keys):
        both = np.concatenate([f_orig[key]] + [f[key] for f in f_reco])
        lo, hi = np.nanquantile(both, [0.005, 0.995])
        for col, (m, f, color) in enumerate(zip(models, f_reco, colors)):
            ax = axes[row, col]
            ax.plot([lo, hi], [lo, hi], color="#c4c4c4", lw=1)
            ax.scatter(f_orig[key], f[key], s=8, color=color, linewidths=0)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.set_xlabel(f"{label}, original")
            ax.set_ylabel(f"{label}, {m['label']}")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_geometry_vs_aero(models, rmse, diffs, out, plt, colors, plain_log):
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    for m, r, d, color in zip(models, rmse, diffs, colors):
        y = np.abs(d["LDmax"])
        ok = np.isfinite(y) & (y > 0)
        ax.scatter(r[ok] * 1e3, y[ok], s=9, color=color, linewidths=0, label=m["label"], alpha=0.8)
    plain_log(ax, "x")
    plain_log(ax, "y")
    ax.set_xlabel("shape reconstruction RMSE (10⁻³ c)")
    ax.set_ylabel("|Δ (L/D)max| (%)")
    ax.legend(labelcolor="#666666", markerscale=2)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_polars(models, reco, orig, picks, names, out, plt, colors):
    fig, axes = plt.subplots(len(picks), 2, figsize=(10, 3.2 * len(picks)), squeeze=False)
    for row, j in enumerate(picks):
        ax_l, ax_p = axes[row]
        ax_l.plot(xl.ALPHA, orig["CL"][j], color="#c4c4c4", lw=3, label="original")
        ax_p.plot(orig["CD"][j] * 1e4, orig["CL"][j], color="#c4c4c4", lw=3, label="original")
        for m, rec, color in zip(models, reco, colors):
            ax_l.plot(xl.ALPHA, rec["CL"][j], color=color, lw=1.5, ls="--", marker=".", label=m["label"])
            ax_p.plot(rec["CD"][j] * 1e4, rec["CL"][j], color=color, lw=1.5, ls="--", marker=".", label=m["label"])
        ax_l.text(0.03, 0.95, names[j], transform=ax_l.transAxes, va="top", color="#191919")
        ax_l.set_ylabel("C_L")
        ax_p.set_ylabel("C_L")
        if row == len(picks) - 1:
            ax_l.set_xlabel("α (deg)")
            ax_p.set_xlabel("C_D (drag counts, 10⁻⁴)")
    axes[0, 1].legend(labelcolor="#666666", fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def analyze(models, data, re_plot):
    import matplotlib.pyplot as plt
    from evaluate import pick_examples, plain_log

    sw = np.load(SWEEPS)
    r = int(np.argmin(np.abs(sw["Re"] - re_plot)))
    assert sw["done"][..., r].all(), f"sweeps at Re = {sw['Re'][r]:.0e} are not finished yet"
    test = data.idx["test"]
    labels = np.load(SRC / "data" / "xfoil_labels.npz")
    assert list(labels["names"][test]) == list(sw["names"]), "label file and test split disagree"
    r_lab = int(np.argmin(np.abs(labels["Re"] - sw["Re"][r])))
    orig = {k: labels[k][test, r_lab] for k in KEYS}
    reco = [{k: sw[k][mi, :, r] for k in KEYS} for mi in range(len(models))]
    colors = [m["color"] for m in models]

    f_orig = features(orig["CL"], orig["CD"], orig["CM"])
    f_reco = [features(rec["CL"], rec["CD"], rec["CM"]) for rec in reco]
    diffs = [{k: difference(f[k], f_orig[k], rel) for k, _, rel in FEATURES} for f in f_reco]
    rmse = [np.sqrt(((sw["reco"][mi] - data.y[test]) ** 2).mean(1)) for mi in range(len(models))]

    rows = []
    conv_orig = np.isfinite(orig["CL"]).mean()
    for m, rec, d, rm in zip(models, reco, diffs, rmse):
        row = {"model": m["label"], "Re": float(sw["Re"][r]), "n_test": len(test),
               "converged_points_original_%": 100 * conv_orig,
               "converged_points_reconstruction_%": 100 * np.isfinite(rec["CL"]).mean()}
        for key, _, rel in FEATURES:
            v = np.abs(d[key][np.isfinite(d[key])])
            unit = "%" if rel else "abs"
            row[f"{key}_median_{unit}"] = np.median(v) if len(v) else np.nan
            row[f"{key}_p90_{unit}"] = np.quantile(v, 0.9) if len(v) else np.nan
            row[f"{key}_n"] = len(v)
        ok = np.isfinite(d["LDmax"])
        row["spearman_rmse_vs_LDmax_err"] = spearman(rm[ok], np.abs(d["LDmax"][ok]))
        rows.append(row)
    with open(OUT / "aero_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    plot_feature_differences(models, diffs, OUT / "feature_differences.png", plt, colors)
    plot_error_vs_alpha(models, reco, orig, OUT / "error_vs_alpha.png", plt, colors)
    plot_parity(models, f_reco, f_orig, OUT / "parity.png", plt, colors)
    plot_geometry_vs_aero(models, rmse, diffs, OUT / "geometry_vs_aero.png", plt, colors, plain_log)
    plot_polars(models, reco, orig, pick_examples(data), sw["names"], OUT / "polars.png", plt, colors)

    print(f"Re = {sw['Re'][r]:.0e}; converged points: original {100 * conv_orig:.1f}%")
    for row in rows:
        print(f"  {row['model']:<12} reco converged {row['converged_points_reconstruction_%']:.1f}% | "
              f"median |Δ(L/D)max| {row['LDmax_median_%']:.1f}% | median |ΔCLmax| {row['CLmax_median_abs']:.3f} | "
              f"median |ΔCD@0.5| {row['CD_design_median_%']:.1f}%")
    print(f"saved plots and aero_metrics.csv in {OUT}")


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", help="run folders (default: every finished run in runs/)")
    p.add_argument("--xfoil", default="xfoil", help="path to the XFOIL executable")
    p.add_argument("--re", type=float, nargs="*", default=[1e6])
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args()

    import yaml
    from evaluate import LABELS, load_run
    from train import ROOT, prepare_data

    runs = [Path(r) for r in args.runs] or sorted((ROOT / "runs").iterdir())
    if args.analyze_only and not args.runs and SWEEPS.exists():   # the models whose sweeps were computed
        runs = [ROOT / "runs" / name for name in np.load(SWEEPS)["runs"]]
    runs = [r for r in runs if (r / "checkpoints" / "best.pt").exists()
            and yaml.safe_load(open(r / "run.yaml"))["status"] == "finished"]
    models = sorted((load_run(r) for r in runs), key=lambda m: list(LABELS).index(m["cfg"]["model"]))
    data = prepare_data(models[0]["cfg"])

    if not args.analyze_only:
        run_sweeps(args, models, data)
    analyze(models, data, 1e6 if 1e6 in args.re else args.re[0])


if __name__ == "__main__":
    main()
