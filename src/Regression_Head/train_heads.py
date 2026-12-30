"""Prediction heads on top of a FROZEN trained encoder: a linear probe and a small MLP.

The encoder (and decoder) are never modified: every airfoil is encoded once under no_grad, then the
heads are trained on (z, labels). Same train/val/test split as the encoder (read from split.json),
same y standardization (read from the checkpoint). For the VAE, z is the mean mu, never a sample.

Usage (one or several run folders; each gets its own heads/ subfolder):
    python src/Regression_Head/train_heads.py --model_dir runs/2026-12-13_141948_sigreg_ae_L
    python src/Regression_Head/train_heads.py --model_dir runs/*_S --labels src/data/xfoil_labels.npz

Outputs in <run>/heads/:
    heads.pt          probe + MLP weights, target names (output order), target mean/std, config
    targets.json      target names in output order and their standardization statistics
    results.csv       R2 / MAE (physical units) / n valid, per target, model and split
    pred_vs_true.png  MLP head, validation set, one panel per target
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import matplotlib.pyplot as plt  # noqa: E402

from evaluate import load_run  # noqa: E402   (also applies the shared plot style)
from monitoring import CONTEXT, INK, INK_2  # noqa: E402
from train import ROOT, encode_all  # noqa: E402

AERO = ["CD_design", "CM_design", "alpha_design", "CLmax", "LDmax", "alpha_LDmax"]
GEOMETRY = ["t_over_c", "x_max_thickness", "max_camber", "x_max_camber", "area", "Ixx", "LE_radius"]
TARGETS = AERO + GEOMETRY
LOG_TARGETS = {"CD_design"}                       # learned as log(CD), reported as CD
UNITS = {"alpha_design": "°", "alpha_LDmax": "°"}
DERIVED = "LD_design"                             # = CL_design / CD_design, computed from the CD prediction


# ---------------------------------------------------------------------------- heads
class LinearProbe(nn.Module):
    def __init__(self, d, n_out):
        super().__init__()
        self.net = nn.Linear(d, n_out)

    def forward(self, z):
        return self.net(z)


class MLPHead(nn.Module):
    def __init__(self, d, n_out, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, n_out))

    def forward(self, z):
        return self.net(z)


def masked_mse(pred, target, mask):
    """MSE over the valid entries only: a NaN label removes that target, not the whole airfoil."""
    return ((pred - target).square() * mask).sum() / mask.sum().clamp(min=1)


# ---------------------------------------------------------------------------- data
def load_split(run, names):
    """Indices into `names` of the encoder's own train / val / test airfoils."""
    with open(run / "split.json") as f:
        split = json.load(f)
    pos = {n: i for i, n in enumerate(names)}
    out = {}
    for part in ("train", "val", "test"):
        missing = [n for n in split[part]["names"] if n not in pos]
        if missing:
            raise SystemExit(f"{len(missing)} {part} airfoils of {run.name} are not in the dataset, "
                             f"e.g. {missing[:3]}: the split cannot be reproduced.")
        out[part] = np.array([pos[n] for n in split[part]["names"]])
    return out


def encode(m, geometry_file):
    """z for every airfoil of the dataset, with the run's own y standardization."""
    d = np.load(geometry_file)
    ckpt = torch.load(m["run"] / "checkpoints" / "best.pt")
    data = type("Data", (), {})()
    data.y = d["coords"][:, :, 1]
    data.mean = ckpt["y_mean"].numpy()
    data.scale = ckpt["y_scale"].numpy()
    m["encoder"].eval()
    for p in m["encoder"].parameters():
        p.requires_grad_(False)
    z = encode_all(m["cfg"], m["encoder"], data).numpy()       # no_grad; VAE -> mu
    return z, d["names"].astype(str)


def load_targets(names, labels_file, geometry_file, re):
    """(N, n_targets) raw labels in the order of `names` (NaN where unknown), plus LD_design and CL_design."""
    lab = np.load(labels_file)
    geo = np.load(geometry_file)
    j = int(np.argmin(np.abs(lab["Re"] - re)))
    if not np.isclose(lab["Re"][j], re):
        raise SystemExit(f"Re = {re:g} not in {labels_file}: {lab['Re']}")

    def by_name(file, key, col=None):
        pos = {n: i for i, n in enumerate(file["names"].astype(str))}
        out = np.full(len(names), np.nan)
        rows = np.array([pos.get(n, -1) for n in names])
        ok = rows >= 0
        v = file[key][rows[ok]]
        out[ok] = v[:, col] if col is not None else v
        return out

    Y = np.stack([by_name(lab, k, j) for k in AERO] + [by_name(geo, k) for k in GEOMETRY], axis=1)
    ld = by_name(lab, DERIVED, j)
    n_matched = np.isin(names, lab["names"].astype(str)).sum()
    return Y, ld, float(lab["CL_design"]), j, n_matched


def to_model_space(Y):
    """Raw labels -> learned quantities (log for CD). Non-positive CD becomes NaN."""
    T = Y.copy()
    for k, name in enumerate(TARGETS):
        if name in LOG_TARGETS:
            v = T[:, k]
            T[:, k] = np.where(v > 0, np.log(np.where(v > 0, v, 1.0)), np.nan)
    return T


def to_physical(T):
    Y = T.copy()
    for k, name in enumerate(TARGETS):
        if name in LOG_TARGETS:
            Y[:, k] = np.exp(Y[:, k])
    return Y


# ---------------------------------------------------------------------------- training
def fit(head, Z, T, mask, idx, args):
    torch.manual_seed(args.seed)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    tensors = {s: tuple(torch.as_tensor(a[idx[s]], dtype=torch.float32) for a in (Z, T, mask))
               for s in ("train", "val")}
    zt, tt, mt = tensors["train"]
    gen = torch.Generator().manual_seed(args.seed)
    best, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(args.epochs):
        head.train()
        for b in torch.randperm(len(zt), generator=gen).split(args.batch_size):
            loss = masked_mse(head(zt[b]), tt[b], mt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            train_loss = masked_mse(head(zt), tt, mt).item()
            val_loss = masked_mse(head(tensors["val"][0]), *tensors["val"][1:]).item()
        history.append((epoch, train_loss, val_loss))
        if val_loss < best - 1e-6:
            best, wait = val_loss, 0
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                break
    head.load_state_dict(best_state)
    head.eval()
    return head, history


def metrics(y_true, y_pred):
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    t, p = y_true[ok], y_pred[ok]
    if len(t) < 2:
        return float("nan"), float("nan"), int(len(t))
    r2 = 1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)
    return float(r2), float(np.mean(np.abs(t - p))), int(len(t))


# ---------------------------------------------------------------------------- report
def plot_pred_vs_true(Y, Yp, ld, ld_pred, idx, color, out):
    cols = TARGETS + [DERIVED]
    n_cols = 5
    n_rows = int(np.ceil(len(cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.2 * n_rows))
    for ax, name in zip(axes.flat, cols):
        if name == DERIVED:
            t, p = ld[idx], ld_pred[idx]
        else:
            k = TARGETS.index(name)
            t, p = Y[idx, k], Yp[idx, k]
        ok = np.isfinite(t) & np.isfinite(p)
        t, p = t[ok], p[ok]
        lo, hi = np.percentile(np.r_[t, p], [0.5, 99.5])
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=CONTEXT, lw=1, zorder=1)
        ax.scatter(t, p, s=9, color=color, alpha=0.7, lw=0, zorder=2)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        unit = f" ({UNITS[name]})" if name in UNITS else ""
        ax.set_xlabel(f"true {name}{unit}")
        ax.set_ylabel(f"predicted {name}{unit}")
        r2, mae, n = metrics(t, p)
        ax.text(0.04, 0.96, f"R² = {r2:.2f}\nMAE = {mae:.3g}\nn = {n}", transform=ax.transAxes,
                va="top", fontsize=8, color=INK)
    for ax in list(axes.flat)[len(cols):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_one(run, args):
    m = load_run(run)
    Z, names = encode(m, args.geometry)
    idx = load_split(run, names)
    Y, ld, cl_design, j, n_matched = load_targets(names, args.labels, args.geometry, args.re)
    print(f"\n{m['label']}  ({run.name})  z dim {Z.shape[1]}, "
          f"{n_matched}/{len(names)} airfoils matched in {Path(args.labels).name}, Re = {args.re:g}")

    T = to_model_space(Y)
    mu = np.nanmean(T[idx["train"]], axis=0)                       # training set only
    sd = np.nanstd(T[idx["train"]], axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Tn = (T - mu) / sd
    mask = np.isfinite(Tn).astype(np.float32)
    Tn = np.nan_to_num(Tn)

    heads, rows, preds = {}, [], {}
    for kind, make in (("probe", LinearProbe), ("mlp", MLPHead)):
        torch.manual_seed(args.seed)                                 # same init on every rerun
        head, hist = fit(make(Z.shape[1], len(TARGETS)), Z, Tn, mask, idx, args)
        best_epoch = min(hist, key=lambda h: h[2])[0]
        print(f"  {kind:5s} stopped at epoch {hist[-1][0] + 1}, best val loss {min(h[2] for h in hist):.4f} "
              f"(epoch {best_epoch + 1})")
        with torch.no_grad():
            Yp = to_physical(head(torch.as_tensor(Z, dtype=torch.float32)).numpy() * sd + mu)
        ld_pred = cl_design / Yp[:, TARGETS.index("CD_design")]
        heads[kind] = head
        preds[kind] = (Yp, ld_pred)
        for split in ("val", "test"):
            s = idx[split]
            for k, name in enumerate(TARGETS):
                rows.append([kind, split, name, *metrics(Y[s, k], Yp[s, k])])
            rows.append([kind, split, DERIVED, *metrics(ld[s], ld_pred[s])])

    out = run / "heads"
    out.mkdir(exist_ok=True)
    stats = {"targets": TARGETS, "log_targets": sorted(LOG_TARGETS), "mean": mu.tolist(), "std": sd.tolist(),
             "derived": {DERIVED: f"{cl_design} / CD_design"}, "Re": args.re,
             "labels": str(Path(args.labels).resolve().relative_to(ROOT)), "z_dim": int(Z.shape[1])}
    torch.save({"probe": heads["probe"].state_dict(), "mlp": heads["mlp"].state_dict(),
                "mlp_hidden": 64, **stats, "train_args": vars(args)}, out / "heads.pt")
    with open(out / "targets.json", "w") as f:
        json.dump(stats, f, indent=1)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "split", "target", "R2", "MAE", "n_valid"])
        w.writerows(rows)
    Yp_mlp, ld_pred_mlp = preds["mlp"]
    plot_pred_vs_true(Y, Yp_mlp, ld, ld_pred_mlp, idx["val"], m["color"], out / "pred_vs_true.png")

    table = {(r[0], r[1], r[2]): r[3:] for r in rows}
    print(f"  {'target':16s} {'n':>4s} | {'R² probe':>9s} {'R² MLP':>8s} | {'MAE probe':>10s} {'MAE MLP':>10s}"
          f"   (validation)")
    for name in TARGETS + [DERIVED]:
        (r2p, maep, n), (r2m, maem, _) = table[("probe", "val", name)], table[("mlp", "val", name)]
        print(f"  {name:16s} {n:4d} | {r2p:9.3f} {r2m:8.3f} | {maep:10.4g} {maem:10.4g}")
    print(f"  saved in {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", nargs="+", required=True, help="one or several run folders")
    p.add_argument("--labels", default=str(SRC / "data" / "xfoil_labels.npz"))
    p.add_argument("--geometry", default=str(SRC / "data" / "airfoil_dataset.npz"),
                   help="dataset with the coordinates and the geometric labels")
    p.add_argument("--re", type=float, default=1e6)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    np.random.seed(args.seed)
    for run in args.model_dir:
        run_one(Path(run).resolve(), args)


if __name__ == "__main__":
    main()
