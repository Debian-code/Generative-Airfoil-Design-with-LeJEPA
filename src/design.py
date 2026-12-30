"""Latent-space airfoil design: start from an existing airfoil (the anchor), move its latent z to raise the
predicted L/D at CL = 0.5 while keeping the anchor's lift margin, moment, structure and a valid smooth shape.
Every network is frozen: only z is optimized. The final designs are checked with XFOIL.

    loss = -(L/D mean - kappa * L/D std) / (L/D)_anchor        ensemble of MLP heads: pessimistic objective
           + alpha * ||z - z0||^2 / d                          trust region around the anchor
           + prior(z)                                           stay inside the training latent distribution
           + w * sum(constraint violations^2)                  relative to the decoded anchor

The decoded shape is projected onto a CST basis (Bernstein polynomials, order --cst, 12 by default) before
anything else, so every design is smooth by construction (the raw decoder output is ~10x rougher than real
airfoils). Aerodynamic quantities come from the heads (CD_design -> L/D, CLmax, CM_design); every geometric quantity is
computed exactly from the decoded shape (differentiable), never from a head.

--aero neuralfoil (hybrid): same latent search, but the decoded CST shape is scored by NeuralFoil (ported to torch
in neuralfoil_torch.py) instead of the heads: L/D at the alpha where NeuralFoil's CL = 0.5 (Newton solve), CLmax =
smooth max of CL over the XFOIL alpha grid, CM at the design point. The ensemble std term is replaced by
NeuralFoil's analysis_confidence >= min(0.9, anchor's), exactly as in baseline_neuralfoil.py.

Usage
    python src/design.py --xfoil /path/to/xfoil
    python src/design.py --run runs/2026-12-13_141948_sigreg_ae_L --anchors goe359 s102b --no-xfoil
    python src/design.py --aero neuralfoil --xfoil ...
Outputs: report/design/<run>_cst<n>[_neuralfoil]/  designs.npz, results.csv, shapes.png, gains.png, polars.png, history.png
"""

import argparse
import csv
import multiprocessing as mp
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC / "Regression_Head"))

import matplotlib.pyplot as plt  # noqa: E402

import xfoil_labels as xl  # noqa: E402
from aero_eval import features  # noqa: E402
from evaluate import load_run  # noqa: E402
from load_data import LE_INDEX  # noqa: E402
from monitoring import CONTEXT, INK, INK_2  # noqa: E402
from train import ROOT  # noqa: E402
from train_heads import TARGETS, MLPHead, encode, fit, load_split, load_targets, to_model_space  # noqa: E402

DEFAULT_RUN = ROOT / "runs" / "2026-12-13_141948_sigreg_ae_L"
CL_DESIGN = 0.5
ANCHOR_LABEL = "anchor (decoded)"                  # baseline_neuralfoil.py sets "anchor (CST fit)"
ORANGE, AQUA = "#f47230", "#00b894"


# ---------------------------------------------------------------------------- ensemble of heads
def ensemble(m, args):
    """K MLP heads with different seeds on the frozen z (cached in <run>/heads/ensemble.pt)."""
    path = m["run"] / "heads" / "ensemble.pt"
    if path.exists():
        e = torch.load(path)
        if e["k"] == args.k:
            heads = []
            for state in e["states"]:
                h = MLPHead(e["z_dim"], len(TARGETS))
                h.load_state_dict(state)
                heads.append(h.eval())
            return heads, e["mean"].numpy(), e["std"].numpy()
    Z, names = encode(m, args.geometry)
    idx = load_split(m["run"], names)
    Y = load_targets(names, args.labels, args.geometry, 1e6)[0]
    T = to_model_space(Y)
    mu, sd = np.nanmean(T[idx["train"]], 0), np.nanstd(T[idx["train"]], 0)
    sd = np.where(sd > 0, sd, 1.0)
    Tn = (T - mu) / sd
    mask = np.isfinite(Tn).astype(np.float32)
    fit_args = SimpleNamespace(epochs=500, patience=30, batch_size=64, lr=1e-3, weight_decay=1e-4, seed=0)
    heads = []
    for k in range(args.k):
        fit_args.seed = k
        torch.manual_seed(k)
        h, _ = fit(MLPHead(Z.shape[1], len(TARGETS)), Z, np.nan_to_num(Tn), mask, idx, fit_args)
        heads.append(h)
        print(f"  ensemble head {k + 1}/{args.k} trained")
    torch.save({"k": args.k, "z_dim": Z.shape[1], "mean": torch.as_tensor(mu), "std": torch.as_tensor(sd), "targets": TARGETS,
                "states": [h.state_dict() for h in heads]}, path)
    return heads, mu, sd


# ---------------------------------------------------------------------------- differentiable geometry
class Geometry:
    """Geometric quantities of a decoded y (199,) on the anchor's x stations, in torch."""

    def __init__(self, x):
        self.xu = x[LE_INDEX::-1].copy()                  # upper surface, LE -> TE (x increasing)
        xl_ = x[LE_INDEX:]                                # lower surface, LE -> TE
        n = len(self.xu)
        eye = np.eye(len(xl_))
        W = np.stack([np.interp(self.xu, xl_, eye[j]) for j in range(len(xl_))], axis=1)
        self.W = torch.as_tensor(W, dtype=torch.float32)  # lower surface interpolated on the upper stations
        self.xu_t = torch.as_tensor(self.xu, dtype=torch.float32)
        dx = np.diff(self.xu)
        self.trap = torch.as_tensor(np.r_[dx, 0] / 2 + np.r_[0, dx] / 2, dtype=torch.float32)
        self.at = {q: torch.as_tensor([np.interp(q, self.xu, e) for e in np.eye(n)], dtype=torch.float32)
                   for q in (0.02, 0.25, 0.65)}                # interpolation weights: t(q) = at[q] @ t
        self.smooth_zone = torch.as_tensor((self.xu > 0.05) & (self.xu < 0.95))

    def __call__(self, y):
        yu, yl = y[: LE_INDEX + 1].flip(0), self.W @ y[LE_INDEX:]
        t = yu - yl
        area = (self.trap * t).sum()
        y_c = (self.trap * (yu ** 2 - yl ** 2) / 2).sum() / area          # centroid height
        ixx = (self.trap * (yu ** 3 - yl ** 3) / 3).sum() - area * y_c ** 2
        return {"t_max": t.max(), "t_nose": self.at[0.02] @ t, "t_25": self.at[0.25] @ t,
                "t_65": self.at[0.65] @ t, "te": y[0] - y[-1], "area": area, "Ixx": ixx,
                "crossing": torch.relu(-t[1:]).square().sum(), "rough": self.roughness(y)}

    def roughness(self, y):
        """Mean squared second derivative of both surfaces away from LE and TE: the wiggles XFOIL hates."""
        x, zone = self.xu_t, self.smooth_zone[1:-1]
        out = 0.0
        for s in (y[: LE_INDEX + 1].flip(0), self.W @ y[LE_INDEX:]):          # upper, lower (on the upper stations)
            d1 = torch.diff(s) / torch.diff(x)
            d2 = torch.diff(d1) / ((x[2:] - x[:-2]) / 2)
            out = out + d2[zone].square().mean()
        return out


# ---------------------------------------------------------------------------- design loop
def make_tools(m, heads, mu, sd, Z_train):
    ckpt = torch.load(m["run"] / "checkpoints" / "best.pt")
    y_mean = torch.as_tensor(ckpt["y_mean"], dtype=torch.float32)
    y_scale = torch.as_tensor(ckpt["y_scale"], dtype=torch.float32)
    le = torch.ones(len(y_mean))
    le[LE_INDEX] = 0.0
    decoder = m["decoder"].eval()
    for net in [decoder, *heads]:
        for p in net.parameters():
            p.requires_grad_(False)
    if heads:
        mu_t, sd_t = torch.as_tensor(mu, dtype=torch.float32), torch.as_tensor(sd, dtype=torch.float32)
    i_cd, i_cm, i_cl = (TARGETS.index(k) for k in ("CD_design", "CM_design", "CLmax"))

    def decode(z):
        return (decoder(z[None]).reconstruction[0] * y_scale + y_mean) * le     # LE point is exactly 0

    def aero(z, y=None):
        T = torch.stack([h(z[None])[0] for h in heads]) * sd_t + mu_t            # (K, n_targets)
        ld = CL_DESIGN / T[:, i_cd].exp()
        return {"LD": ld.mean(), "LD_std": ld.std(), "CM": T[:, i_cm].mean(), "CLmax": T[:, i_cl].mean()}

    zt = torch.as_tensor(Z_train, dtype=torch.float32)
    z_mu = zt.mean(0)
    prec = torch.linalg.inv(torch.cov(zt.T) + 1e-4 * torch.eye(zt.shape[1]))

    def mahalanobis(z):
        d = z - z_mu
        return d @ prec @ d

    m2_q99 = float(np.percentile([mahalanobis(z).item() for z in zt], 99))
    return decode, aero, mahalanobis, m2_q99


def neuralfoil_aero(x, model, softness=0.01):
    """aero(z, y) from NeuralFoil on the CST fit of y (anchor stations x), Re = 1e6. alpha(CL = 0.5) is found by
    Newton without gradient, then one last differentiable Newton step gives the implicit-function gradient
    d alpha / d shape (exact at the solution)."""
    from neuralfoil_torch import kulfan_matrix
    K = kulfan_matrix(x).float()
    grid = torch.linspace(-4, 12, 33)
    alpha_xf = torch.as_tensor(xl.ALPHA, dtype=torch.float32)

    def aero(z, y):
        k = K @ y
        with torch.no_grad():
            cl = model(k, grid)["CL"]
            top = int(cl.argmax())
            a = float(np.interp(CL_DESIGN, cl[: top + 1].numpy(), grid[: top + 1].numpy())) if cl[top] > CL_DESIGN \
                else float(grid[top])
            for _ in range(3):
                c = model(k, torch.tensor([a, a + 0.01]))["CL"]
                a -= float((c[0] - CL_DESIGN) / ((c[1] - c[0]) / 0.01).clamp(min=1e-3))
            c = model(k, torch.tensor([a, a + 0.01]))["CL"]
            slope = ((c[1] - c[0]) / 0.01).clamp(min=1e-3)
        a_t = torch.tensor([a])
        a_t = a_t - (model(k, a_t)["CL"] - CL_DESIGN) / slope          # value a, gradient -dCL/dshape / slope
        out = model(k, a_t)
        cl_grid = model(k, alpha_xf)["CL"]
        return {"LD": (out["CL"] / out["CD"])[0], "LD_std": torch.zeros(()), "CM": out["CM"][0],
                "CLmax": softness * torch.logsumexp(cl_grid / softness, 0),
                "conf": out["analysis_confidence"][0], "alpha": a_t[0]}
    return aero


def cst_projection(x, n):
    """(199, 199) linear map: least-squares projection of each surface onto a CST shape of order n,
        y(x) = sqrt(x) (1 - x) * sum_i A_i B_i^n(x) + x * y_TE      (B_i^n: Bernstein polynomials)
    with x / c in [0, 1] along the surface. The LE (y = 0) and TE points are kept; every other point is
    replaced by the smooth CST fit, so the projected shape is smooth by construction."""
    from math import comb
    P = np.zeros((len(x), len(x)))
    for idx in (np.arange(LE_INDEX, -1, -1), np.arange(LE_INDEX, len(x))):      # upper, lower: LE -> TE
        xs = np.clip(x[idx], 0, None)
        xs = xs / xs.max()
        phi = np.stack([comb(n, i) * xs ** i * (1 - xs) ** (n - i) for i in range(n + 1)], 1)
        phi *= (np.sqrt(xs) * (1 - xs))[:, None]                                   # class function
        select = np.zeros((len(idx), len(x)))
        select[np.arange(len(idx)), idx] = 1
        te_line = np.zeros((len(idx), len(x)))
        te_line[:, idx[-1]] = xs                                                   # x * y_TE
        fit = (xs > 0) & (xs < 1)
        P[idx] = phi @ np.linalg.pinv(phi[fit]) @ (select - te_line)[fit] + te_line
    P[LE_INDEX] = 0
    return torch.as_tensor(P, dtype=torch.float32)


def close_te(y):
    """Sharp-TE airfoils can decode with the upper TE point slightly BELOW the lower one (a crossed TE that
    XFOIL cannot solve). A negative gap is closed at the midpoint; a positive gap is left untouched."""
    mid, half = (y[0] + y[-1]) / 2, torch.relu(y[0] - y[-1]) / 2
    return torch.cat([(mid + half)[None], y[1:-1], (mid - half)[None]])


def design_one(z0, x, tools, args):
    decode_raw, aero, mahalanobis, m2_q99 = tools
    if args.aero == "neuralfoil":
        aero = neuralfoil_aero(x, args.nf_model)
    geom = Geometry(x)
    P = cst_projection(x, args.cst) if args.cst > 0 else None

    def decode(z):
        y = close_te(decode_raw(z))
        return P @ y if P is not None else y                       # decoder -> valid TE -> smooth CST shape
    with torch.no_grad():
        g0, a0 = geom(decode(z0)), aero(z0, decode(z0))
    d = len(z0)

    def penalties(g, a):
        rel = lambda v, ref: torch.relu(ref - v) / ref.abs().clamp(min=1e-6)     # noqa: E731
        p = {
            "CLmax": rel(a["CLmax"], a0["CLmax"]),                        # keep the stall margin
            "CM": torch.relu((a0["CM"] - args.cm_tol) - a["CM"]) / args.cm_tol,  # no more nose-down than anchor - tol
            "t_max": rel(g["t_max"], g0["t_max"]),
            "t_25": rel(g["t_25"], g0["t_25"]),                           # front spar
            "t_65": rel(g["t_65"], g0["t_65"]),                           # rear spar
            "t_nose": rel(g["t_nose"], g0["t_nose"]),                     # LE radius proxy
            "Ixx": rel(g["Ixx"], g0["Ixx"]),                              # bending stiffness
            "te": rel(g["te"], 0.8 * g0["te"]) if g0["te"] > 1e-5 else torch.relu(-g["te"]),
            "crossing": g["crossing"] * 1e4,
            "rough": torch.relu(g["rough"] / g0["rough"] - args.rough_tol),
        }
        if "conf" in a:                                                    # NeuralFoil: stay where it is reliable
            c_min = min(0.9, a0["conf"].item())
            p["confidence"] = torch.relu(c_min - a["conf"]) / c_min
        return {k: v.square() for k, v in p.items()}

    z = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=args.lr)
    history = []
    for step in range(args.steps + 1):
        y = decode(z)
        g, a = geom(y), aero(z, y)
        pen = penalties(g, a)
        objective = -(a["LD"] - args.kappa * a["LD_std"]) / a0["LD"]
        loss = (objective + args.alpha * (z - z0).square().sum() / d
                + args.prior * torch.relu(mahalanobis(z) / m2_q99 - 1).square()
                + args.w * sum(pen.values()))
        history.append([step, a["LD"].item(), a["LD_std"].item(), sum(pen.values()).item(),
                        (z - z0).norm().item()])
        if step == args.steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        zf = z.detach()
        y0, yf = decode(z0).numpy(), decode(zf).numpy()
        gf, af = geom(decode(zf)), aero(zf, decode(zf))
    info = {"pred0": {k: v.item() for k, v in a0.items()}, "pred": {k: v.item() for k, v in af.items()},
            "geo0": {k: v.item() for k, v in g0.items()}, "geo": {k: v.item() for k, v in gf.items()},
            "violations": {k: v.sqrt().item() for k, v in pen.items()}}
    return zf.numpy(), y0, yf, np.array(history), info


# ---------------------------------------------------------------------------- XFOIL check
def xfoil_check(shapes, args):
    """shapes: list of (key, x, y). Returns {key: (CL, CD, CM)} over xl.ALPHA at Re = 1e6."""
    tasks = [(key, 0, np.stack([x, y], 1), 1e6, None) for key, x, y in shapes]
    init = (args.xfoil, xl.TIMEOUT, xl.MAX_ITER, xl.SUB_STEP, xl.N_PANELS)
    out = {}
    with mp.Pool(args.workers, initializer=xl.init_worker, initargs=init) as pool:
        for n, (key, _, res) in enumerate(pool.imap_unordered(xl.run_one, tasks), 1):
            out[key] = (res["CL"], res["CD"], res["CM"])
            print(f"  XFOIL {n}/{len(tasks)}", flush=True)
    return out


# ---------------------------------------------------------------------------- figures
def label_corner(ax, text):
    ax.text(0.02, 0.97, text, transform=ax.transAxes, va="top", fontsize=8.5, color=INK)


def plot_shapes(rows, out):
    n_cols = 2
    n_rows = int(np.ceil(len(rows) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 2.3 * n_rows), squeeze=False)
    for ax, r in zip(axes.flat, rows):
        ax.plot(r["x"], r["y_orig"], color=CONTEXT, lw=3, label="original")
        ax.plot(r["x"], r["y0"], color=INK_2, lw=1, ls="--", label=ANCHOR_LABEL)
        ax.plot(r["x"], r["yf"], color=ORANGE, lw=1.4, label="design")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlim(-0.03, 1.03)
        label_corner(ax, r["name"])
        ax.set_xlabel("x / c")
        ax.set_ylabel("y / c")
    for ax in list(axes.flat)[len(rows):]:
        ax.axis("off")
    axes[0, 0].legend(loc="lower right", fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_gains(rows, out):
    names = [r["name"] for r in rows]
    pred = np.array([100 * (r["pred_LD"] / r["pred_LD0"] - 1) for r in rows])
    xf = np.array([100 * (r["xfoil_LD"] / r["xfoil_LD0"] - 1) for r in rows])
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1.2))
    ax.axvline(0, color=CONTEXT, lw=1)
    for i in y:
        ax.plot([pred[i], xf[i]] if np.isfinite(xf[i]) else [pred[i]] * 2, [i, i], color=CONTEXT, lw=1.5, zorder=1)
    ax.scatter(pred, y, color=INK_2, s=30, zorder=2, label="predicted by the heads")
    ax.scatter(xf, y, color=ORANGE, s=40, zorder=3, label="XFOIL")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("L/D gain at C_L = 0.5 vs decoded anchor (%)")
    ax.legend(loc="lower right", fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_polars(rows, polars, out):
    n_cols = 4
    n_rows = int(np.ceil(len(rows) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.0 * n_rows), squeeze=False, sharey=False)
    for ax, r in zip(axes.flat, rows):
        for key, color, ls, lab in (("orig", CONTEXT, "-", "original"), ("anchor", INK_2, "--", ANCHOR_LABEL),
                                    ("design", ORANGE, "-", "design")):
            cl, cd, _ = polars[(r["name"], key)]
            ok = np.isfinite(cl) & np.isfinite(cd)
            ax.plot(cl[ok], (cl / cd)[ok], ls, color=color, lw=2.2 if key == "orig" else 1.4, marker="o", ms=2.5,
                    label=lab)
        ax.axvline(CL_DESIGN, color=CONTEXT, lw=0.8, ls=":")
        label_corner(ax, r["name"])
        ax.set_xlabel("C_L")
        ax.set_ylabel("L / D")
    for ax in list(axes.flat)[len(rows):]:
        ax.axis("off")
    axes[0, 0].legend(loc="lower right", fontsize=7.5, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_history(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    for r in rows:
        h = r["history"]
        axes[0].plot(h[:, 0], 100 * (h[:, 1] / h[0, 1] - 1), color=ORANGE, lw=1, alpha=0.7)
        axes[1].plot(h[:, 0], h[:, 3], color=ORANGE, lw=1, alpha=0.7)
        axes[2].plot(h[:, 0], h[:, 4], color=ORANGE, lw=1, alpha=0.7)
    axes[0].set_ylabel("predicted L/D gain (%)")
    axes[1].set_ylabel("constraint penalty")
    axes[1].set_yscale("symlog", linthresh=1e-6)
    axes[2].set_ylabel("‖z − z₀‖")
    for ax in axes:
        ax.set_xlabel("optimization step")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------- main
def pick_anchors(names, idx, labels_file, n):
    """n test airfoils with an XFOIL L/D label, spread over t/c."""
    lab = np.load(labels_file)
    pos = {k: i for i, k in enumerate(lab["names"].astype(str))}
    j = int(np.argmin(np.abs(lab["Re"] - 1e6)))
    test = [i for i in idx["test"] if names[i] in pos and np.isfinite(lab["LD_design"][pos[names[i]], j])]
    t = np.array([lab["coords"][pos[names[i]], :, 1].max() - lab["coords"][pos[names[i]], :, 1].min() for i in test])
    order = np.argsort(t)
    return [test[order[int(q)]] for q in np.linspace(0, len(test) - 1, n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=str(DEFAULT_RUN))
    p.add_argument("--labels", default=str(SRC / "data" / "xfoil_labels.npz"))
    p.add_argument("--geometry", default=str(SRC / "data" / "airfoil_dataset.npz"))
    p.add_argument("--anchors", nargs="*", help="airfoil names (default: --n-anchors test airfoils)")
    p.add_argument("--n-anchors", type=int, default=8)
    p.add_argument("--k", type=int, default=5, help="heads in the ensemble")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--alpha", type=float, default=0.02, help="trust-region weight")
    p.add_argument("--prior", type=float, default=1.0, help="weight of the latent-distribution penalty")
    p.add_argument("--kappa", type=float, default=1.0, help="L/D objective = mean - kappa * ensemble std")
    p.add_argument("--w", type=float, default=100.0, help="constraint weight")
    p.add_argument("--cm-tol", type=float, default=0.02)
    p.add_argument("--rough-tol", type=float, default=1.1, help="roughness at most this x the anchor's")
    p.add_argument("--cst", type=int, default=12, help="CST order of the smoothing projection (0: off)")
    p.add_argument("--aero", choices=("heads", "neuralfoil"), default="heads",
                   help="aerodynamic model scoring the decoded shape: our MLP heads, or NeuralFoil (hybrid)")
    p.add_argument("--tag", default="", help="suffix of the output folder (e.g. _n24)")
    p.add_argument("--nf-size", default="xlarge", help="NeuralFoil model size (--aero neuralfoil)")
    p.add_argument("--xfoil", default="xfoil")
    p.add_argument("--no-xfoil", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    if args.aero == "neuralfoil":
        from neuralfoil_torch import NeuralFoil
        args.nf_model = NeuralFoil(args.nf_size).float()
        m_ = args.nf_model
        m_.W, m_.b = [w.float() for w in m_.W], [b.float() for b in m_.b]
        m_.mean, m_.inv_cov = m_.mean.float(), m_.inv_cov.float()

    m = load_run(Path(args.run).resolve())
    print(f"encoder: {m['label']} ({m['run'].name})")
    heads, mu, sd = ensemble(m, args) if args.aero == "heads" else ([], None, None)   # hybrid: no heads
    Z, names = encode(m, args.geometry)
    idx = load_split(m["run"], names)
    tools = make_tools(m, heads, mu, sd, Z[idx["train"]])
    data = np.load(args.geometry)
    coords = data["coords"]
    anchors = ([list(names).index(a) for a in args.anchors] if args.anchors
               else pick_anchors(names, idx, args.labels, args.n_anchors))

    out = ROOT / "report" / "design" / (m["run"].name + (f"_cst{args.cst}" if args.cst > 0 else "")
                                           + ("_neuralfoil" if args.aero == "neuralfoil" else "") + args.tag)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in anchors:
        x = coords[i, :, 0]
        zf, y0, yf, hist, info = design_one(torch.as_tensor(Z[i], dtype=torch.float32), x, tools, args)
        worst = max(info["violations"].items(), key=lambda kv: kv[1])
        print(f"  {names[i]:16s} predicted L/D {info['pred0']['LD']:6.1f} -> {info['pred']['LD']:6.1f} "
              f"({100 * (info['pred']['LD'] / info['pred0']['LD'] - 1):+5.1f}%), "
              f"|dz| {np.linalg.norm(zf - Z[i]):.2f}, worst violation {worst[0]} {worst[1]:.3f}")
        rows.append({"name": names[i], "x": x, "y_orig": coords[i, :, 1], "y0": y0, "yf": yf, "z0": Z[i], "zf": zf,
                     "history": hist, "pred_LD0": info["pred0"]["LD"], "pred_LD": info["pred"]["LD"], **info})

    polars = {}
    if not args.no_xfoil:
        shapes = [((r["name"], k), r["x"], r[f]) for r in rows
                  for k, f in (("orig", "y_orig"), ("anchor", "y0"), ("design", "yf"))]
        print(f"XFOIL check of {len(shapes)} shapes at Re = 1e6 ...", flush=True)
        polars = xfoil_check(shapes, args)
    for r in rows:
        for key in ("orig", "anchor", "design"):
            if (r["name"], key) in polars:
                cl, cd, cm = polars[(r["name"], key)]
                f = features(cl[None], cd[None], cm[None])
                r[f"xfoil_{key}"] = {k: float(v[0]) for k, v in f.items()}
        r["xfoil_LD0"] = r.get("xfoil_anchor", {}).get("LD_design", np.nan)
        r["xfoil_LD"] = r.get("xfoil_design", {}).get("LD_design", np.nan)

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["LD_design", "CLmax", "CM_design", "LDmax"]
        w.writerow(["anchor", "pred_LD_anchor", "pred_LD_design", "pred_gain_%",
                    *[f"xfoil_{k}_{s}" for s in ("orig", "anchor", "design") for k in cols], "xfoil_gain_%",
                    "t_max_anchor", "t_max_design", "Ixx_anchor", "Ixx_design", "dz_norm",
                    *[f"viol_{k}" for k in rows[0]["violations"]]])
        for r in rows:
            xf = [r.get(f"xfoil_{s}", {}).get(k, np.nan) for s in ("orig", "anchor", "design") for k in cols]
            w.writerow([r["name"], r["pred_LD0"], r["pred_LD"], 100 * (r["pred_LD"] / r["pred_LD0"] - 1), *xf,
                        100 * (r["xfoil_LD"] / r["xfoil_LD0"] - 1), r["geo0"]["t_max"], r["geo"]["t_max"],
                        r["geo0"]["Ixx"], r["geo"]["Ixx"], np.linalg.norm(r["zf"] - r["z0"]),
                        *r["violations"].values()])
    keys = ("orig", "anchor", "design")
    nan_polar = (np.full(len(xl.ALPHA), np.nan),) * 3
    pol = np.array([[polars.get((r["name"], k), nan_polar) for k in keys] for r in rows])   # (n, 3, 3, A)
    np.savez(out / "designs.npz", names=[r["name"] for r in rows], x=np.stack([r["x"] for r in rows]),
             y_orig=np.stack([r["y_orig"] for r in rows]), y_anchor=np.stack([r["y0"] for r in rows]),
             y_design=np.stack([r["yf"] for r in rows]), z_anchor=np.stack([r["z0"] for r in rows]),
             z_design=np.stack([r["zf"] for r in rows]), history=np.stack([r["history"] for r in rows]),
             pred_LD0=[r["pred_LD0"] for r in rows], pred_LD=[r["pred_LD"] for r in rows],
             has_xfoil=bool(polars), CL=pol[:, :, 0], CD=pol[:, :, 1], CM=pol[:, :, 2])
    make_figures(rows, polars, out)


def converged(rows):
    """Anchors whose decoded anchor AND design both give an XFOIL L/D at CL = 0.5."""
    keep = [r for r in rows if np.isfinite(r["xfoil_LD0"]) and np.isfinite(r["xfoil_LD"])]
    dropped = [r["name"] for r in rows if r not in keep]
    if dropped:
        print(f"  not plotted (XFOIL did not converge on the anchor or the design): {', '.join(dropped)}")
    return keep


def make_figures(rows, polars, out):
    if polars:
        rows = converged(rows)
    plot_shapes(rows, out / "shapes.png")
    plot_history(rows, out / "history.png")
    if polars:
        plot_gains(rows, out / "gains.png")
        plot_polars(rows, polars, out / "polars.png")
        print("\n  anchor           XFOIL L/D@CL0.5: original  anchor  design   gain   | CLmax anchor -> design")
        for r in rows:
            o, a, d = (r.get(f"xfoil_{s}", {}) for s in ("orig", "anchor", "design"))
            print(f"  {r['name']:16s} {o.get('LD_design', np.nan):24.1f} {a.get('LD_design', np.nan):7.1f} "
                  f"{d.get('LD_design', np.nan):7.1f} {100 * (r['xfoil_LD'] / r['xfoil_LD0'] - 1):+6.1f}% | "
                  f"{a.get('CLmax', np.nan):.2f} -> {d.get('CLmax', np.nan):.2f}")
    print(f"saved in {out}")


def replot(out):
    """Redraw the figures from designs.npz, without optimizing or running XFOIL."""
    d = np.load(out / "designs.npz")
    if "history" not in d.files:
        raise SystemExit("designs.npz is from an older version without polars: rerun design.py once.")
    polars, rows = {}, []
    for i, name in enumerate(d["names"].astype(str)):
        r = {"name": name, "x": d["x"][i], "y_orig": d["y_orig"][i], "y0": d["y_anchor"][i],
             "yf": d["y_design"][i], "history": d["history"][i],
             "pred_LD0": float(d["pred_LD0"][i]), "pred_LD": float(d["pred_LD"][i])}
        if d["has_xfoil"]:
            for k, key in enumerate(("orig", "anchor", "design")):
                cl, cd, cm = d["CL"][i, k], d["CD"][i, k], d["CM"][i, k]
                polars[(name, key)] = (cl, cd, cm)
                r[f"xfoil_{key}"] = {f: float(v[0]) for f, v in features(cl[None], cd[None], cm[None]).items()}
        r["xfoil_LD0"] = r.get("xfoil_anchor", {}).get("LD_design", np.nan)
        r["xfoil_LD"] = r.get("xfoil_design", {}).get("LD_design", np.nan)
        rows.append(r)
    make_figures(rows, polars, out)
    print(f"saved in {out}")


if __name__ == "__main__":
    if "--replot" in sys.argv:
        run = sys.argv[sys.argv.index("--replot") + 1] if len(sys.argv) > sys.argv.index("--replot") + 1 \
            else DEFAULT_RUN.name
        replot(ROOT / "report" / "design" / Path(run).name)
        sys.exit()
    main()
