"""Baseline for design.py: the same design problem solved the classical way, with CST (Kulfan) shape parameters,
NeuralFoil as the aerodynamic model and IPOPT as the optimizer (AeroSandbox's Opti stack).

Same anchors, objective and constraints as design.py, all relative to the anchor's own CST fit:
    maximize   L/D at CL = 0.5, Re = 1e6                    (alpha is a variable, CL = 0.5 is a constraint)
    subject to CLmax >= anchor   (smooth max of CL over the XFOIL angle grid, -4..12 deg)
               CM >= anchor CM - 0.02
               t(x of anchor max thickness), t(0.25), t(0.65), t(0.02) >= anchor;  Ixx >= anchor
               TE thickness >= 0.8 * anchor;  thickness >= 0 everywhere
               CST wiggliness <= 2 x anchor                (AeroSandbox's tutorial smoothness constraint)
               NeuralFoil analysis_confidence >= min(0.9, anchor)   (its own "stay where I am reliable")
    variables  8 upper + 8 lower CST weights, LE weight, TE thickness (within +-0.5 of the anchor's weights)

The designs are saved in the same designs.npz format as design.py, checked with the same XFOIL settings, and drawn
with the same figures, so the two methods compare directly.

Usage:  python src/baseline_neuralfoil.py --xfoil /path/to/xfoil
Outputs: report/design/neuralfoil_baseline/
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as anp
import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import xfoil_labels as xl  # noqa: E402
from aero_eval import features  # noqa: E402
from design import make_figures, xfoil_check  # noqa: E402
from load_data import LE_INDEX  # noqa: E402

ROOT = SRC.parent
OUT = ROOT / "report" / "design" / "neuralfoil_baseline"
SAME_ANCHORS = ROOT / "report" / "design" / "2026-12-13_141948_sigreg_ae_L_cst12" / "designs.npz"
CL_DESIGN, RE = 0.5, 1e6
XG = (1 - np.cos(np.linspace(0, np.pi, 121))) / 2               # cosine grid for the geometric integrals
SOFT = 0.01                                                      # softness of the smooth max of CL


def geometry(af):
    """Same quantities as design.Geometry, from the CST shape (works with numbers and with CasADi variables)."""
    t, cam = af.local_thickness(XG), af.local_camber(XG)
    yu, yl = cam + t / 2, cam - t / 2
    w = np.r_[np.diff(XG), 0] / 2 + np.r_[0, np.diff(XG)] / 2     # trapezoid weights
    area = anp.sum(w * t)
    y_c = anp.sum(w * (yu ** 2 - yl ** 2) / 2) / area
    ixx = anp.sum(w * (yu ** 3 - yl ** 3) / 3) - area * y_c ** 2
    return {"t": t, "area": area, "Ixx": ixx, "te": af.TE_thickness,
            **{f"t_{q}": af.local_thickness(q) for q in (0.02, 0.25, 0.65)}}


def num(v):
    """NeuralFoil and Opti return 1-element arrays: make them plain floats."""
    return float(np.ravel(np.asarray(v, dtype=float))[0])


def wiggliness(af):
    return sum(anp.sum(anp.diff(anp.diff(w)) ** 2) for w in (af.lower_weights, af.upper_weights))


def clmax(aero_grid):
    return anp.softmax(*[aero_grid["CL"][k] for k in range(len(xl.ALPHA))], softness=SOFT)


def anchor_design_point(af):
    """alpha where the anchor's NeuralFoil CL = 0.5 (rising branch), and its aero there."""
    a = np.arange(-4, 12.001, 0.05)
    cl = af.get_aero_from_neuralfoil(alpha=a, Re=RE, model_size=MODEL)["CL"]
    top = int(np.argmax(cl))
    a0 = float(np.interp(CL_DESIGN, cl[: top + 1], a[: top + 1]))
    return a0, af.get_aero_from_neuralfoil(alpha=a0, Re=RE, model_size=MODEL)


def design_one(af0, args):
    a0, aero0 = anchor_design_point(af0)
    g0 = geometry(af0)
    grid0 = af0.get_aero_from_neuralfoil(alpha=xl.ALPHA, Re=RE, model_size=MODEL)
    clmax0 = num(clmax(grid0))
    x_tmax0 = num(XG[np.argmax(g0["t"])])
    tmax0 = num(af0.local_thickness(x_tmax0))
    conf_min = min(0.9, num(aero0["analysis_confidence"]))
    ld0 = num(aero0["CL"] / aero0["CD"])

    opti = asb.Opti()
    lw0, uw0 = np.asarray(af0.lower_weights), np.asarray(af0.upper_weights)
    af = asb.KulfanAirfoil(
        name="design",
        lower_weights=opti.variable(init_guess=lw0, lower_bound=lw0 - args.box, upper_bound=lw0 + args.box),
        upper_weights=opti.variable(init_guess=uw0, lower_bound=uw0 - args.box, upper_bound=uw0 + args.box),
        leading_edge_weight=opti.variable(init_guess=num(af0.leading_edge_weight),
                                          lower_bound=num(af0.leading_edge_weight) - args.box,
                                          upper_bound=num(af0.leading_edge_weight) + args.box),
        TE_thickness=opti.variable(init_guess=num(af0.TE_thickness), lower_bound=0.8 * num(af0.TE_thickness),
                                   upper_bound=max(0.01, 2 * num(af0.TE_thickness))),
    )
    alpha = opti.variable(init_guess=a0, lower_bound=-4, upper_bound=12)
    aero = af.get_aero_from_neuralfoil(alpha=alpha, Re=RE, model_size=MODEL)
    grid = af.get_aero_from_neuralfoil(alpha=xl.ALPHA, Re=RE, model_size=MODEL)
    g = geometry(af)
    opti.subject_to([
        aero["CL"] == CL_DESIGN,
        aero["analysis_confidence"] >= conf_min,
        clmax(grid) >= clmax0,
        aero["CM"] >= num(aero0["CM"]) - args.cm_tol,
        af.local_thickness(x_tmax0) >= tmax0,
        g["t_0.25"] >= num(g0["t_0.25"]),
        g["t_0.65"] >= num(g0["t_0.65"]),
        g["t_0.02"] >= num(g0["t_0.02"]),
        g["Ixx"] >= num(g0["Ixx"]),
        g["t"][1:] >= 0,
        wiggliness(af) <= 2 * num(wiggliness(af0)),
    ])
    opti.maximize(aero["CL"] / aero["CD"])
    t_start = time.time()
    sol = opti.solve(behavior_on_failure="return_last", verbose=False, max_iter=args.max_iter,
                     options={"ipopt.mu_strategy": "monotone", "ipopt.start_with_resto": "yes"})
    seconds = time.time() - t_start
    afd = sol(af)
    ld = num(sol(aero["CL"] / aero["CD"]))
    status = opti.return_status() if hasattr(opti, "return_status") else "?"
    return afd, {"pred_LD0": ld0, "pred_LD": ld, "seconds": seconds, "status": str(status),
                 "alpha0": a0, "alpha": num(sol(alpha)), "conf": num(sol(aero["analysis_confidence"]))}


def on_stations(af, x):
    """y of a CST airfoil on the anchor's own x stations (same 199-point layout as the dataset)."""
    y = np.empty(len(x))
    y[: LE_INDEX + 1] = af.upper_coordinates(x_over_c=np.clip(x[: LE_INDEX + 1], 0, 1))[:, 1]
    y[LE_INDEX:] = af.lower_coordinates(x_over_c=np.clip(x[LE_INDEX:], 0, 1))[:, 1]
    return y


def kulfan_vector(af):
    return np.r_[np.asarray(af.upper_weights), np.asarray(af.lower_weights), float(af.leading_edge_weight),
                 float(af.TE_thickness)]


def main():
    global MODEL
    p = argparse.ArgumentParser()
    p.add_argument("--anchors", nargs="*", help="default: the anchors of the latest design.py run")
    p.add_argument("--geometry", default=str(SRC / "data" / "airfoil_dataset.npz"))
    p.add_argument("--model-size", default="xlarge")
    p.add_argument("--box", type=float, default=0.5, help="bounds on the CST weights around the anchor's")
    p.add_argument("--cm-tol", type=float, default=0.02)
    p.add_argument("--max-iter", type=int, default=300)
    p.add_argument("--xfoil", default="xfoil")
    p.add_argument("--no-xfoil", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()
    MODEL = args.model_size
    out = Path(args.out)

    data = np.load(args.geometry)
    names = list(data["names"].astype(str))
    anchors = args.anchors or list(np.load(SAME_ANCHORS)["names"].astype(str))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in anchors:
        i = names.index(name)
        x, y = data["coords"][i, :, 0], data["coords"][i, :, 1]
        af0 = asb.Airfoil(name=name, coordinates=data["coords"][i]).to_kulfan_airfoil(n_weights_per_side=8)
        afd, info = design_one(af0, args)
        k0, kd = kulfan_vector(af0), kulfan_vector(afd)
        print(f"  {name:12s} NeuralFoil L/D {info['pred_LD0']:6.1f} -> {info['pred_LD']:6.1f} "
              f"({100 * (info['pred_LD'] / info['pred_LD0'] - 1):+5.1f}%), |dw| {np.linalg.norm(kd - k0):.3f}, "
              f"confidence {info['conf']:.2f}, {info['seconds']:.0f} s, {info['status']}", flush=True)
        rows.append({"name": name, "x": x, "y_orig": y, "y0": on_stations(af0, x), "yf": on_stations(afd, x),
                     "z0": k0, "zf": kd, "history": np.array([[0, info["pred_LD0"], 0, 0, 0],
                                                              [1, info["pred_LD"], 0, 0, np.linalg.norm(kd - k0)]]),
                     **info})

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
                r[f"xfoil_{key}"] = {k: float(v[0]) for k, v in features(cl[None], cd[None], cm[None]).items()}
        r["xfoil_LD0"] = r.get("xfoil_anchor", {}).get("LD_design", np.nan)
        r["xfoil_LD"] = r.get("xfoil_design", {}).get("LD_design", np.nan)

    keys = ("orig", "anchor", "design")
    nan_polar = (np.full(len(xl.ALPHA), np.nan),) * 3
    pol = np.array([[polars.get((r["name"], k), nan_polar) for k in keys] for r in rows])
    np.savez(out / "designs.npz", names=[r["name"] for r in rows], x=np.stack([r["x"] for r in rows]),
             y_orig=np.stack([r["y_orig"] for r in rows]), y_anchor=np.stack([r["y0"] for r in rows]),
             y_design=np.stack([r["yf"] for r in rows]), z_anchor=np.stack([r["z0"] for r in rows]),
             z_design=np.stack([r["zf"] for r in rows]), history=np.stack([r["history"] for r in rows]),
             pred_LD0=[r["pred_LD0"] for r in rows], pred_LD=[r["pred_LD"] for r in rows],
             seconds=[r["seconds"] for r in rows], has_xfoil=bool(polars),
             CL=pol[:, :, 0], CD=pol[:, :, 1], CM=pol[:, :, 2])
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["LD_design", "CLmax", "CM_design", "LDmax"]
        w.writerow(["anchor", "pred_LD_anchor", "pred_LD_design", "pred_gain_%",
                    *[f"xfoil_{k}_{s}" for s in keys for k in cols], "xfoil_gain_%", "dw_norm", "seconds", "status"])
        for r in rows:
            xf = [r.get(f"xfoil_{s}", {}).get(k, np.nan) for s in keys for k in cols]
            w.writerow([r["name"], r["pred_LD0"], r["pred_LD"], 100 * (r["pred_LD"] / r["pred_LD0"] - 1), *xf,
                        100 * (r["xfoil_LD"] / r["xfoil_LD0"] - 1), np.linalg.norm(r["zf"] - r["z0"]),
                        r["seconds"], r["status"]])
    import design
    design.ANCHOR_LABEL = "anchor (CST fit)"
    make_figures(rows, polars, out)


MODEL = "xlarge"

if __name__ == "__main__":
    main()
