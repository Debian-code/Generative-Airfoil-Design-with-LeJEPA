"""NeuralFoil (Sharpe & Hansman) re-implemented in PyTorch, so it can be back-propagated into the latent z.

Two pieces, both exact copies of the reference implementation (checked in __main__):
    kulfan_matrix(x)  (18, 199) linear map: y on the dataset's 199 stations -> Kulfan / CST parameters
                      [upper w (8), lower w (8), LE weight, TE thickness], the least-squares fit of
                      aerosandbox.geometry.airfoil.airfoil_families.get_kulfan_parameters (method "least_squares",
                      N1 = 0.5, N2 = 1, LE modification on). The coordinates are NOT normalized (the dataset is
                      already LE at (0, 0), chord 1) and the "negative TE thickness -> refit with 0" branch is
                      dropped (it is not differentiable; design.close_te keeps the TE gap >= 0 anyway).
    NeuralFoil(size)  forward pass of neuralfoil.get_aero_from_kulfan_parameters: same 25 inputs, same MLP
                      (swish), same Mahalanobis confidence term, same up/down symmetry averaging, same output
                      scaling. Returns analysis_confidence, CL, CD, CM, Top_Xtr, Bot_Xtr.

Usage (check against the original):   python src/neuralfoil_torch.py
"""

from math import comb
from pathlib import Path

import numpy as np
import torch

WEIGHTS = Path(__import__("neuralfoil").__file__).parent / "nn_weights_and_biases"
N_W = 8                                       # NeuralFoil is trained on exactly 8 CST weights per side


def kulfan_matrix(x, n=N_W, scale_chord=True):
    """(2n + 2, len(x)) least-squares map from y (TE -> upper -> LE -> lower -> TE, on stations x) to Kulfan
    parameters packed as NeuralFoil reads them: upper weights, lower weights, LE weight, TE thickness.
    x < 0 (a few 1e-4 c ahead of the LE point) is clipped to 0. scale_chord divides x and y by the TE x
    (some airfoils have chord 1.07): the linear part of asb's normalize(); its rotation is not reproduced."""
    x = np.asarray(x, dtype=float)
    le = int(np.argmin(x))
    upper = np.arange(len(x)) <= le
    chord = (x[0] + x[-1]) / 2 if scale_chord else 1.0
    xc = np.clip(x, 0, None) / chord
    C = xc ** 0.5 * (1 - xc)                                                   # class function, N1 = 0.5, N2 = 1
    S = np.stack([comb(n - 1, i) * xc ** i * (1 - xc) ** (n - 1 - i) for i in range(n)], 1)   # Bernstein
    CS = C[:, None] * S
    A = np.concatenate([np.where(upper[:, None], 0, CS),                       # lower weights (asb order)
                        np.where(upper[:, None], CS, 0),                       # upper weights
                        (xc * np.maximum(1 - xc, 0) ** (n + 0.5))[:, None],    # LE modification
                        np.where(upper, xc / 2, -xc / 2)[:, None]], 1)         # TE thickness
    K = np.linalg.pinv(A)                                                      # = lstsq solution operator
    K = np.concatenate([K[n:2 * n], K[:n], K[2 * n:]])                         # reorder: upper, lower, LE, TE
    return torch.as_tensor(K / chord)


class NeuralFoil(torch.nn.Module):
    def __init__(self, size="xlarge"):
        super().__init__()
        p = np.load(WEIGHTS / f"nn-{size}.npz")
        layers = sorted({int(k.split(".")[1]) for k in p.files})
        self.W = [torch.as_tensor(p[f"net.{i}.weight"]) for i in layers]
        self.b = [torch.as_tensor(p[f"net.{i}.bias"]) for i in layers]
        d = np.load(WEIGHTS / "scaled_input_distribution.npz")
        self.mean = torch.as_tensor(d["mean_inputs_scaled"])
        self.inv_cov = torch.as_tensor(d["inv_cov_inputs_scaled"])
        self.n_in = len(d["mean_inputs_scaled"])
        flip = torch.arange(self.n_in)
        flip[:8], flip[8:16], flip[23], flip[24] = torch.arange(8, 16), torch.arange(8), 24, 23
        sign = torch.ones(self.n_in)
        sign[:17], sign[18] = -1, -1                                           # weights, LE weight, sin(2a)
        self.flip, self.sign = flip, sign
        eps = 10 / np.finfo(np.float64).max
        self.ln_eps = float(np.log(eps))

    def net(self, x):
        for k, (w, b) in enumerate(zip(self.W, self.b)):
            x = x @ w.to(x.dtype).T + b.to(x.dtype)
            if k < len(self.W) - 1:
                x = x * torch.sigmoid(x)                                       # swish
        return x

    def raw(self, x):
        y = self.net(x)
        dx = x - self.mean.to(x.dtype)
        m2 = ((dx @ self.inv_cov.to(x.dtype)) * dx).sum(1)
        return torch.cat([(y[:, 0] - m2 / (2 * self.n_in))[:, None], y[:, 1:]], 1)

    def forward(self, kulfan, alpha, Re=1e6, n_crit=9.0, xtr_upper=1.0, xtr_lower=1.0):
        """kulfan: (18,) or (N, 18) [upper w, lower w, LE weight, TE thickness]; alpha in degrees, scalar or (N,).
        Broadcasts like the original. Returns a dict of (N,) tensors."""
        alpha = torch.as_tensor(alpha, dtype=kulfan.dtype)
        kulfan, alpha = torch.broadcast_tensors(kulfan.reshape(-1, 18), alpha.reshape(-1, 1))
        alpha, ones = alpha[:, 0], torch.ones_like(alpha[:, 0])
        a = torch.deg2rad(alpha)
        x = torch.cat([kulfan[:, :17], kulfan[:, 17:18] * 50,
                       torch.stack([torch.sin(2 * a), torch.cos(a), 1 - torch.cos(a) ** 2,
                                    ones * (np.log(Re) - 12.5) / 3.5, ones * (n_crit - 9) / 4.5,
                                    ones * xtr_upper, ones * xtr_lower], 1)], 1)
        y = self.raw(x)
        yf = self.raw(x[:, self.flip] * self.sign.to(x.dtype))
        yf = torch.stack([yf[:, 0], -yf[:, 1], yf[:, 2], -yf[:, 3], yf[:, 5], yf[:, 4]], 1)
        y = (y[:, :6] + yf) / 2
        return {"analysis_confidence": torch.sigmoid(y[:, 0].clamp(self.ln_eps, -self.ln_eps)),
                "CL": y[:, 1] / 2, "CD": torch.exp((y[:, 2] - 2) * 2), "CM": y[:, 3] / 20,
                "Top_Xtr": y[:, 4].clamp(0, 1), "Bot_Xtr": y[:, 5].clamp(0, 1)}


def check():
    """Compare with the reference NeuralFoil and AeroSandbox fit on dataset airfoils."""
    import aerosandbox as asb
    import neuralfoil as nf
    data = np.load(Path(__file__).parent / "data" / "airfoil_dataset.npz")
    rng = np.random.default_rng(0)
    model = NeuralFoil("xlarge").double()
    alpha = np.linspace(-4, 12, 17)
    fit_err, fit_err_norm, aero_err = [], [], {k: [] for k in ("analysis_confidence", "CL", "CD", "CM")}
    for i in rng.choice(len(data["names"]), 40, replace=False):
        xy = data["coords"][i]
        xy_c = np.c_[np.clip(xy[:, 0], 0, None), xy[:, 1]]
        ref = asb.Airfoil(coordinates=xy_c).to_kulfan_airfoil(n_weights_per_side=8, normalize_coordinates=False)
        ref_n = asb.Airfoil(coordinates=xy).to_kulfan_airfoil(n_weights_per_side=8)
        vec = lambda af: np.r_[af.upper_weights, af.lower_weights, af.leading_edge_weight, af.TE_thickness]  # noqa
        k = (kulfan_matrix(xy[:, 0], scale_chord=False) @ torch.as_tensor(xy[:, 1])).numpy()
        if ref.TE_thickness > 0:                                   # asb refits with TE = 0 otherwise (not ported)
            fit_err.append(np.abs(k - vec(ref)).max())
        k = (kulfan_matrix(xy[:, 0]) @ torch.as_tensor(xy[:, 1])).numpy()
        fit_err_norm.append(np.abs(k - vec(ref_n)).max())
        out = model(torch.as_tensor(vec(ref)), alpha)
        r = nf.get_aero_from_kulfan_parameters(dict(upper_weights=ref.upper_weights, lower_weights=ref.lower_weights,
                                                    leading_edge_weight=ref.leading_edge_weight,
                                                    TE_thickness=ref.TE_thickness), alpha=alpha, Re=1e6,
                                               model_size="xlarge")
        for key in aero_err:
            rel = np.abs(out[key].numpy() - r[key]) / np.maximum(np.abs(r[key]), 1e-3)
            aero_err[key].append(rel.max())
    print(f"Kulfan fit vs asb (same, no normalization): max |diff| {max(fit_err):.2e}  ({len(fit_err)} airfoils)")
    print(f"Kulfan fit vs asb default (normalize=True):  median max |diff| {np.median(fit_err_norm):.2e}, "
          f"max {max(fit_err_norm):.2e}")
    for key, v in aero_err.items():
        print(f"NeuralFoil {key:20s} max relative error {max(v):.2e}")


if __name__ == "__main__":
    check()
