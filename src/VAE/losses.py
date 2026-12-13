"""LeJEPA loss (Balestriero & LeCun, 2025, eq. "LeJEPA"):

    L = lam/V * sum_v SIGReg({z_{n,v}}_n)  +  (1 - lam)/B * sum_n L_pred({z_{n,v}}_v)

    L_pred for sample n = 1/V * sum_v || mu_n - z_{n,v} ||^2,
    with mu_n = mean of the embeddings of the n_global GLOBAL views of sample n.

The "positive examples" of a view are the other views of the same sample: every view
is pulled toward the centre of that sample's global views. There is no separate
predictor network in LeJEPA.

Expected input: z of shape (V, B, D), views first, with the n_global global views
placed first along dim 0.
"""

import torch
import torch.nn as nn


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularization (adapted from LeJEPA's MINIMAL.md).
    Works on (B, D) or (V, B, D); with views, returns the average over views."""

    def __init__(self, knots=17, n_dirs=256):
        super().__init__()
        t = torch.linspace(0, 3, knots)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)
        self.n_dirs = n_dirs

    def forward(self, z, generator=None):
        A = torch.randn(z.size(-1), self.n_dirs, device=z.device, generator=generator)
        A = A / A.norm(dim=0)                                   # random unit directions
        x_t = (z @ A).unsqueeze(-1) * self.t                    # (..., B, n_dirs, knots)
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        return ((err @ self.weights) * z.size(-2)).mean()      # mean over views and directions


class LeJEPALoss(nn.Module):
    """lam       : trade-off between SIGReg and prediction (the single LeJEPA hyperparameter)
    n_global  : how many of the V views (placed first) are global views
    dim_reduction : "sum" = squared L2 norm over the latent dimensions, as in the paper;
                    "mean" = average over dimensions, as in the official MINIMAL.md script
                    (equal to "sum" divided by D, which changes the effective lam)."""

    def __init__(self, lam=0.05, n_global=2, dim_reduction="sum", **sigreg_kwargs):
        super().__init__()
        assert 0.0 <= lam <= 1.0
        assert dim_reduction in ("sum", "mean")
        self.lam = lam
        self.n_global = n_global
        self.dim_reduction = dim_reduction
        self.sigreg = SIGReg(**sigreg_kwargs)

    def prediction_loss(self, z):
        """z: (V, B, D). Each view is pulled toward the mean of the global views."""
        centre = z[: self.n_global].mean(dim=0, keepdim=True)  # (1, B, D): mu_n per sample
        sq = (centre - z).square()                              # (V, B, D)
        sq = sq.sum(-1) if self.dim_reduction == "sum" else sq.mean(-1)   # (V, B)
        return sq.mean()                                        # 1/V sum_v, then 1/B sum_n

    def forward(self, z, generator=None):
        if z.dim() != 3:
            raise ValueError(f"expected z of shape (V, B, D), got {tuple(z.shape)}")
        if z.size(0) < self.n_global:
            raise ValueError(f"{z.size(0)} views given but n_global = {self.n_global}")
        pred = self.prediction_loss(z)
        sig = self.sigreg(z, generator=generator)               # = 1/V sum_v SIGReg(view v)
        total = self.lam * sig + (1.0 - self.lam) * pred
        return {"loss": total, "pred": pred.detach(), "sigreg": sig.detach()}


def encode_views(encoder, views):
    """views: (V, B, ...) -> embeddings (V, B, D), running all views in one batch."""
    V, B = views.shape[:2]
    z = encoder(views.reshape(V * B, *views.shape[2:]))
    return z.reshape(V, B, -1)

class AE_loss(nn.Module):
    def __init__(self,lambda_reg=0.05):
        super().__init__()
        self.sigreg=SIGReg()
        self.lambda_reg = lambda_reg

    def forward(self, x, x_reco, z, generator=None):
        loss_reco = 0.5 * ((x_reco - x) ** 2).sum(dim=-1).mean()   # same as Pythae's VAE
        loss_reg = self.sigreg(z, generator=generator)
        total = loss_reco + self.lambda_reg * loss_reg
        return {"loss": total, "reco": loss_reco.detach(), "sigreg": loss_reg.detach()}



