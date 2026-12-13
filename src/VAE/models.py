import numpy as np
import torch.nn as nn
from pythae.models.nn import BaseDecoder, BaseEncoder
from pythae.models.base.base_utils import ModelOutput


def mlp(in_dim, out_dim, hidden=256, n_layers=2, final_act=False):
    """The shared trunk. Every model builds its networks from this."""
    layers, d = [], in_dim
    for _ in range(n_layers):
        layers += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    if final_act:
        layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class VAEEncoder(BaseEncoder):                  # β-VAE: trunk + μ and log σ² heads
    def __init__(self, cfg, hidden=256):
        super().__init__()
        n_in = int(np.prod(cfg.input_dim))
        self.trunk = mlp(n_in, hidden, hidden, n_layers=1, final_act=True)
        self.mu = nn.Linear(hidden, cfg.latent_dim)
        self.logvar = nn.Linear(hidden, cfg.latent_dim)

    def forward(self, x):
        h = self.trunk(x.reshape(x.shape[0], -1))
        return ModelOutput(embedding=self.mu(h), log_covariance=self.logvar(h))



class DeterministicEncoder(nn.Module):          # SIGReg-AE and LeJEPA: trunk + one head
    def __init__(self, n_in, latent_dim, hidden=256):
        super().__init__()
        self.trunk = mlp(n_in, hidden, hidden, n_layers=1, final_act=True)
        self.head = nn.Linear(hidden, latent_dim)

    def forward(self, x):
        return self.head(self.trunk(x.reshape(x.shape[0], -1)))


class Decoder(BaseDecoder):                     # identical for all three models
    def __init__(self, cfg, hidden=256):
        super().__init__()
        self.input_dim = cfg.input_dim
        self.net = mlp(cfg.latent_dim, int(np.prod(cfg.input_dim)), hidden, n_layers=2)

    def forward(self, z):
        return ModelOutput(reconstruction=self.net(z).reshape(z.shape[0], *self.input_dim))