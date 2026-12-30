"""Train one model on the airfoil y-coordinates with Adam, and monitor it.

Models (same encoder trunk and decoder, from VAE/models.py):
    lejepa     encoder trained with the LeJEPA loss on augmented views; the decoder learns to
               reconstruct from the (frozen, detached) embeddings, so it never shapes the encoder
    sigreg_ae  autoencoder with SIGReg on the embeddings
    vae        beta-VAE

Usage
    python src/train.py                          # LeJEPA with the defaults below
    python src/train.py --model sigreg_ae --epochs 100
    python src/train.py --config configs/LeJepa/M.yaml   # override any default, nested keys allowed
                                                         # (a "name" key sets the run-folder suffix)

Each run writes to runs/<date>_<time>_<model>/:
    run.yaml                  hyperparameters, data split, output files, results
    metrics.csv               per-epoch losses (train / val) and val reconstruction RMSE
    loss_curves.png
    split.json                airfoil names and groups in train / val / test
    checkpoints/              best.pt (lowest val loss), last.pt
    embeddings/               index.npz (names, split, geometry), epoch_XXX.npz (embedding of every airfoil)
    plots/pca/                epoch_XXX.png
    plots/reconstruction/     epoch_XXX.png
"""

import argparse
import copy
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from sklearn.preprocessing import StandardScaler

from load_data import LE_INDEX, add_noise, group_split, mask_contiguous, name_family, shape_groups
from monitoring import MetricsLogger, plot_loss_curves, plot_pca, plot_reconstructions, save_embeddings
from VAE.losses import AE_loss, LeJEPALoss, encode_views
from VAE.models import Decoder, DeterministicEncoder, VAEEncoder

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "model": "lejepa",                              # lejepa | sigreg_ae | vae | ae (plain, no regularizer)
    "seed": 0,
    "data": {
        "path": "src/data/airfoil_dataset.npz",
        "fractions": [0.7, 0.15, 0.15],             # train / val / test
        "group_by": "shape",                        # shape (KMeans clusters) | name (name prefix)
        "n_clusters": 100,
        "train_fraction": 1.0,                      # < 1: the ENCODER sees only this random share of the train
    },                                              # set (learning curve); val / test / split.json unchanged
    "architecture": {"latent_dim": 32, "hidden": 256, "mask_channel": True},
    "augmentation": {"noise_sigma": 1e-4, "mask_min": 0.1, "mask_max": 0.3, "p_surface": 0.3},
    "lejepa": {"lam": 0.05, "n_global": 2, "n_local": 4, "dim_reduction": "sum", "n_dirs": 256},
    "sigreg_ae": {"lambda_reg": 0.05},
    "vae": {"beta": 1.0},
    "training": {"epochs": 200, "batch_size": 128, "lr": 1e-3, "weight_decay": 0.0},
    "monitoring": {"plot_every": 5, "n_reconstructions": 4},
}


def merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


# ---------------------------------------------------------------------------- data
def prepare_data(cfg):
    path = ROOT / cfg["data"]["path"]
    if not path.exists():                              # runs saved before the data moved to src/data/
        path = ROOT / "src" / "data" / path.name
    d = np.load(path)
    names = d["names"].astype(str)
    x, y = d["coords"][:, :, 0], d["coords"][:, :, 1]
    if cfg["data"]["group_by"] == "shape":
        groups = shape_groups(y, cfg["data"]["n_clusters"], cfg["seed"])
    else:
        groups = name_family(names)
    train, val, test = group_split(groups, cfg["data"]["fractions"], cfg["seed"])
    split = np.empty(len(names), dtype=object)
    split[train], split[val], split[test] = "train", "val", "test"
    # learning curve: the encoder trains on a random subset of the SAME train set; val / test unchanged, and
    # split.json's "train" stays the full set so the heads (labels) and the design prior are comparable
    frac = cfg["data"].get("train_fraction", 1.0)
    enc_train = (np.sort(np.random.default_rng(cfg["seed"]).choice(train, int(round(frac * len(train))), replace=False))
                 if frac < 1 else train)
    scaler = StandardScaler().fit(y[enc_train])
    scale = np.where(scaler.scale_ < 1e-8, 1.0, scaler.scale_)   # the LE point is y = 0 for every airfoil
    return SimpleNamespace(names=names, x=x, y=y, groups=groups, split=split.astype(str),
                           idx={"train": train, "val": val, "test": test, "encoder_train": enc_train},
                           mean=scaler.mean_, scale=scale,
                           t_over_c=d["t_over_c"], max_camber=d["max_camber"])


def make_views(y, n_global, n_local, aug, mean, rng):
    """(V, B, P) y-values and masks. Global views: the whole airfoil with noise. Local views: noise
    plus a hidden contiguous chunk or, with probability p_surface, a single surface."""
    B, P = y.shape
    points = np.arange(P)
    ys, masks = [], []
    for v in range(n_global + n_local):
        yv = add_noise(y, aug["noise_sigma"], rng)
        if v < n_global:
            m = np.zeros((B, P), dtype=bool)
        else:
            _, m = mask_contiguous(yv, aug["mask_min"], aug["mask_max"], rng=rng)
            surface = rng.random(B) < aug["p_surface"]
            upper = rng.random(B) < 0.5
            m[surface & upper] = points > LE_INDEX           # keep only the upper surface
            m[surface & ~upper] = points < LE_INDEX          # keep only the lower surface
        ys.append(np.where(m, mean, yv))
        masks.append(m)
    return np.stack(ys), np.stack(masks)


def to_input(y, mask, data, mask_channel):
    """Standardize; hidden points become 0 (= the training mean); optionally append the mask."""
    xn = np.where(mask, 0.0, (y - data.mean) / data.scale)
    if mask_channel:
        xn = np.concatenate([xn, mask], axis=-1)
    return torch.as_tensor(xn, dtype=torch.float32)


# ---------------------------------------------------------------------------- model and loss
def build_model(cfg, n_points):
    arch = cfg["architecture"]
    n_in = n_points * (2 if arch["mask_channel"] else 1)
    if cfg["model"] == "vae":
        encoder = VAEEncoder(SimpleNamespace(input_dim=(n_in,), latent_dim=arch["latent_dim"]), arch["hidden"])
    else:
        encoder = DeterministicEncoder(n_in, arch["latent_dim"], arch["hidden"])
    decoder = Decoder(SimpleNamespace(input_dim=(n_points,), latent_dim=arch["latent_dim"]), arch["hidden"])
    return encoder, decoder


def embed(encoder, x, model):
    return encoder(x).embedding if model == "vae" else encoder(x)


def half_sq_error(reco, target):
    return 0.5 * (reco - target).square().sum(-1).mean()


def compute_loss(cfg, encoder, decoder, criteria, y, data, rng, generator=None):
    model, aug, mc = cfg["model"], cfg["augmentation"], cfg["architecture"]["mask_channel"]
    no_mask = np.zeros_like(y, dtype=bool)
    target = torch.as_tensor((y - data.mean) / data.scale, dtype=torch.float32)

    if model == "lejepa":
        lj = cfg["lejepa"]
        ys, ms = make_views(y, lj["n_global"], lj["n_local"], aug, data.mean, rng)
        V, B, P = ys.shape
        views = to_input(ys.reshape(V * B, P), ms.reshape(V * B, P), data, mc).reshape(V, B, -1)
        out = criteria(encode_views(encoder, views), generator=generator)
        with torch.no_grad():
            z_clean = encoder(to_input(y, no_mask, data, mc))
        reco = half_sq_error(decoder(z_clean).reconstruction, target)
        return {**out, "loss": out["loss"] + reco, "reco": reco.detach()}

    x_in = to_input(add_noise(y, aug["noise_sigma"], rng), no_mask, data, mc)
    if model in ("sigreg_ae", "ae"):
        z = encoder(x_in)
        return criteria(target, decoder(z).reconstruction, z, generator=generator)

    o = encoder(x_in)                                         # vae
    mu, logvar = o.embedding, o.log_covariance
    z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
    reco = half_sq_error(decoder(z).reconstruction, target)
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(-1).mean()
    return {"loss": reco + cfg["vae"]["beta"] * kl, "reco": reco.detach(), "kl": kl.detach()}


def make_criteria(cfg):
    if cfg["model"] == "lejepa":
        lj = cfg["lejepa"]
        return LeJEPALoss(lam=lj["lam"], n_global=lj["n_global"], dim_reduction=lj["dim_reduction"],
                          n_dirs=lj["n_dirs"])
    if cfg["model"] == "sigreg_ae":
        return AE_loss(lambda_reg=cfg["sigreg_ae"]["lambda_reg"])
    if cfg["model"] == "ae":                       # plain AE control: SIGReg only logged, weight 0
        return AE_loss(lambda_reg=0.0)
    return None


@torch.no_grad()
def encode_all(cfg, encoder, data):
    no_mask = np.zeros_like(data.y, dtype=bool)
    return embed(encoder, to_input(data.y, no_mask, data, cfg["architecture"]["mask_channel"]), cfg["model"])


@torch.no_grad()
def reconstruct(cfg, encoder, decoder, data, idx):
    """Clean input -> embedding (the mean for the VAE) -> decoded y, in chord units.
    The LE point is y = 0 for every airfoil by construction. Its scale is floored to 1, so its weight
    in the standardized loss is ~1e-4..1e-10 that of the other points and the network never learns it:
    set it to its exact value."""
    z = encode_all(cfg, encoder, data)[idx]
    y = decoder(z).reconstruction.numpy() * data.scale + data.mean
    y[:, LE_INDEX] = 0.0
    return y


@torch.no_grad()
def evaluate(cfg, encoder, decoder, criteria, data, idx):
    """Average losses on a split. Augmentations use a fixed seed, so epochs are comparable."""
    encoder.eval()
    decoder.eval()
    rng = np.random.default_rng(cfg["seed"] + 1)
    gen = torch.Generator().manual_seed(cfg["seed"] + 1)
    bs = cfg["training"]["batch_size"]
    sums = defaultdict(float)
    for start in range(0, len(idx), bs):
        b = idx[start:start + bs]
        for k, v in compute_loss(cfg, encoder, decoder, criteria, data.y[b], data, rng, gen).items():
            sums[k] += float(v) * len(b)
    out = {k: v / len(idx) for k, v in sums.items()}
    out["rmse_chord"] = float(np.sqrt(np.mean((reconstruct(cfg, encoder, decoder, data, idx) - data.y[idx]) ** 2)))
    return out


# ---------------------------------------------------------------------------- run folder
def make_run_dir(cfg, name=None):
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run = ROOT / "runs" / f"{stamp}_{cfg['model']}{'_' + name if name else ''}"
    for sub in ["checkpoints", "embeddings", "plots/pca", "plots/reconstruction"]:
        (run / sub).mkdir(parents=True, exist_ok=True)
    return run


def write_run_yaml(run, cfg, data, status, results=None):
    sizes = {k: int(len(v)) for k, v in data.idx.items()}
    unused = {"lejepa", "sigreg_ae", "vae"} - {cfg["model"]}
    doc = {
        "status": status,
        "updated": datetime.now().isoformat(timespec="seconds"),
        "hyperparameters": {k: v for k, v in cfg.items() if k not in unused},
        "data_split": {
            "group_by": cfg["data"]["group_by"],
            "n_groups": int(len(np.unique(data.groups))),
            "sizes": sizes,
            "file": "split.json",
        },
        "outputs": {
            "metrics": "metrics.csv",
            "loss_curves": "loss_curves.png",
            "checkpoints": {"best": "checkpoints/best.pt", "last": "checkpoints/last.pt"},
            "embeddings": "embeddings/epoch_XXX.npz (index: embeddings/index.npz)",
            "pca_plots": "plots/pca/epoch_XXX.png",
            "reconstruction_plots": "plots/reconstruction/epoch_XXX.png",
        },
        "results": results or {},
    }
    with open(run / "run.yaml", "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False)


def save_split(run, data):
    doc = {s: {"names": data.names[i].tolist(), "groups": [str(g) for g in data.groups[i]]}
           for s, i in data.idx.items()}
    with open(run / "split.json", "w") as f:
        json.dump(doc, f, indent=1)
    np.savez_compressed(run / "embeddings" / "index.npz", names=data.names, split=data.split,
                        t_over_c=data.t_over_c, max_camber=data.max_camber)


def save_checkpoint(path, epoch, cfg, encoder, decoder, optimizer, data):
    torch.save({"epoch": epoch, "config": cfg, "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(), "optimizer": optimizer.state_dict(),
                "y_mean": torch.as_tensor(data.mean), "y_scale": torch.as_tensor(data.scale)}, path)


def pick_reconstruction_samples(data, n):
    """Fixed validation airfoils spanning the thickness range."""
    val = data.idx["val"]
    t = data.t_over_c[val]
    picks = [val[np.argmin(np.abs(t - q))] for q in np.quantile(t, np.linspace(0.05, 0.95, n))]
    return np.array(list(dict.fromkeys(picks)))


# ---------------------------------------------------------------------------- training
def train(cfg, run_name=None):
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    data = prepare_data(cfg)
    encoder, decoder = build_model(cfg, data.y.shape[1])
    criteria = make_criteria(cfg)
    tr = cfg["training"]
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()),
                                 lr=tr["lr"], weight_decay=tr["weight_decay"])

    run = make_run_dir(cfg, run_name)
    save_split(run, data)
    write_run_yaml(run, cfg, data, "running")
    logger = MetricsLogger(run / "metrics.csv")
    recon_idx = pick_reconstruction_samples(data, cfg["monitoring"]["n_reconstructions"])
    color_by = {"t/c": data.t_over_c, "max camber": data.max_camber}
    print(f"run folder: {run}")
    print(f"split sizes: { {k: len(v) for k, v in data.idx.items()} }, "
          f"{len(np.unique(data.groups))} groups ({cfg['data']['group_by']})")

    best_val, best_epoch, epoch, status = np.inf, None, 0, "interrupted"
    t0 = time.time()
    try:
        for epoch in range(1, tr["epochs"] + 1):
            encoder.train()
            decoder.train()
            sums, n = defaultdict(float), 0
            train_idx = rng.permutation(data.idx["encoder_train"])
            for start in range(0, len(train_idx), tr["batch_size"]):
                b = train_idx[start:start + tr["batch_size"]]
                out = compute_loss(cfg, encoder, decoder, criteria, data.y[b], data, rng)
                optimizer.zero_grad()
                out["loss"].backward()
                optimizer.step()
                for k, v in out.items():
                    sums[k] += v.item() * len(b)
                n += len(b)

            val = evaluate(cfg, encoder, decoder, criteria, data, data.idx["val"])
            row = {"epoch": epoch, **{f"train_{k}": v / n for k, v in sums.items()},
                   **{f"val_{k}": v for k, v in val.items() if k != "rmse_chord"},
                   "val_rmse_chord": val["rmse_chord"], "time_s": round(time.time() - t0, 1)}
            logger.log(row)
            plot_loss_curves(logger.rows, run / "loss_curves.png")

            z = encode_all(cfg, encoder, data).numpy()
            save_embeddings(run / "embeddings" / f"epoch_{epoch:03d}.npz", z)
            if epoch == 1 or epoch % cfg["monitoring"]["plot_every"] == 0 or epoch == tr["epochs"]:
                plot_pca(z, data.split, color_by, run / "plots" / "pca" / f"epoch_{epoch:03d}.png")
                reco = reconstruct(cfg, encoder, decoder, data, recon_idx)
                plot_reconstructions(data.x[recon_idx], data.y[recon_idx], reco, data.names[recon_idx],
                                     run / "plots" / "reconstruction" / f"epoch_{epoch:03d}.png")

            if val["loss"] < best_val:
                best_val, best_epoch = val["loss"], epoch
                save_checkpoint(run / "checkpoints" / "best.pt", epoch, cfg, encoder, decoder, optimizer, data)
            save_checkpoint(run / "checkpoints" / "last.pt", epoch, cfg, encoder, decoder, optimizer, data)
            print(f"epoch {epoch:3d}  train {row['train_loss']:.4f}  val {val['loss']:.4f}  "
                  f"val RMSE {val['rmse_chord'] * 1e3:.3f}e-3 c  ({row['time_s']:.0f} s)", flush=True)
        status = "finished"
    finally:
        results = {"epochs_done": epoch, "best_epoch": best_epoch,
                   "best_val_loss": None if best_epoch is None else float(best_val),
                   "train_time_min": round((time.time() - t0) / 60, 2)}
        if best_epoch is not None:
            best = torch.load(run / "checkpoints" / "best.pt")
            encoder.load_state_dict(best["encoder"])
            decoder.load_state_dict(best["decoder"])
            test = evaluate(cfg, encoder, decoder, criteria, data, data.idx["test"])
            results["test_at_best_epoch"] = {k: float(v) for k, v in test.items()}
            print(f"best epoch {best_epoch}: test loss {test['loss']:.4f}, "
                  f"test RMSE {test['rmse_chord'] * 1e3:.3f}e-3 c")
        write_run_yaml(run, cfg, data, status, results)
    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", help="YAML file overriding DEFAULTS (nested keys allowed)")
    p.add_argument("--model", choices=["lejepa", "sigreg_ae", "vae", "ae"])
    p.add_argument("--epochs", type=int)
    p.add_argument("--name", help="suffix for the run folder")
    args = p.parse_args()

    cfg = DEFAULTS
    if args.config:
        with open(args.config) as f:
            cfg = merge(cfg, yaml.safe_load(f))
    if args.model:
        cfg = merge(cfg, {"model": args.model})
    if args.epochs:
        cfg = merge(cfg, {"training": {"epochs": args.epochs}})
    train(cfg, args.name or cfg.get("name"))


if __name__ == "__main__":
    main()
