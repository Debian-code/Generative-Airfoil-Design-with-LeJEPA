# Is an isotropic latent space a better design space?

**Generative airfoil design with LeJEPA, SIGReg and VAEs**\
Raphael MARQUES ARAUJO · CentraleSupélec · Deep Learning course project\
Dataset: [doi.org/10.5281/zenodo.25786915](https://doi.org/10.5281/zenodo.25786915)

LeJEPA (Balestriero & LeCun, 2025) shows that an isotropic Gaussian, $\mathcal N(0, I)$, is the optimal embedding
distribution for downstream _prediction_. It reaches it with a single regularizer, **SIGReg**, which projects the
embeddings onto random directions and makes every 1-D projection Gaussian. This project asks whether the argument
extends from prediction to **generation**: is an isotropic latent space a better place to _design_ airfoils?

## Main findings

1. **Adding isotropy to an autoencoder did not give a better design space.** The SIGReg autoencoder reconstructs best
   and designs well, but a plain autoencoder with no regularizer does just as well. Reconstruction quality and the
   right latent size matter more than isotropy.
2. **LeJEPA, as trained here, transfers poorly to generation.** It has no reconstruction loss, so it keeps only what
   all masked views share. Its embeddings collapse onto about 3 directions, and reconstruction gets _worse_ as the
   latent grows.
3. **Latent-space design works, and the aerodynamic model is the bottleneck.** MLP heads trained on about 1,200
   labels are exploited by the optimizer: they predicted +49 % L/D, but XFOIL measured +13 %. With NeuralFoil
   (ported to PyTorch) as the scorer, the same latent search improves every test airfoil.

Design results: L/D gain at C<sub>L</sub> = 0.5, Re = 10<sup>6</sup>, checked in XFOIL. The 18 test anchors are those
on which XFOIL converged for every method.

| Method (latent d = 8)                                 | mean / median gain | improved | prediction error |
| ----------------------------------------------------- | ------------------ | -------- | ---------------- |
| CST parametrization + NeuralFoil (classical baseline) | +39.1 / +30.0 %    | 17/18    | 7.0 pts          |
| SIGReg-AE + NeuralFoil                                | +25.2 / +21.6 %    | 18/18    | 2.7 pts          |
| Plain AE + NeuralFoil                                 | +24.9 / +21.2 %    | 18/18    | 2.6 pts          |
| β-VAE + NeuralFoil                                    | +22.9 / +18.4 %    | 18/18    | 3.0 pts          |
| LeJEPA + NeuralFoil                                   | +19.5 / +10.8 %    | 15/18    | 4.0 pts          |

Test reconstruction RMSE (10<sup>-3</sup> chord) for sizes S / M / L (d = 8 / 32 / 64):

|           | S    | M    | L    |
| --------- | ---- | ---- | ---- |
| LeJEPA    | 4.41 | 7.10 | 9.02 |
| SIGReg-AE | 1.10 | 0.83 | 0.81 |
| β-VAE     | 2.43 | 2.29 | 2.28 |

Limits: one seed, one flight condition and a small dataset.

## Method

**Data.** The dataset has 1,724 UIUC airfoils, taken from the database bundled with AeroSandbox. Each airfoil is
resampled to 199 cosine-spaced points, with the leading edge at (0, 0) and chord 1. The labels are XFOIL polars at
4 Reynolds numbers (2·10<sup>5</sup> to 3·10<sup>6</sup>) and 17 angles of attack. The split is grouped by shape
family (1,202 train / 257 val / 265 test), so the test families are never seen in training.

**Models.** All four models share the same encoder and decoder ([src/VAE/models.py](src/VAE/models.py)). Each comes in
three sizes: S, M and L (hidden 128 / 256 / 512, latent 8 / 32 / 64).

| `--model`   | Training                                                                                                                                   |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `lejepa`    | LeJEPA loss on masked views (2 global + 4 local) plus SIGReg. The decoder learns from detached embeddings, so it never shapes the encoder. |
| `sigreg_ae` | Reconstruction loss plus λ·SIGReg (λ = 0.05).                                                                                              |
| `vae`       | β-VAE (β = 1).                                                                                                                             |
| `ae`        | Plain autoencoder, no regularizer (control).                                                                                               |

**Design** ([src/design.py](src/design.py)). The design starts from a test airfoil, the _anchor_, with latent z₀.
Only z is optimized, by gradient descent (Adam, 300 steps). Every network stays frozen. The loss is:

```
- (L/D)(z) / (L/D)(z0)                  raise L/D at CL = 0.5
+ alpha * ||z - z0||^2 / d              trust region around the anchor
+ lambda * ReLU(M(z) / q99 - 1)^2       stay inside the training latent distribution (Mahalanobis)
+ w * sum(constraint violations^2)      CLmax, CM, thicknesses, Ixx, TE gap, smoothness >= anchor's
```

At each step, the decoded shape is projected onto a CST basis to keep it smooth, then scored by one of two models:

- `--aero heads`: an ensemble of MLP heads on the embeddings;
- `--aero neuralfoil`: NeuralFoil ([src/neuralfoil_torch.py](src/neuralfoil_torch.py)).

The final designs are checked with XFOIL.

## Repository layout

```
src/
  load_data.py              dataset loading, grouped split, masking / noise augmentations
  xfoil_labels.py           XFOIL labelling of the dataset (parallel, resumable)
  VAE/models.py, losses.py  encoder / decoder, SIGReg, LeJEPA and VAE losses
  train.py                  train one model -> runs/<date>_<time>_<model>_<size>/
  monitoring.py             metrics log, loss curves, PCA and reconstruction snapshots
  evaluate.py               test reconstruction, model and size comparisons
  aero_eval.py              XFOIL on the reconstructions: how shape error becomes aerodynamic error
  isotropy.py               isotropy of each latent space (spectrum, effective rank, SIGReg statistic)
  learning_curve.py         25 / 50 / 100 % training data
  Regression_Head/
    train_heads.py          linear probe + MLP heads on frozen embeddings
    compare_heads.py        R² across encoders
    heads_label_curve.py    are the heads limited by the number of labels?
  neuralfoil_torch.py       NeuralFoil re-implemented in PyTorch (differentiable)
  design.py                 latent-space design (heads or NeuralFoil)
  baseline_neuralfoil.py    classical baseline: CST + NeuralFoil + IPOPT
  compare_designs.py        compare design methods on common anchors, judged by XFOIL
```

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

You also need [XFOIL](https://web.mit.edu/drela/Public/web/xfoil/) installed. Pass its path with `--xfoil`.

**Data.** The two data files are too large for GitHub (about 170 MB) and are on Zenodo:
[doi.org/10.5281/zenodo.25786915](https://doi.org/10.5281/zenodo.25786915). Download them into `src/data/`:

- `airfoil_dataset.npz`: the 1,724 shapes (199 points each), their geometric features and NeuralFoil polars;
- `xfoil_labels.npz`: the XFOIL polars. Points where XFOIL did not converge are `NaN` (85.9 % of points converged).

With them, step 1 below can be skipped.

```bash
# 1. labels (long: 1,724 airfoils x 4 Re x 17 angles)
python src/xfoil_labels.py --data src/data/airfoil_dataset.npz --out src/data/xfoil_labels.npz --xfoil /path/to/xfoil

# 2. train (one run per model and size; any default of train.py can be overridden with a YAML file)
python src/train.py --model sigreg_ae
python src/train.py --config configs/AE/S.yaml

# 3. evaluate reconstruction and latent spaces
python src/evaluate.py
python src/isotropy.py

# 4. prediction heads on the frozen embeddings
python src/Regression_Head/train_heads.py --model_dir runs/<run>
python src/Regression_Head/compare_heads.py

# 5. design, baseline and comparison
python src/design.py --run runs/<run> --aero neuralfoil --xfoil /path/to/xfoil
python src/baseline_neuralfoil.py --xfoil /path/to/xfoil
python src/compare_designs.py
```

Outputs go to `runs/` (checkpoints, embeddings, training plots) and `report/` (figures and CSVs). Both folders are
git-ignored.

## References

- R. Balestriero, Y. LeCun. _LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics._ 2025.
- P. Sharpe, R. J. Hansman. _NeuralFoil: An airfoil aerodynamics analysis tool using physics-informed machine
  learning._ 2025.
- M. Drela. _XFOIL: An analysis and design system for low Reynolds number airfoils._ 1989.
- UIUC Airfoil Coordinates Database, M. Selig.
- AeroSandbox, P. Sharpe.
  -Francisco Giral.
  _AeroJEPA: Learning Semantic Latent Representations for Scalable 3D Aerodynamic Field Modeling ._ 2026
