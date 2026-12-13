import aerosandbox as asb 
from pathlib import Path

def load_from_aerosandbox():
    folder = Path(asb.__file__).parent / "geometry" / "airfoil" / "airfoil_database"
    airfoils = {}
    for dat in sorted(folder.glob("*.dat")):
        try:
            coords = asb.Airfoil(name=dat.stem, coordinates=str(dat)).coordinates
            airfoils[dat.stem] = coords          # (N, 2) array of x, y
        except Exception as err:                 # a few files are malformed
            print(f"skipped {dat.name}: {err}")
    return airfoils



import numpy as np 
from pathlib import Path 
from sklearn.preprocessing import StandardScaler


def normalize_data(data_training:np.ndarray,data_test:np.ndarray) -> np.ndarray:
    """
    Normalize the data to have zero mean and unit variance.

    Parameters:
    data (np.ndarray): The input data to be normalized.

    Returns:
    np.ndarray: The normalized data.
    """
    scaler=StandardScaler()
    data_training_normalized=scaler.fit_transform(data_training)
    data_test_normalized=scaler.transform(data_test)
    return data_training_normalized,data_test_normalized

def load_data(file_path_X: str|Path , file_path_y: str|Path) -> np.ndarray:
    """
    Load data from a .npz file.

    Parameters:
    file_path (str): The path to the .npz file.

    Returns:
    np.ndarray: The loaded data.
    """
    data_X = np.load(file_path_X)
    data_y = np.load(file_path_y)
    coords = data_X['coords']
    coords=coords[:,:,1]  # Extract only the y-coordinates
    return coords,data_y

def load_labels(file_path : str|Path)->np.ndarray:
    """
    Load labels from a .npz file.

    Parameters:
    file_path (str|Path): The path to the .npz file.

    Returns:
    np.ndarray: The loaded labels.
    """
    data = np.load(file_path)
    names = data['names']
    return names

def name_family(names) -> np.ndarray:
    """Coarse family from the name prefix: 'naca0012' -> 'naca', 'goe531' -> 'goe', 'e387' -> 'e'."""
    import re
    matches = [re.match(r"[a-z]+", str(n).lower()) for n in names]
    return np.array([m.group(0) if m else "other" for m in matches])


def shape_groups(y: np.ndarray, n_clusters: int = 100, seed: int = 0) -> np.ndarray:
    """Cluster airfoils by shape (KMeans on the raw y-coordinates, in chord units), so that
    near-duplicates such as naca0010 / naca0011 share a group whatever their name."""
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(y)


def group_split(groups: np.ndarray, fractions=(0.7, 0.15, 0.15), seed: int = 0):
    """
    Split sample indices into train / val / test so that every group lands in a single split:
    no airfoil family is shared between training and evaluation.

    Groups are visited in random order and each goes to the split furthest below its target size.

    Returns:
    list of index arrays, one per fraction.
    """
    rng = np.random.default_rng(seed)
    targets = np.asarray(fractions, dtype=float) * len(groups)
    counts = np.zeros(len(fractions))
    assign = np.empty(len(groups), dtype=int)
    for g in rng.permutation(np.unique(groups)):
        members = groups == g
        k = int(np.argmax(targets - counts))
        assign[members] = k
        counts[k] += members.sum()
    return [np.flatnonzero(assign == k) for k in range(len(fractions))]


LE_INDEX = 99   # leading-edge point of the 199-point contour: TE -> upper -> LE -> lower -> TE


def mask_contiguous(X: np.ndarray, min_frac: float = 0.1, max_frac: float = 0.3,
                    fill_value: float | np.ndarray = 0.0, rng: np.random.Generator | None = None):
    """
    Hide one contiguous chunk (min_frac to max_frac of the points) per airfoil, at a random position.

    Parameters:
    X (np.ndarray): (B, P) y-coordinates, or (B, P, 2) coordinates.
    fill_value: 0.0, or the per-point training mean X_train.mean(0). On standardized data the mean is 0,
        so both choices are the same.
    rng: numpy Generator, for reproducibility.

    Returns:
    (X_masked, mask): the masked copy and a (B, P) boolean mask, True where points are hidden.
    The chunk can wrap around the trailing edge, since the contour is a closed loop.
    """
    rng = np.random.default_rng() if rng is None else rng
    B, P = X.shape[:2]
    lengths = rng.integers(round(min_frac * P), round(max_frac * P) + 1, size=B)
    starts = rng.integers(0, P, size=B)
    offset = (np.arange(P)[None, :] - starts[:, None]) % P
    mask = offset < lengths[:, None]
    m = mask.reshape(mask.shape + (1,) * (X.ndim - 2))
    return np.where(m, fill_value, X), mask


def split_surfaces(X: np.ndarray, le_index: int = LE_INDEX):
    """
    Split each contour into its upper and lower surface: two partial views of the same airfoil.

    Parameters:
    X (np.ndarray): (B, P) or (B, P, 2), ordered TE -> upper -> LE -> lower -> TE.

    Returns:
    (upper, lower): both ordered LE -> TE and both containing the LE point, so one encoder can read
    either. With 199 points, each is (B, 100).
    """
    upper = X[:, le_index::-1]
    lower = X[:, le_index:]
    return upper, lower


def add_noise(X: np.ndarray, sigma: float | np.ndarray = 1e-4, rng: np.random.Generator | None = None):
    """
    Add Gaussian noise of sigma chords, below digitization accuracy (~1e-4 c, the resampling error):
    the same airfoil, measured slightly differently.

    sigma is in chord units, so apply this to raw coordinates. On StandardScaler-normalized data,
    pass sigma=1e-4 / scaler.scale_ instead.
    """
    rng = np.random.default_rng() if rng is None else rng
    return X + rng.normal(0.0, 1.0, X.shape) * sigma