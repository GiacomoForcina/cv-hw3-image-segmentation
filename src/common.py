"""Shared configuration, data loading, features and reproducibility helpers."""
import json
import os
import random
from pathlib import Path

# One thread per process: makes runtimes comparable across methods (parallelism is over images)
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import cv2
import numpy as np
import scipy.io as sio
from skimage.color import rgb2lab

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
SEED = 42
DATA_ROOT = Path("data/BSDS500/BSDS500/data")      # created by the git clone in the README
SPLIT_DIR = Path("splits")
CONFIG_DIR = Path("configs")
LOG_DIR = Path("logs")
RESULTS_DIR = Path("results")
SPLITS = ["train", "val", "test"]

METHODS = ["kmeans", "gmm", "spectral"]
K_GRID = [3, 4, 6, 8, 12]                  # candidate numbers of regions (stage 1)
LAMBDA_GRID = [0.1, 0.25, 0.5, 1.0, 2.0]   # candidate spatial weights (stage 2)

# Method settings (fixed in advance, reported in the README and in the report)
KMEANS = dict(init="k-means++", n_init=4, max_iter=300, tol=1e-4)
GMM = dict(covariance_type="full", n_init=2, max_iter=100, tol=1e-3, init_params="kmeans",
           reg_covar=1e-4)
GMM_FIT_SAMPLES = 10_000      # GMM is fitted on a random pixel sample, then predicts every pixel
SPECTRAL_SAMPLES = 3_000      # spectral clustering runs on a random pixel sample ...
#                               ... and the other pixels take the label of their nearest sampled pixel
SELECTION_METRIC = "ari"      # validation criterion for k and lambda (see tune.py)
BOUNDARY_TOL = 0.0075         # boundary tolerance as a fraction of the image diagonal (BSDS standard)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def list_ids(split):
    """Image ids of an official split (from the split file written by make_splits.py)."""
    return (SPLIT_DIR / f"{split}.txt").read_text().split()


def load_image(split, image_id):
    """RGB uint8 image at its original resolution (481x321 or 321x481): no resizing."""
    bgr = cv2.imread(str(DATA_ROOT / "images" / split / f"{image_id}.jpg"))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_ground_truth(split, image_id):
    """All human annotations of an image: lists of segmentation maps and boundary maps."""
    mat = sio.loadmat(str(DATA_ROOT / "groundTruth" / split / f"{image_id}.mat"))
    gts = mat["groundTruth"][0]
    segs = [g["Segmentation"][0, 0].astype(np.int32) for g in gts]
    bnds = [g["Boundaries"][0, 0].astype(bool) for g in gts]
    return segs, bnds


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------
def pixel_features(img, lam=None):
    """Per-pixel feature vectors.
    Colour: CIELAB divided by 100 (L in [0, 1], a and b roughly in [-1, 1]).
    Position (only if lam is given): (x, y) divided by the longer image side, so both lie in
    [0, 1] and the aspect ratio is kept; then multiplied by the spatial weight lam."""
    h, w = img.shape[:2]
    lab = rgb2lab(img).reshape(-1, 3) / 100.0
    if lam is None:
        return lab.astype(np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    pos = np.stack([xx.ravel(), yy.ravel()], axis=1) / max(h, w)
    return np.hstack([lab, lam * pos]).astype(np.float64)
