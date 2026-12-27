"""Segment and evaluate one image (used by tune.py and evaluate.py)."""
import time

import numpy as np

from common import SEED, load_ground_truth, load_image, pixel_features
from methods import segment
from metrics import evaluate, region_counts


def run_one(split, image_id, method, k, lam, return_labels=False):
    """lam=None -> colour-only features; otherwise colour + lam * position."""
    img = load_image(split, image_id)
    t0 = time.perf_counter()
    X = pixel_features(img, lam)
    pred = segment(method, X, k, img.shape[:2], seed=SEED)
    runtime = time.perf_counter() - t0           # features + clustering, one CPU thread
    segs, bnds = load_ground_truth(split, image_id)
    res = evaluate(pred, segs, bnds)
    n_clusters, n_components = region_counts(pred)
    res.update(image=image_id, method=method, k=k, lam=0.0 if lam is None else lam,
               features="color" if lam is None else "color+position",
               runtime_s=runtime, n_clusters=n_clusters, n_components=n_components)
    if return_labels:
        return res, pred.astype(np.uint8)
    return res
