"""Label-invariant evaluation against multiple human annotations."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment
from skimage.measure import label as connected_label
from sklearn.metrics import adjusted_rand_score

from common import BOUNDARY_TOL


def _contingency(a, b):
    _, ai = np.unique(a.ravel(), return_inverse=True)
    _, bi = np.unique(b.ravel(), return_inverse=True)
    C = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(C, (ai, bi), 1)
    return C


def miou_hungarian(gt, pred):
    """One-to-one matching between reference and predicted regions with the Hungarian algorithm
    (maximizing the total IoU). mIoU = mean IoU of the matched pairs, i.e. over
    min(#reference regions, #predicted regions) pairs; regions left unmatched are ignored."""
    C = _contingency(gt, pred)
    area_g = C.sum(1, keepdims=True)
    area_p = C.sum(0, keepdims=True)
    iou = C / (area_g + area_p - C)
    r, c = linear_sum_assignment(-iou)
    return float(iou[r, c].mean())


def ari(gt, pred):
    """Adjusted Rand Index over all pixels."""
    return float(adjusted_rand_score(gt.ravel(), pred.ravel()))


def boundaries_from_labels(lab):
    """Boundary pixels: pixels whose right or bottom neighbour has a different label."""
    b = np.zeros(lab.shape, dtype=bool)
    b[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    b[:-1, :] |= lab[:-1, :] != lab[1:, :]
    return b


def boundary_f(gt_boundary, pred_boundary, tol_px):
    """Boundary F-score with distance tolerance tol_px. Precision = fraction of predicted
    boundary pixels within tol_px of a reference boundary pixel; recall = the converse.
    (Distance-transform approximation of the BSDS one-to-one boundary matching.)"""
    if pred_boundary.sum() == 0 or gt_boundary.sum() == 0:
        return 0.0
    d_to_gt = distance_transform_edt(~gt_boundary)
    d_to_pred = distance_transform_edt(~pred_boundary)
    precision = (d_to_gt[pred_boundary] <= tol_px).mean()
    recall = (d_to_pred[gt_boundary] <= tol_px).mean()
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def evaluate(pred, gt_segs, gt_bnds):
    """Each metric is computed against every human annotation and averaged over them."""
    h, w = pred.shape
    tol = BOUNDARY_TOL * np.hypot(h, w)        # about 4.3 pixels for 481x321 images
    pb = boundaries_from_labels(pred)
    m = {"miou": [], "ari": [], "bf": []}
    for seg, bnd in zip(gt_segs, gt_bnds):
        m["miou"].append(miou_hungarian(seg, pred))
        m["ari"].append(ari(seg, pred))
        m["bf"].append(boundary_f(bnd, pb, tol))
    return {key: float(np.mean(v)) for key, v in m.items()}


def region_counts(pred):
    """Number of clusters and number of spatially connected regions (4-connectivity)."""
    n_clusters = len(np.unique(pred))
    n_components = int(connected_label(pred + 1, background=0, connectivity=1).max())
    return n_clusters, n_components
