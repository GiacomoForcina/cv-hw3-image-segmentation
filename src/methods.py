"""The three clustering approaches. Each returns one cluster label per pixel;
every cluster is one region (label map with values 0..k-1)."""
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import pairwise_distances
from sklearn.mixture import GaussianMixture

from common import GMM, GMM_FIT_SAMPLES, KMEANS, SEED, SPECTRAL_SAMPLES


def kmeans(X, k, seed=SEED):
    """K-means on all pixels."""
    return KMeans(n_clusters=k, random_state=seed, **KMEANS).fit_predict(X)


def gmm(X, k, seed=SEED):
    """Gaussian mixture fitted with EM on a random pixel sample, then every pixel is
    assigned to its most probable component."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(GMM_FIT_SAMPLES, len(X)), replace=False)
    model = GaussianMixture(n_components=k, random_state=seed, **GMM).fit(X[idx])
    return model.predict(X)


def spectral(X, k, seed=SEED):
    """Spectral clustering (normalized-cut relaxation) on a fully connected graph of a random
    pixel sample, with Gaussian affinity w_pq = exp(-||f_p - f_q||^2 / (2 sigma^2)), where sigma
    is the median pairwise distance of the sample. The remaining pixels take the label of
    their nearest sampled pixel in feature space."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(SPECTRAL_SAMPLES, len(X)), replace=False)
    S = X[idx]
    D = pairwise_distances(S)
    sigma = np.median(D[np.triu_indices_from(D, k=1)])
    W = np.exp(-(D ** 2) / (2 * sigma ** 2))
    labels_s = SpectralClustering(n_clusters=k, affinity="precomputed", assign_labels="cluster_qr",
                                  random_state=seed).fit_predict(W)
    _, nearest = cKDTree(S).query(X, k=1)
    return labels_s[nearest]


SEGMENTERS = {"kmeans": kmeans, "gmm": gmm, "spectral": spectral}


def segment(method, X, k, shape, seed=SEED):
    """Run a method on the feature matrix X and return an (H, W) label map."""
    return SEGMENTERS[method](X, k, seed).reshape(shape).astype(np.int32)
