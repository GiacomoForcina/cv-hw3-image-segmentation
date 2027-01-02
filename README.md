# Homework 3 — Image Segmentation with Unsupervised Clustering

Segmentation of BSDS500 images into k regions with three clustering approaches presented in class
(K-means, Gaussian mixture model fitted with EM, spectral clustering / normalized cuts), each with
two feature sets: **colour only** and **colour + normalized pixel position**. No ground truth is
used to segment an image; parameters are selected on the validation split only, and the test split
is used once for the final evaluation.

Computer Vision course — University of Verona, Fall 2026. Author: Giacomo Forcina.

## Environment

Exact versions are written to `results/environment.json` by `src/env_info.py`.

| Software | Version |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.4.6 |
| SciPy | 1.16.3 |
| scikit-learn | 1.6.1 |
| scikit-image | 0.25.2 |
| OpenCV | 5.1.0 |
| Hardware | Google Colab, CPU runtime |

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

## Dataset

**Berkeley Segmentation Dataset and Benchmark (BSDS500)** — P. Arbelaez, M. Maire, C. Fowlkes,
J. Malik, *Contour Detection and Hierarchical Image Segmentation*, IEEE TPAMI 33(5), 2011.
Official page: https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html
Terms: the dataset is provided by UC Berkeley for non-commercial research and educational purposes;
cite the paper above. The images are **not** redistributed in this repository. Download the
official January 2013 release (mirror maintained by BIDS, UC Berkeley) into `data/`:

```bash
git clone --depth 1 https://github.com/BIDS/BSDS500.git data/BSDS500
```

Official splits: 200 train, 100 validation, 200 test images, all 481×321 or 321×481 pixels,
with 4–9 human segmentations per image. The split lists are in `splits/`.

## Reproducing the experiments

Run from the project root, in this order:

```bash
python src/env_info.py        # record software versions
python src/make_splits.py     # split lists + dataset statistics
python src/tune.py            # parameter selection on VALIDATION (k, then lambda per method)
python src/evaluate.py        # final evaluation on TEST with the selected parameters
python src/make_figures.py    # tables, figures and per-image analysis
```

`tune.py` and `evaluate.py` process images in parallel on all CPU cores (`--jobs N` to change it);
each image is segmented on a single thread, so the reported runtimes are single-thread times.
Total time on 2 CPU cores: about 25 minutes. No GPU is needed.

## Method

**Preprocessing.** Images are used at their original resolution (no resizing). RGB is converted to
CIELAB (scikit-image) and divided by 100, so L lies in [0, 1] and a, b roughly in [-1, 1].

**Features.**
- Colour only: f = (L, a, b) / 100.
- Colour + position: f = (L, a, b) / 100 concatenated with λ · (x, y) / max(H, W). Coordinates are
  divided by the longer image side, so they lie in [0, 1] and keep the aspect ratio. λ = 0 gives
  colour only; a larger λ makes spatial distance more important and regions more compact.

**Clustering approaches** (scikit-learn, `random_state = 42` everywhere):

| Method | Settings |
|---|---|
| K-means | k-means++ initialization, 4 initializations (best inertia kept), max 300 iterations, tolerance 1e-4, all pixels |
| GMM (EM) | full covariances, 2 initializations from K-means, max 100 EM iterations, tolerance 1e-3, covariance regularization 1e-4; fitted on 10,000 randomly sampled pixels, then every pixel is assigned to its most probable component |
| Spectral clustering | normalized-cut relaxation on a fully connected graph of 3,000 randomly sampled pixels, Gaussian affinity exp(-‖f_p − f_q‖² / 2σ²) with σ = median pairwise distance; labels discretized with `cluster_qr`; every other pixel takes the label of its nearest sampled pixel in feature space |

**Regions.** Each cluster is one region (k labels per image); a cluster may consist of several
spatially disconnected parts. The number of connected parts is also reported.

## Parameter selection (validation split only)

Selection criterion: mean Adjusted Rand Index over the 100 validation images (ARI is corrected for
chance and is not biased towards few or many regions).

1. **k** ∈ {3, 4, 6, 8, 12}, chosen with colour-only K-means and then fixed for every method, so the
   principal comparison uses the same number of regions.
2. **λ** ∈ {0.1, 0.25, 0.5, 1, 2}, chosen separately for each method with k fixed.

The selected values are saved in `configs/selected_params.json`; all validation scores are logged in
`logs/` (`tune_k.csv`, `tune_lambda.csv` and per-image files).

## Evaluation (test split)

Each metric is computed against **every** human annotation of an image and averaged over the
annotations, then averaged over the 200 test images (95% bootstrap confidence intervals over images).

- **mIoU**: one-to-one matching between predicted and reference regions with the Hungarian algorithm
  (maximizing total IoU); mIoU is the mean IoU of the matched pairs (min(#reference, #predicted) pairs).
- **ARI**: adjusted Rand index over all pixels.
- **Boundary F-score**: tolerance 0.0075 × image diagonal (≈ 4.3 pixels, the BSDS default); precision
  and recall computed with distance transforms between predicted boundaries and the reference
  `Boundaries` maps (an approximation of the BSDS one-to-one boundary matching).

Also reported: runtime per image (features + clustering, one thread), number of clusters and number
of connected regions.

## Reproducibility

- Seed 42 for Python `random`, NumPy and every scikit-learn estimator; pixel samples are drawn with
  `np.random.default_rng(42)`.
- All methods are deterministic given the seed. Remaining sources of variation: floating-point
  differences between machines and library versions, which can change K-means/EM tie-breaking, and
  runtimes, which depend on the hardware.

## Repository structure

```
├── README.md, requirements.txt, LICENSE
├── splits/                  # train.txt, val.txt, test.txt (official BSDS500 splits)
├── configs/selected_params.json
├── logs/                    # validation scores for every k and lambda
├── src/
│   ├── common.py            # configuration, data loading, features, seeds
│   ├── methods.py           # K-means, GMM, spectral clustering
│   ├── metrics.py           # mIoU (Hungarian), ARI, Boundary F-score
│   ├── runner.py            # segment + evaluate one image
│   ├── make_splits.py, tune.py, evaluate.py, make_figures.py, env_info.py
└── results/
    ├── environment.json, dataset_stats.csv, test_summary.csv/.md, test_per_image.csv,
    │   spatial_effect_test.csv, correlations_test.csv, test_image_properties.csv
    ├── predictions/         # test label maps of every method (.npz)
    └── figures/             # parameter selection, segmentation examples
```

Code license: MIT.
