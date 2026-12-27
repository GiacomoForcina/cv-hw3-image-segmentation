"""Tables, figures and per-image analysis for the report.
Usage: python src/make_figures.py"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from skimage.color import rgb2lab
from skimage.filters import sobel

from common import CONFIG_DIR, LOG_DIR, METHODS, RESULTS_DIR, SEED, list_ids, load_ground_truth, load_image, load_json
from metrics import ari

FIG = RESULTS_DIR / "figures"
NAMES = {"kmeans": "K-means", "gmm": "GMM (EM)", "spectral": "Spectral"}
COLORS = {"kmeans": "#2a6f97", "gmm": "#e07a1f", "spectral": "#4d9a4d"}


def bootstrap_ci(x, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(means, [2.5, 97.5])


def results_table():
    s = pd.read_csv(RESULTS_DIR / "test_summary.csv")
    lines = ["| Method | Features | λ | mIoU | ARI | Boundary F | Runtime (s) | Clusters | Connected regions |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        cell = lambda k: f"{r[k]:.3f} [{r[k + '_ci_low']:.3f}, {r[k + '_ci_high']:.3f}]"
        lines.append(f"| {NAMES[r.method]} | {r.features} | {r['lambda']:g} | {cell('miou')} | {cell('ari')} | "
                     f"{cell('bf')} | {r.runtime_s:.2f} | {r.n_clusters:.1f} | {r.n_components:.0f} |")
    (RESULTS_DIR / "test_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def spatial_effect(df):
    """Paired difference (colour+position minus colour-only) per method, over test images."""
    rows = []
    for m in METHODS:
        a = df[(df.method == m) & (df.features == "color")].set_index("image").sort_index()
        b = df[(df.method == m) & (df.features == "color+position")].set_index("image").sort_index()
        for key in ["miou", "ari", "bf", "n_components"]:
            d = (b[key] - a[key]).to_numpy()
            lo, hi = bootstrap_ci(d)
            rows.append({"method": m, "metric": key, "mean_diff": d.mean(), "ci_low": lo, "ci_high": hi,
                         "images_improved": float((d > 0).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "spatial_effect_test.csv", index=False)
    print(out.round(4).to_string(index=False))


def selection_figure(params):
    k_df = pd.read_csv(LOG_DIR / "tune_k.csv")
    l_df = pd.read_csv(LOG_DIR / "tune_lambda.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for key, lab, ls in [("ari", "ARI", "-"), ("miou", "mIoU", "--"), ("bf", "Boundary F", ":")]:
        ax[0].plot(k_df.k, k_df[key], ls, marker="o", color="#333333", label=lab)
    ax[0].axvline(params["k"], color="#999999", lw=0.8)
    ax[0].set(xlabel="number of clusters k", ylabel="validation score", title="Stage 1: k (colour-only K-means)")
    ax[0].legend(frameon=False, fontsize=8)
    for m in METHODS:
        g = l_df[(l_df.method == m) & (l_df.features == "color+position")]
        c = l_df[(l_df.method == m) & (l_df.features == "color")]["ari"].iloc[0]
        ax[1].plot(g.lam, g.ari, marker="o", color=COLORS[m], label=NAMES[m])
        ax[1].axhline(c, color=COLORS[m], ls="--", lw=0.8)
    ax[1].set_xscale("log")
    ax[1].set(xlabel="spatial weight λ (log scale)", ylabel="validation ARI",
              title=f"Stage 2: λ (k = {params['k']}); dashed = colour only")
    ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "parameter_selection.png", dpi=200)
    plt.close(fig)


def mean_color(img, lab):
    """Visualize a segmentation by painting every region with its mean colour."""
    out = np.zeros_like(img, dtype=np.float64)
    for v in np.unique(lab):
        m = lab == v
        out[m] = img[m].mean(0)
    return out.astype(np.uint8)


def examples_figure(df):
    preds = {f"{m}_{f}": np.load(RESULTS_DIR / "predictions" / f"{m}_{f}.npz")
             for m in METHODS for f in ["color", "colorpos"]}
    per_img = df.groupby("image")["ari"].mean().sort_values()
    picks = [per_img.index[int(q * (len(per_img) - 1))] for q in [0.97, 0.66, 0.33, 0.03]]
    cols = [("Input", None), ("Reference #1", None)] + [(f"{NAMES[m]}\n{'colour' if f == 'color' else 'colour+pos.'}",
                                                         f"{m}_{f}") for f in ["color", "colorpos"] for m in METHODS]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(2.0 * len(cols), 1.45 * len(picks) + 0.4))
    for r, img_id in enumerate(picks):
        img = load_image("test", img_id)
        segs, _ = load_ground_truth("test", img_id)
        for c, (title, key) in enumerate(cols):
            a = axes[r, c]
            if c == 0:
                a.imshow(img)
                a.set_ylabel(f"{img_id}\nARI {per_img[img_id]:.2f}", fontsize=7)
            elif c == 1:
                a.imshow(mean_color(img, segs[0]))
            else:
                a.imshow(mean_color(img, preds[key][img_id]))
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(title, fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "examples_test.png", dpi=200)
    plt.close(fig)
    return picks


def image_properties_and_correlations(df):
    """Relate per-image ARI to colour variation, texture, region size and human agreement."""
    rows = []
    for i in list_ids("test"):
        img = load_image("test", i)
        lab = rgb2lab(img)
        segs, _ = load_ground_truth("test", i)
        agree = np.mean([ari(a, b) for a, b in itertools.combinations(segs, 2)])
        rows.append({"image": i,
                     "color_variation": float(lab[..., 1:].reshape(-1, 2).std(0).mean()),  # spread of a, b
                     "texture": float(sobel(lab[..., 0] / 100).mean()),                       # mean gradient of L
                     "gt_regions": float(np.median([len(np.unique(s)) for s in segs])),
                     "human_agreement_ari": float(agree)})
    props = pd.DataFrame(rows)
    props.to_csv(RESULTS_DIR / "test_image_properties.csv", index=False)
    out = []
    for (m, f), g in df.groupby(["method", "features"], sort=False):
        g = g.merge(props, on="image")
        for p in ["color_variation", "texture", "gt_regions", "human_agreement_ari"]:
            rho, pval = spearmanr(g[p], g["ari"])
            out.append({"method": m, "features": f, "property": p, "spearman_rho": rho, "p_value": pval})
    out = pd.DataFrame(out)
    out.to_csv(RESULTS_DIR / "correlations_test.csv", index=False)
    print(out.pivot_table(index=["method", "features"], columns="property", values="spearman_rho").round(2))
    print(f"Human vs human ARI on test (mean over annotation pairs): {props.human_agreement_ari.mean():.3f}")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    params = load_json(CONFIG_DIR / "selected_params.json")
    df = pd.read_csv(RESULTS_DIR / "test_per_image.csv", dtype={"image": str})
    results_table()
    spatial_effect(df)
    selection_figure(params)
    picks = examples_figure(df)
    print("Example images:", picks)
    image_properties_and_correlations(df)


if __name__ == "__main__":
    main()
