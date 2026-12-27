"""Final evaluation on the TEST split with the parameters selected on validation.
Every method is run once per test image, in both feature variants.
Usage: python src/evaluate.py [--jobs N]"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import CONFIG_DIR, METHODS, RESULTS_DIR, SEED, list_ids, load_json, set_seed
from runner import run_one


def bootstrap_ci(x, n=2000, seed=SEED):
    """95% bootstrap confidence interval of the mean over test images."""
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()
    set_seed(SEED)
    params = load_json(CONFIG_DIR / "selected_params.json")
    k, lams = params["k"], params["lambda"]
    test = list_ids("test")

    variants = [(m, None) for m in METHODS] + [(m, lams[m]) for m in METHODS]
    out = Parallel(n_jobs=args.jobs)(delayed(run_one)("test", i, m, k, lam, True)
                                     for m, lam in variants for i in test)
    rows = [r for r, _ in out]
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "test_per_image.csv", index=False)

    # Label maps of every test image, for the figures
    pred_dir = RESULTS_DIR / "predictions"
    pred_dir.mkdir(exist_ok=True)
    for (m, lam) in variants:
        name = f"{m}_{'color' if lam is None else 'colorpos'}"
        maps = {r["image"]: lab for r, lab in out if r["method"] == m and r["lam"] == (0.0 if lam is None else lam)
                and r["features"] == ("color" if lam is None else "color+position")}
        np.savez_compressed(pred_dir / f"{name}.npz", **maps)

    summary = []
    for (m, feat), g in df.groupby(["method", "features"], sort=False):
        row = {"method": m, "features": feat, "k": k, "lambda": float(g["lam"].iloc[0])}
        for key in ["miou", "ari", "bf"]:
            lo, hi = bootstrap_ci(g[key].to_numpy())
            row.update({key: g[key].mean(), f"{key}_ci_low": lo, f"{key}_ci_high": hi})
        row.update(runtime_s=g["runtime_s"].mean(), n_clusters=g["n_clusters"].mean(),
                   n_components=g["n_components"].mean())
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(RESULTS_DIR / "test_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
