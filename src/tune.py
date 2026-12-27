"""Parameter selection on the VALIDATION split only.
Stage 1: number of regions k, with colour-only K-means (common k for all methods).
Stage 2: spatial weight lambda of each method, with k fixed.
Selection criterion: mean ARI over the validation images. ARI is corrected for chance and is not
biased towards few or many regions, unlike matched-pair mIoU (which grows when k decreases).
Usage: python src/tune.py [--jobs N]"""
import argparse

import pandas as pd
from joblib import Parallel, delayed

from common import (CONFIG_DIR, K_GRID, LAMBDA_GRID, LOG_DIR, METHODS, SEED, SELECTION_METRIC, list_ids,
                    save_json, set_seed)
from runner import run_one


def run_grid(jobs, tasks):
    return pd.DataFrame(Parallel(n_jobs=jobs)(delayed(run_one)(*t) for t in tasks))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=-1, help="parallel processes (-1 = all cores)")
    args = parser.parse_args()
    set_seed(SEED)
    LOG_DIR.mkdir(exist_ok=True)
    val = list_ids("val")

    # Stage 1: k with colour-only K-means
    df_k = run_grid(args.jobs, [("val", i, "kmeans", k, None) for k in K_GRID for i in val])
    df_k.to_csv(LOG_DIR / "tune_k_per_image.csv", index=False)
    summary_k = df_k.groupby("k")[["miou", "ari", "bf"]].mean()
    summary_k.to_csv(LOG_DIR / "tune_k.csv")
    best_k = int(summary_k[SELECTION_METRIC].idxmax())
    print(summary_k.round(4).to_string(), f"\nSelected k = {best_k}\n")

    # Stage 2: lambda for each method (colour-only runs are also logged for reference)
    tasks = [("val", i, m, best_k, lam) for m in METHODS for lam in [None] + LAMBDA_GRID for i in val]
    df_l = run_grid(args.jobs, tasks)
    df_l.to_csv(LOG_DIR / "tune_lambda_per_image.csv", index=False)
    summary_l = df_l.groupby(["method", "features", "lam"])[["miou", "ari", "bf", "runtime_s", "n_components"]].mean()
    summary_l.to_csv(LOG_DIR / "tune_lambda.csv")
    print(summary_l.round(4).to_string())
    best_lam = {}
    for m in METHODS:
        s = df_l[(df_l.method == m) & (df_l.features == "color+position")].groupby("lam")[SELECTION_METRIC].mean()
        best_lam[m] = float(s.idxmax())

    save_json({"selected_on": "validation split (100 images)",
               "selection_metric": "mean validation ARI",
               "k_grid": K_GRID, "lambda_grid": LAMBDA_GRID, "seed": SEED,
               "k": best_k, "lambda": best_lam}, CONFIG_DIR / "selected_params.json")
    print(f"\nSelected: k = {best_k}, lambda = {best_lam}")


if __name__ == "__main__":
    main()
