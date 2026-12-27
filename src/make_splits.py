"""Write the official BSDS500 split lists and dataset statistics.
Usage: python src/make_splits.py"""
import numpy as np
import pandas as pd

from common import DATA_ROOT, RESULTS_DIR, SPLIT_DIR, SPLITS, load_ground_truth, load_image


def main():
    SPLIT_DIR.mkdir(exist_ok=True)
    rows = []
    for split in SPLITS:
        ids = sorted(p.stem for p in (DATA_ROOT / "images" / split).glob("*.jpg"))
        (SPLIT_DIR / f"{split}.txt").write_text("\n".join(ids) + "\n")
        for i in ids:
            h, w = load_image(split, i).shape[:2]
            segs, _ = load_ground_truth(split, i)
            rows.append({"split": split, "image": i, "height": h, "width": w,
                         "n_annotations": len(segs),
                         "median_regions": float(np.median([len(np.unique(s)) for s in segs]))})
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "dataset_images.csv", index=False)
    stats = df.groupby("split").agg(
        images=("image", "count"),
        landscape=("width", lambda s: int((s > df.loc[s.index, "height"]).sum())),
        annotations_mean=("n_annotations", "mean"),
        annotations_min=("n_annotations", "min"),
        annotations_max=("n_annotations", "max"),
        regions_per_annotation_median=("median_regions", "median")).reindex(SPLITS)
    stats.to_csv(RESULTS_DIR / "dataset_stats.csv")
    print(stats.round(2).to_string())


if __name__ == "__main__":
    main()
