"""Measure descriptive domain and class appearance in a balanced release sample."""
import csv
from collections import defaultdict
from io import BytesIO
import json
import random
import zipfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from inventory import ROOT, write_csv


def appearance(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, w = gray.shape
    margin = min(h, w) // 8
    corners = np.zeros(gray.shape, dtype=bool)
    for y in (0, h - margin):
        for x in (0, w - margin):
            corners[y:y + margin, x:x + margin] = True
    low_sat = corners & (hsv[:, :, 1] < 45) & (gray > 12)
    r, g, b = rgb.mean(axis=(0, 1))
    probs = np.bincount(gray.ravel()) / gray.size
    probs = probs[probs > 0]
    return dict(mean_r=r, mean_g=g, mean_b=b, brightness=gray.mean(), contrast=gray.std(),
                edge_fraction=(cv2.Canny(gray, 65, 130) > 0).mean(),
                laplacian_variance=cv2.Laplacian(gray, cv2.CV_64F).var(),
                gray_entropy=-np.sum(probs * np.log2(probs)),
                horizontal_texture=np.abs(np.diff(gray.astype(np.int16), axis=1)).mean(),
                mean_corner_gray=gray[corners].mean(), corner_near_black=(gray[corners] <= 12).mean(),
                corner_low_sat_fraction=low_sat.sum() / corners.sum(),
                low_sat_corner_gray=gray[low_sat].mean() if low_sat.sum() >= 32 else "")


def main():
    cv2.setNumThreads(1)
    rng = random.Random(610696)
    strata = defaultdict(list)
    input_path = ROOT / "manifests/image_manifest.csv"
    with input_path.open() as stream:
        for row in csv.DictReader(stream):
            if row["status"] == "readable":
                strata[row["domain"], row["pattern"], row["extrusion_class"]].append(
                    (row["relative_path"], row["image_id"]))
    rows = []
    with zipfile.ZipFile(ROOT / "raw_data/archives/sub-buildplate-images.zip") as zipped:
        for (domain, pattern, category), images in sorted(strata.items()):
            for path, image_id in rng.sample(images, min(300, len(images))):
                with Image.open(BytesIO(zipped.read(path))) as image:
                    row = appearance(np.asarray(image.convert("RGB")))
                rows.append(dict(image_id=image_id, relative_path=path, domain=domain,
                                 pattern=pattern, extrusion_class=category, **row))
    output = ROOT / "manifests/release_appearance_sample.csv"
    write_csv(output, rows[0].keys(), rows)
    features = list(rows[0])[5:]
    keys = sorted(strata)
    medians = {}
    feature_samples = {}
    for domain, pattern, category in keys:
        subset = [row for row in rows if (row["domain"], row["pattern"], row["extrusion_class"]) ==
                  (domain, pattern, category)]
        values = {feature: [float(row[feature]) for row in subset if row[feature] != ""] for feature in features}
        feature_samples[domain, pattern, category] = values
        medians["/".join((domain, pattern, category))] = {
            feature: dict(n=len(v), median=float(np.median(v)) if v else None) for feature, v in values.items()}
    domains = {}
    for domain in ("real", "synthetic"):
        domains[domain] = {feature: float(np.median([row[feature] for row in rows if row["domain"] == domain
                                                   and row[feature] != ""])) for feature in features}
    summary = dict(samples=len(rows), samples_per_stratum=300, strata_medians=medians, domain_medians=domains)
    (ROOT / "manifests/release_appearance_summary.json").write_text(json.dumps(summary, indent=2))
    figure, axes = plt.subplots(4, 4, figsize=(16, 12), layout="constrained")
    for axis, feature in zip(axes.flat, features):
        axis.boxplot([feature_samples[key][feature] for key in keys], showfliers=False)
        axis.set_xticks(range(1, len(keys) + 1), [" ".join(key) for key in keys], rotation=65, ha="right", fontsize=6)
        axis.set_title(feature.replace("_", " "))
    for axis in list(axes.flat)[len(features):]:
        axis.set_axis_off()
    figure.suptitle("Balanced 3,600-image release sample | descriptive appearance")
    path = ROOT / "figures/dataset_distribution_plots"
    path.mkdir(parents=True, exist_ok=True)
    figure.savefig(path / "release_appearance.png", dpi=140)
    print(json.dumps({"samples": len(rows), "domain_medians": domains}, indent=2))


if __name__ == "__main__":
    main()
