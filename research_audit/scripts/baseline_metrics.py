"""Recompute archived baseline metrics, split counts, and sample summaries."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from inventory import ROOT


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    sample = ROOT / "manifests/baseline_sample"
    images = records(sample / "image_manifest.csv")
    pairs = records(sample / "duplicate_groups.csv")
    order = {"real": 0, "synthetic": 1}
    quality = {"good": 0, "under": 1, "over": 2}
    images.sort(key=lambda row: (order[row["domain"]], row["pattern"], quality[row["extrusion_class"]], row["filename"]))
    train = [row for row in images if row["split"] == "train"]
    test = [row for row in images if row["split"] == "test"]
    fit, validation = train_test_split(train, test_size=.2, random_state=42,
                                       stratify=[r["extrusion_class"] for r in train])
    actual_splits = {row["image_id"]: split for split, rows in
                     [("fit", fit), ("validation", validation), ("test", test)] for row in rows}
    linked = defaultdict(list)
    for row in pairs:
        linked[row["group"]].append(row)
    cross = Counter("/".join(sorted({actual_splits[row["image_id"]] for row in members}))
                    for members in linked.values())
    prediction_rows = records(ROOT / "original_code/baseline/baseline_results/predictions.csv")
    matrix = Counter((row["Actual"], row["Predicted"]) for row in prediction_rows)
    agree = sum(matrix[c, c] for c in quality)
    by_class = {}
    for c in quality:
        tp = matrix[c, c]
        support = sum(matrix[c, p] for p in quality)
        predictions = sum(matrix[p, c] for p in quality)
        by_class[c] = dict(support=support, precision=tp / predictions, recall=tp / support,
                           f1=2 * tp / (support + predictions))
    geo = records(sample / "geometry_sample_measurements.csv")
    domains = {}
    for domain in order:
        rows = [r for r in geo if r["domain"] == domain]
        keys = ("mean_red", "mean_green", "mean_blue", "brightness", "contrast", "saturation", "edge_density",
                "sharpness", "texture_entropy")
        domains[domain] = {key: float(np.median([float(r[key]) for r in rows])) for key in keys}
    summary = dict(baseline_counts=dict(fit=len(fit), validation=len(validation), test=len(test)),
                   baseline_trainable_parameters=sum((3 * 3 * 3 * 32 + 32, 3 * 3 * 32 * 64 + 64,
                                                      3 * 3 * 64 * 128 + 128, 16 * 16 * 128 * 128 + 128, 128 * 3 + 3)),
                   predictions=len(prediction_rows), correct=agree, accuracy=agree / len(prediction_rows),
                   filename_order_labels_match=[r["Actual"] for r in prediction_rows] == [r["extrusion_class"] for r in test],
                   confusion_order=list(quality), confusion_matrix=[[matrix[a, p] for p in quality] for a in quality],
                   per_class=by_class, macro_f1=sum(r["f1"] for r in by_class.values()) / len(quality),
                   candidate_pairs_by_splits=dict(cross), sample_domain_medians=domains)
    (sample / "baseline_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
