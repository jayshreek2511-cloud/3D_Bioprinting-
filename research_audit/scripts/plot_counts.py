"""Plot release-wide ZIP directory counts."""
from collections import Counter
import csv

import numpy as np

import matplotlib
matplotlib.use("Agg")
import numpy as np

import matplotlib.pyplot as plt

from inventory import ROOT

with (ROOT / "manifests/dataset_counts.csv").open() as stream:
    rows = list(csv.DictReader(stream))
for pattern in ("line", "infill"):
    counts = Counter()
    for row in rows:
        if row["pattern"] == pattern:
            counts[row["domain"], row["class"]] += int(row["count"])
    observed = np.array([[counts[d, c] for c in ("good", "under", "over")] for d in ("real", "synthetic")])
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / observed.sum()
    v = np.sqrt(((observed - expected) ** 2 / expected).sum() / observed.sum())
    print(f"{pattern}: Cramer's V = {v:.3f}")
figure, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
for axis, fields in zip(axes.flat, [("domain",), ("pattern",), ("class",), ("split",),
                                   ("domain", "pattern"), ("domain", "pattern", "class")]):
    counts = Counter()
    for row in rows:
        counts[" / ".join(row[field] for field in fields)] += int(row["count"])
    axis.barh(list(counts), list(counts.values()), color="#317384")
    axis.set_title(" × ".join(fields).capitalize())
    axis.set_xlabel("Image entries")
figure.suptitle("Official release | counts from ZIP directory")
folder = ROOT / "figures/dataset_distribution_plots"
folder.mkdir(parents=True, exist_ok=True)
figure.savefig(folder / "release_counts.png", dpi=150)
