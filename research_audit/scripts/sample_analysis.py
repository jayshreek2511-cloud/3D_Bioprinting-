"""Produce pixel-space geometry candidates and descriptive appearance measurements."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from io import BytesIO
import zipfile
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from inventory import ROOT, montage, write_csv


def inspect(row, source, zipped):
    path = row["relative_path"]
    with Image.open(source / path if zipped is None else BytesIO(zipped.read(path))) as image:
        rgb = np.asarray(image.convert("RGB")).copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, w = gray.shape
    edges = cv2.Canny(gray, 65, 130)
    circles = cv2.HoughCircles(cv2.GaussianBlur(gray, (7, 7), 1.6), cv2.HOUGH_GRADIENT,
                               1.2, min(h, w) / 8, param1=100, param2=26,
                               minRadius=max(4, min(h, w) // 25), maxRadius=min(h, w) // 4)
    candidates = [] if circles is None else [
        (float(x), float(y), float(radius)) for x, y, radius in circles[0]
        if np.hypot(x - w / 2, y - h / 2) <= min(h, w) / 5]
    contour_mask = np.uint8((hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 55)) * 255
    contour_mask = cv2.morphologyEx(contour_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else None
    x, y, radius = min(candidates, key=lambda c: np.hypot(c[0] - w / 2, c[1] - h / 2)) if candidates else ("", "", "")
    center = (x, y) if candidates else (w / 2, h / 2)
    annotated = rgb.copy()
    if contour is not None:
        cv2.drawContours(annotated, [contour], -1, (0, 255, 255), 1)
    if candidates:
        cv2.circle(annotated, (round(x), round(y)), round(radius), (255, 255, 0), 1)
        cv2.drawMarker(annotated, (round(x), round(y)), (255, 255, 0), cv2.MARKER_CROSS, 9, 1)
    else:
        cv2.putText(annotated, "No circle candidate", (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 0), 1)
    polar = cv2.warpPolar(rgb, (w, h), center, min(h, w) / 2, cv2.WARP_FILL_OUTLIERS)
    brightness = gray.astype(float)
    means = rgb.mean(axis=(0, 1))
    area = cv2.contourArea(contour) if contour is not None else 0
    perimeter = cv2.arcLength(contour, True) if contour is not None else 0
    result = {key: row[key] for key in ("image_id", "relative_path", "domain", "pattern", "extrusion_class", "split")}
    result.update(circle_candidates=len(candidates), candidate_x=x, candidate_y=y, candidate_radius_px=radius,
                  polar_center="candidate" if candidates else "image_midpoint",
                  material_candidate_area_px2=area, contour_irregularity_proxy=perimeter**2 / (4 * np.pi * area) if area else "",
                  width_px="", verification="unreviewed_algorithm_output", brightness=brightness.mean(),
                  contrast=brightness.std(), mean_red=means[0], mean_green=means[1], mean_blue=means[2],
                  saturation=hsv[:, :, 1].mean(), edge_density=np.count_nonzero(edges) / edges.size,
                  sharpness=cv2.Laplacian(gray, cv2.CV_64F).var(),
                  texture_entropy=-sum(p * np.log2(p) for p in np.bincount(gray.ravel()) / gray.size if p))
    return result, Image.fromarray(rgb), Image.fromarray(annotated), Image.fromarray(polar)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--scope", required=True, choices=["baseline", "release"])
    args = parser.parse_args()
    output = ROOT / "manifests" / ("baseline_sample" if args.scope == "baseline" else "")
    figures = ROOT / "figures" / ("baseline" if args.scope == "baseline" else "")
    with (output / "stratified_sample.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    data = []
    overlays = defaultdict(list)
    polars = defaultdict(list)
    comparisons = defaultdict(dict)
    originals = defaultdict(list)
    with (nullcontext(None) if args.source.is_dir() else zipfile.ZipFile(args.source)) as zipped:
        for row in rows:
            result, image, annotated, polar = inspect(row, args.source, zipped)
            data.append(result)
            key = row["domain"], row["pattern"], row["extrusion_class"]
            caption = f"{row['image_id'][:10]} {row['extrusion_class']}\n{result['circle_candidates']} circle candidates"
            overlays[key].append((annotated, caption))
            polars[key].append((polar, f"{row['image_id'][:10]} {row['extrusion_class']}\n{result['polar_center']}"))
            comparisons[key[1:]].setdefault(key[0], []).append((image, f"{key[0]} {key[1]} {key[2]}\n{row['image_id'][:10]}"))
            originals[key[0], key[1]].append((image, f"{row['image_id'][:10]} {key[2]}"))
    for key in overlays:
        name = "_".join(key) + ".jpg"
        montage(overlays[key], figures / "nozzle_geometry_examples" / name)
        montage(polars[key], figures / "polar_transform_examples" / name)
    for key, images in originals.items():
        montage(images, figures / "geometry_review" / ("_".join(key) + ".jpg"), columns=8, tile=124)
    for key, domains in comparisons.items():
        if {"real", "synthetic"} <= domains.keys():
            paired = [item for pair in zip(domains["real"][:4], domains["synthetic"][:4]) for item in pair]
            montage(paired, figures / "real_vs_synthetic_examples" / ("_".join(key) + ".jpg"), columns=2)
    write_csv(output / "geometry_sample_measurements.csv", data[0].keys(), data)
    plot_path = figures / "dataset_distribution_plots"
    plot_path.mkdir(parents=True, exist_ok=True)
    variables = ("mean_red", "mean_green", "mean_blue", "brightness", "contrast", "saturation",
                 "edge_density", "sharpness", "texture_entropy", "material_candidate_area_px2",
                 "contour_irregularity_proxy", "candidate_radius_px")
    figure, axes = plt.subplots(4, 3, figsize=(15, 12), layout="constrained")
    keys = sorted(overlays)
    for axis, field in zip(axes.flat, variables):
        values = [[float(r[field]) for r in data if r[field] != "" and
                   (r["domain"], r["pattern"], r["extrusion_class"]) == key] for key in keys]
        axis.boxplot(values)
        axis.set_xticks(range(1, len(keys) + 1), [" ".join(k) for k in keys], rotation=55, ha="right", fontsize=7)
        axis.set_title(field.replace("_", " "))
    figure.suptitle(f"{args.scope.capitalize()} stratified sample | Geometry candidates are unverified")
    figure.savefig(plot_path / ("descriptive_features.png" if args.scope == "baseline" else "release_geometry_features.png"), dpi=140)
    print(f"Processed {len(data)} examples, {sum(r['circle_candidates'] > 0 for r in data)} with central circle candidates")


if __name__ == "__main__":
    main()



