"""Prepare blinded review packets and test polar-transform sensitivity without human labels."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT.parent / "research_audit"
DATA = AUDIT / "raw_data/extracted"
SEED = 13939763
rng = random.Random(SEED)
strata = defaultdict(list)
with (AUDIT / "manifests/duplicate_groups.csv").open() as stream:
    excluded = {r["image_id"] for r in csv.DictReader(stream)}
with (AUDIT / "manifests/image_manifest.csv").open() as stream:
    for row in csv.DictReader(stream):
        if row["status"] != "readable" or row["image_id"] in excluded:
            continue
        group = tuple(row[k] for k in ("domain", "pattern", "extrusion_class"))
        strata[group].append((row["image_id"], row["relative_path"], row["dhash"]))
selected = []
secondary = set()
chosen_hashes = []
for group in sorted(strata):
    pool = strata[group]
    rng.shuffle(pool)
    count = 0
    for image_id, path, dhash in pool:
        bits = int(dhash, 16)
        if any((bits ^ old).bit_count() <= 3 for old in chosen_hashes):
            continue
        chosen_hashes.append(bits)
        selected.append((image_id, path, *group))
        if count < 4:
            secondary.add(image_id)
        count += 1
        if count == 20:
            break
    if count < 20:
        raise RuntimeError(f"Insufficient candidates in {group}")
rng.shuffle(selected)
packet = ROOT / "annotations"
(packet / "images").mkdir(exist_ok=True)
fields = ["blind_id", "nozzle_visibility", "center_x_px", "center_y_px", "inner_boundary_visible",
          "outer_boundary_visible", "material_visibility", "isolated_filament", "filament_direction_deg",
          "width_eligible", "width_x1_px", "width_y1_px", "width_x2_px", "width_y2_px",
          "fresh_material_segmentation_eligible", "occlusion", "infill_merging", "confidence", "failure_reason"]
mapping = []
records = []
polar_panels = []
for index, (image_id, path, domain, pattern, label) in enumerate(selected, 1):
    blind = f"P{index:03d}"
    shutil.copyfile(DATA / path, packet / "images" / f"{blind}.jpg")
    mapping.append(dict(blind_id=blind, image_id=image_id, path=path, domain=domain, pattern=pattern,
                        extrusion_class=label, double_review=image_id in secondary))
    with Image.open(DATA / path) as source:
        rgb = np.asarray(source.convert("RGB"))
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    candidates = cv.HoughCircles(cv.GaussianBlur(gray, (7, 7), 1.6), cv.HOUGH_GRADIENT, 1.2, 28,
                                 param1=100, param2=26, minRadius=8, maxRadius=56)
    centers = [] if candidates is None else [(float(x), float(y)) for x, y, _ in candidates[0]
                                              if np.hypot(x-112, y-112) <= 44.8]
    estimate = min(centers, key=lambda p: np.hypot(p[0]-112,p[1]-112)) if centers else None
    anchors = {"midpoint": (112.,112.), "shift_4px": (116.,112.),
               "shift_8px": (120.,112.), "shift_16px": (128.,112.)}
    if estimate:
        anchors["detected"] = estimate
    polar = {key: cv.warpPolar(rgb, (100, 120), center, 90, cv.WARP_FILL_OUTLIERS)
             for key, center in anchors.items()}
    for name, data in polar.items():
        records.append(dict(blind_id=blind, domain=domain, pattern=pattern, anchor=name,
                            x=anchors[name][0], y=anchors[name][1],
                            mean_abs_gray_diff_vs_midpoint=float(np.mean(np.abs(
                                cv.cvtColor(data, cv.COLOR_RGB2GRAY).astype(float) -
                                cv.cvtColor(polar["midpoint"], cv.COLOR_RGB2GRAY))))))
    if image_id in secondary and sum(x[0] == domain and x[1] == pattern for x in polar_panels) < 3:
        polar_panels.append((domain, pattern, blind, rgb, polar))


def write(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


write(ROOT / "manifests/annotation_key.csv", mapping[0].keys(), mapping)
write(packet / "primary_reviewer.csv", fields, [{"blind_id": row["blind_id"]} for row in mapping])
for reviewer in ("A", "B"):
    write(packet / f"independent_{reviewer}.csv", fields,
          [{"blind_id": row["blind_id"]} for row in mapping if row["double_review"]])
write(ROOT / "manifests/polar_sensitivity.csv", records[0].keys(), records)
canvas = Image.new("RGB", (660, len(polar_panels)*146), "white")
draw = ImageDraw.Draw(canvas)
for i, (_, _, blind, rgb, polar) in enumerate(polar_panels):
    items = [("input", rgb)] + [(name, polar.get(name)) for name in
                                ("midpoint", "detected", "shift_4px", "shift_8px", "shift_16px")]
    for j, (name, img) in enumerate(items):
        if img is not None:
            pic = Image.fromarray(img)
            pic.thumbnail((104, 115))
            canvas.paste(pic, (j*110, i*146))
        draw.text((j*110, i*146+117), (blind if name == "input" else name), fill="black")
canvas.save(ROOT / "figures/polar_examples.jpg", quality=89)
summary = {"count":len(selected),"double_review":len(secondary), "detected":sum(r["anchor"]=="detected" for r in records),
           "median_absolute_difference":{k:round(float(np.median([r["mean_abs_gray_diff_vs_midpoint"] for r in records
                                                                  if r["anchor"]==k])),2)
                                         for k in ("detected","shift_4px","shift_8px","shift_16px")}}
(ROOT / "manifests/annotation_summary.json").write_text(json.dumps(summary,indent=2))
print(summary)
