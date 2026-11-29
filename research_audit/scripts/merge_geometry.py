"""Attach manual judgments to exploratory measurement rows and summarize detector output."""
from collections import Counter, defaultdict
import csv
import json
import math

import numpy as np
from inventory import ROOT, write_csv


def read(path, key):
    with path.open() as stream:
        return {r[key]: r for r in csv.DictReader(stream)}


summary = {}
for scope, root in [("release", ROOT / "manifests"), ("baseline", ROOT / "manifests/baseline_sample")]:
    path = root / "geometry_sample_measurements.csv"
    rows = read(path, "image_id")
    manual = read(root / "manual_geometry_review.csv", "image_id_prefix")
    width_path = root / "manual_width_results.csv"
    widths = read(width_path, "image_id") if width_path.is_file() else {}
    if not set(manual) <= {key[:10] for key in rows} or not set(widths) <= rows.keys():
        raise ValueError(f"{scope}: manual review has unmatched example IDs")
    strata = defaultdict(list)
    for image_id, row in rows.items():
        record = manual.get(image_id[:10], {})
        width = widths.get(image_id, {})
        row.update(manual_center_agreement=record.get("algorithm_center_agreement", "unreviewed"),
                   manual_ring=record.get("apparent_boundary", "unreviewed"),
                   manual_geometry_notes=record.get("notes", ""),
                   width_px=width.get("apparent_width_px", ""),
                   width_source="manual_edge_landmarks" if width.get("apparent_width_px") else "",
                   width_review_notes=width.get("review_notes", ""))
        strata[row["domain"], row["pattern"]].append(row)
    write_csv(path, next(iter(rows.values())).keys(), rows.values())
    stats = {}
    for key, members in sorted(strata.items()):
        candidates = [r for r in members if int(r["circle_candidates"])]
        stats["/".join(key)] = dict(
            examples=len(members), with_circle=len(candidates),
            median_radius_px=float(np.median([float(r["candidate_radius_px"]) for r in candidates])),
            median_midpoint_offset_px=float(np.median([math.hypot(float(r["candidate_x"]) - 112,
                                                                 float(r["candidate_y"]) - 112) for r in candidates])))
    summary[scope] = dict(samples=len(rows), manual_reviews=len(manual),
                          manual_center_agreements=sum(r["algorithm_center_agreement"] == "yes" for r in manual.values()),
                          manual_widths=sum(bool(r.get("apparent_width_px")) for r in widths.values()), strata=stats)
(ROOT / "manifests/geometry_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
