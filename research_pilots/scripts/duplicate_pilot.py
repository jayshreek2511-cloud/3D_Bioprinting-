"""Screen the 2,400-image baseline with dihedral dHash and verify a bounded subset."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT.parent / "research_audit"
SOURCE = AUDIT / "original_code/baseline/bioprinting_sample"
with (AUDIT / "manifests/baseline_sample/image_manifest.csv").open() as stream:
    rows = list(csv.DictReader(stream))
cv.setNumThreads(1)
grays = []
colors = []
for row in rows:
    with Image.open(SOURCE / row["relative_path"]) as image:
        colors.append(image.convert("RGB"))
        grays.append(np.asarray(image.convert("L").resize((96,96))))


def turn(matrix, variant):
    return np.rot90(np.fliplr(matrix) if variant >= 4 else matrix, variant % 4)


def hash64(gray):
    thumb = cv.resize(gray, (9, 8), interpolation=cv.INTER_AREA)
    return int.from_bytes(np.packbits((thumb[:,1:] > thumb[:,:-1]).ravel()).tobytes(), "little")


# Seven nonoverlapping bands guarantee a shared band at radius <= 6.
def signatures(bits):
    for band in range(7):
        yield band, (bits >> (band*9)) & (1023 if band==6 else 511)


hashes = [hash64(img) for img in grays]
index = defaultdict(list)
for i, bits in enumerate(hashes):
    for key in signatures(bits):
        index[key].append(i)
neighbors = {}
for a, gray in enumerate(grays):
    for variant in range(8):
        query = hash64(turn(gray, variant))
        hits = set()
        for key in signatures(query):
            hits.update(index[key])
        for b in hits:
            if a == b:
                continue
            distance = (query ^ hashes[b]).bit_count()
            if distance <= 6:
                key = (min(a,b), max(a,b))
                old = neighbors.get(key)
                if old is None or distance < old[0]:
                    neighbors[key] = (distance, a, b, variant)
summary = {}
for threshold in (0, 3, 6):
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    report = Counter()
    for distance, a, b, variant in neighbors.values():
        if distance > threshold:
            continue
        parent[find(a)] = find(b)
        report["pairs"] += 1
        report["cross_folder_pairs"] += rows[a]["split"] != rows[b]["split"]
        report["cross_class_pairs"] += rows[a]["extrusion_class"] != rows[b]["extrusion_class"]
        report["cross_folder_cross_class_pairs"] += (rows[a]["split"] != rows[b]["split"] and
                                                     rows[a]["extrusion_class"] != rows[b]["extrusion_class"])
        report["identity_would_match"] += (hashes[a] ^ hashes[b]).bit_count() <= threshold
    components = Counter(find(i) for i in range(len(rows)))
    summary[threshold] = dict(report, largest_components=sorted(components.values(), reverse=True)[:8])
rng = random.Random(13939763)
screen = defaultdict(list)
for d, a, b, variant in neighbors.values():
    if rows[a]["split"] != rows[b]["split"]:
        screen[rows[a]["domain"], rows[a]["pattern"], d <= 3,
               rows[a]["extrusion_class"] == rows[b]["extrusion_class"]].append((d,a,b,variant))
chosen = [p for key in sorted(screen) for p in rng.sample(screen[key], min(12,len(screen[key])))]
results = []
for distance, a, b, variant in chosen:
    first = np.ascontiguousarray(turn(grays[a], variant))
    second = grays[b]
    e1 = cv.Canny(first, 55, 110)
    e2 = cv.Canny(second, 55, 110)
    (dx, dy), response = cv.phaseCorrelate(np.float32(e1), np.float32(e2))
    limited = np.hypot(dx,dy) <= 12
    translated = cv.warpAffine(e1, np.float32([[1,0,dx],[0,1,dy]]), (96,96)) if limited else e1
    k = np.ones((3,3), np.uint8)
    first_mask, second_mask = translated > 64, e2 > 64
    edge_f1 = ((first_mask & (cv.dilate(e2,k)>0)).sum() + (second_mask & (cv.dilate(translated,k)>64)).sum()) / max(
        1, first_mask.sum()+second_mask.sum())
    results.append(dict(image_a=rows[a]["image_id"],image_b=rows[b]["image_id"],path_a=rows[a]["relative_path"],
                        path_b=rows[b]["relative_path"],class_a=rows[a]["extrusion_class"],
                        class_b=rows[b]["extrusion_class"],domain_a=rows[a]["domain"],domain_b=rows[b]["domain"],
                        distance=distance, transformation=variant,dx=dx,dy=dy,
                        translation_used=bool(limited),registration_response=response,edge_agreement=float(edge_f1),
                        source_relationship="unverified"))
with (ROOT / "manifests/registered_pairs.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)
selected = sorted(zip(results, chosen), key=lambda p:p[0]["edge_agreement"],reverse=True)
visual = selected[:6] + [p for p in selected if p[0]["class_a"]!=p[0]["class_b"]][:6] + selected[-4:]
canvas = Image.new("RGB", (440, (len(visual)+1)//2 * 128), "white")
draw = ImageDraw.Draw(canvas)
for i,(r,(_,a,b,v)) in enumerate(visual):
    x, y = (i%2)*220,(i//2)*128
    canvas.paste(Image.fromarray(np.ascontiguousarray(turn(np.asarray(colors[a].resize((100,100))), v))), (x,y))
    canvas.paste(colors[b].resize((100,100)), (x+105,y))
    draw.text((x,y+103),f"{r['class_a']} / {r['class_b']}   d={r['distance']}  e={r['edge_agreement']:.2f}",fill="black")
canvas.save(ROOT / "figures/registered_examples.jpg")
summary["registered_pairs"] = len(results)
summary["registration_edge_median"] = float(np.median([r["edge_agreement"] for r in results]))
summary["exact_release_groups"] = json.loads((AUDIT / "manifests/release_exact_summary.json").read_text())
(ROOT / "manifests/duplicate_pilot.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
