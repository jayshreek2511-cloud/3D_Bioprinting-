"""Inventory decoded images and compare duplicates without training."""
import argparse
from collections import Counter, defaultdict
import csv
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO
import zipfile
import hashlib
import itertools
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from archive_index import IMAGE_EXTENSIONS, ROOT, labels

UNKNOWN_FIELDS = ("source_image_id", "source_video_id", "printing_run_id",
                  "material_id", "nozzle_id", "camera_id")


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def image_row(relative, payload):
    path = Path(relative)
    domain, pattern, category, split, augmentation = labels(relative)
    row = dict(image_id=hashlib.sha256(relative.encode()).hexdigest()[:20],
               relative_path=relative, filename=path.name, extension=path.suffix.lower(),
               size_bytes=len(payload), domain=domain, pattern=pattern, extrusion_class=category,
               split=split, augmentation_directory=augmentation, image_augmentation_status="unknown",
               sha256=hashlib.sha256(payload).hexdigest(), status="readable",
               metadata_availability="directory_labels_only", **{field: "unknown" for field in UNKNOWN_FIELDS})
    row.update(width="", height="", channels="", decoded_sha256="", dhash="")
    try:
        with Image.open(BytesIO(payload)) as image:
            rgb = image.convert("RGB")
            thumbnail = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
            bits = np.packbits((thumbnail[:, 1:] > thumbnail[:, :-1]).ravel())
            pixel_digest = hashlib.sha256(f"{image.size}:RGBA:".encode())
            pixel_digest.update(image.convert("RGBA").tobytes())
            row.update(width=image.width, height=image.height, channels=len(image.getbands()),
                       decoded_sha256=pixel_digest.hexdigest(), dhash=bits.tobytes().hex())
    except (OSError, ValueError) as error:
        row["status"] = f"unreadable: {type(error).__name__}"
    return row


def montage(items, output, columns=4, tile=168):
    if not items:
        return
    canvas = Image.new("RGB", (columns * tile, math.ceil(len(items) / columns) * (tile + 32)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (image, caption) in enumerate(items):
        x, y = index % columns * tile, index // columns * (tile + 32)
        canvas.paste(ImageOps.contain(image.convert("RGB"), (tile, tile)), (x, y))
        draw.multiline_text((x + 1, y + tile), caption, fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def duplicates(rows, mode):
    indexes = {key: defaultdict(list) for key in ("sha256", "decoded_sha256")}
    near_buckets = defaultdict(list)
    duplicate_rows = []
    candidate_pairs = []
    skipped = 0
    for row in rows:
        for key, index in indexes.items():
            if row[key]:
                index[row[key]].append(row)
        if mode == "none" or not row["dhash"]:
            continue
        bits = int(row["dhash"], 16)
        keys = [(offset, (bits >> (16 * offset)) & 65535) for offset in range(4)]
        previous = set()
        for key in keys:
            bucket = near_buckets[key]
            if len(bucket) <= 120:
                previous.update(bucket)
            else:
                skipped += 1
            bucket.append((bits, row["image_id"], row["decoded_sha256"]))
        for other_bits, other_id, other_digest in sorted(previous):
            distance = (bits ^ other_bits).bit_count()
            if distance <= 3 and row["decoded_sha256"] != other_digest:
                candidate_pairs.append((other_id, row["image_id"], distance))
    pairs = {row["image_id"]: row for row in rows}
    for kind, index in indexes.items():
        for digest, members in index.items():
            if len(members) > 1:
                duplicate_rows.append((kind, digest, members, ""))
    for left, right, distance in candidate_pairs:
        duplicate_rows.append(("dhash_candidate", f"{left}-{right}", [pairs[left], pairs[right]], distance))
    return duplicate_rows, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--scope", required=True, choices=["baseline", "release"])
    parser.add_argument("--near", choices=["indexed", "none"], default="indexed")
    args = parser.parse_args()
    output = ROOT / "manifests" / ("baseline_sample" if args.scope == "baseline" else "")
    figures = ROOT / "figures" / ("baseline" if args.scope == "baseline" else "")
    root = args.source
    if not root.exists():
        raise SystemExit(f"Missing source {root}")
    with (nullcontext(None) if root.is_dir() else zipfile.ZipFile(root)) as zipped:
        paths = ([path.relative_to(root).as_posix() for path in sorted(root.rglob("*")) if path.is_file()]
                 if zipped is None else [item.filename for item in zipped.infolist() if not item.is_dir()])
        paths = [path for path in paths if "__MACOSX" not in Path(path).parts]
        read = lambda name: (root / name).read_bytes() if zipped is None else zipped.read(name)
        images = [name for name in paths if Path(name).suffix.lower() in IMAGE_EXTENSIONS]
        rows = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            for start in range(0, len(images), 1024):
                batch = images[start:start + 1024]
                rows.extend(pool.map(image_row, batch, map(read, batch)))
                if start and start % 51200 == 0:
                    print(f"Decoded {start:,} images", flush=True)
    if not rows:
        raise SystemExit("No image files found")
    write_csv(output / "image_manifest.csv", rows[0].keys(), rows)
    sample_zip = None if root.is_dir() else zipfile.ZipFile(root)
    def load_sample(name):
        if root.is_dir():
            with Image.open(root / name) as image:
                return image.copy()
        with Image.open(BytesIO(sample_zip.read(name))) as image:
            return image.copy()

    groups, skipped = duplicates(rows, args.near)
    write_csv(output / "duplicate_groups.csv", ("method", "group", "distance", "image_id", "path", "split", "class"),
              (dict(method=kind, group=group, distance=distance, image_id=row["image_id"],
                    path=row["relative_path"], split=row["split"], **{"class": row["extrusion_class"]})
               for kind, group, members, distance in groups for row in members))
    cross = Counter(kind for kind, _, members, _ in groups if len({r["split"] for r in members}) > 1)
    for index, (kind, _, members, _) in enumerate(sorted(groups, key=lambda group: (
            len({r["split"] for r in group[2]}) == 1, group[0] == "dhash_candidate"))[:12]):
        montage([(load_sample(row["relative_path"]),
                  f"{row['image_id'][:10]} {row['extrusion_class']}\n{row['split']} {kind}") for row in members[:8]],
                figures / f"duplicate_examples/{index:02d}.jpg")
    strata = defaultdict(list)
    for row in rows:
        if row["status"] == "readable":
            strata[row["domain"], row["pattern"], row["extrusion_class"]].append(row)
    rng = random.Random(13939763)
    selected = []
    for stratum, members in sorted(strata.items()):
        sample = rng.sample(members, min(8, len(members)))
        selected.extend(sample)
        montage([(load_sample(row["relative_path"]),
                  f"{row['image_id'][:10]} {row['extrusion_class']}\n{row['split']} {row['filename']}") for row in sample],
                figures / ("representative_contact_sheets/" + "_".join(stratum) + ".jpg"))
    write_csv(output / "stratified_sample.csv", rows[0].keys(), selected)
    if sample_zip is not None:
        sample_zip.close()
    counts = Counter((r["domain"], r["pattern"], r["extrusion_class"], r["split"]) for r in rows)
    write_csv(output / "decoded_counts.csv", ("domain", "pattern", "class", "split", "count"),
              (dict(domain=d, pattern=p, split=s, count=n, **{"class": c}) for (d, p, c, s), n in sorted(counts.items())))
    summary = dict(scope=args.scope, images=len(rows), unreadable=sum(r["status"] != "readable" for r in rows),
                   other_files=dict(Counter(Path(p).suffix.lower() for p in paths if Path(p).suffix.lower() not in IMAGE_EXTENSIONS)),
                   dimensions=dict(Counter(f"{r['width']}x{r['height']}x{r['channels']}" for r in rows)),
                   groups=dict(Counter(kind for kind, _, _, _ in groups)), cross_split_groups=dict(cross),
                   skipped_hot_bucket_queries=skipped)
    (output / "inventory_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


