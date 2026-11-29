"""Screen a stratified sample of release test images for near matches in release train."""
from collections import Counter, defaultdict
import csv
from io import BytesIO
import json
import random
import zipfile

from PIL import Image
from inventory import ROOT, montage, write_csv


def read(path):
    with path.open() as stream:
        yield from csv.DictReader(stream)


def main():
    path = ROOT / "manifests/image_manifest.csv"
    rng = random.Random(13939763)
    test = defaultdict(list)
    for row in read(path):
        if row["split"] == "test" and row["dhash"]:
            test[row["domain"], row["pattern"], row["extrusion_class"]].append(
                (int(row["dhash"], 16), row["image_id"], row["relative_path"], row["decoded_sha256"]))
    queries = [item for key in sorted(test) for item in rng.sample(test[key], min(100, len(test[key])))]
    query_index = defaultdict(list)
    for index, (bits, _, _, _) in enumerate(queries):
        for offset in range(4):
            query_index[offset, (bits >> (16 * offset)) & 65535].append(index)
    hits = defaultdict(list)
    total = Counter()
    examined = 0
    for row in read(path):
        if row["split"] != "train" or not row["dhash"]:
            continue
        examined += 1
        bits = int(row["dhash"], 16)
        possible = set()
        for offset in range(4):
            possible.update(query_index.get((offset, (bits >> (16 * offset)) & 65535), ()))
        for index in possible:
            query_bits, _, _, pixel_hash = queries[index]
            distance = (bits ^ query_bits).bit_count()
            if distance <= 3 and pixel_hash != row["decoded_sha256"]:
                total[index] += 1
                # Keep a bounded reservoir per query so dense backgrounds do not dominate the CSV.
                item = (distance, row["image_id"], row["relative_path"])
                if len(hits[index]) < 10:
                    hits[index].append(item)
                else:
                    draw = rng.randrange(total[index])
                    if draw < 10:
                        hits[index][draw] = item
    records = []
    for index, matches in sorted(hits.items()):
        _, query_id, query_path, _ = queries[index]
        for distance, candidate_id, candidate_path in sorted(matches):
            records.append(dict(test_id=query_id, test_path=query_path, train_id=candidate_id,
                                train_path=candidate_path, distance=distance, query_candidate_count=total[index]))
    fields = ("test_id", "test_path", "train_id", "train_path", "distance", "query_candidate_count")
    write_csv(ROOT / "manifests/release_near_duplicate_candidates.csv", fields, records)
    summary = dict(test_queries=len(queries), train_comparators=examined, applicable_queries=len(hits),
                   candidate_pairs=sum(total.values()), exported_pairs=len(records),
                   radius=3, hashes="64-bit grayscale difference", identical_decoded_content_excluded=True)
    (ROOT / "manifests/release_near_summary.json").write_text(json.dumps(summary, indent=2))
    by_stratum = defaultdict(list)
    for record in sorted(records, key=lambda r: (r["distance"], r["test_id"])):
        parts = record["test_path"].split("/")
        key = parts[1], parts[-2]
        if all(previous["test_id"] != record["test_id"] for previous in by_stratum[key]):
            by_stratum[key].append(record)
    illustrated = [row for stratum in sorted(by_stratum) for row in by_stratum[stratum][:2]]
    with zipfile.ZipFile(ROOT / "raw_data/archives/sub-buildplate-images.zip") as archive:
        for i, row in enumerate(illustrated):
            items = []
            for split in ("test", "train"):
                name = row[f"{split}_path"]
                with Image.open(BytesIO(archive.read(name))) as image:
                    items.append((image.copy(), f"{row[f'{split}_id'][:10]} {name.split('/')[-2]}\n{split} d={row['distance']}"))
            montage(items, ROOT / f"figures/duplicate_examples/near_{i:02d}.jpg", columns=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


