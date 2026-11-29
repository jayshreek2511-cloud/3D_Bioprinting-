"""Compare the baseline subset byte hashes and their paths to the release."""
import csv
import json
from collections import Counter, defaultdict
from inventory import ROOT, write_csv

sample = ROOT / "manifests/baseline_sample"
with (sample / "image_manifest.csv").open() as stream:
    baseline = {r["relative_path"]: r for r in csv.DictReader(stream)}
hash_hits = defaultdict(list)
baseline_hashes = {r["sha256"] for r in baseline.values()}
matches = []
with (ROOT / "manifests/image_manifest.csv").open() as stream:
    for row in csv.DictReader(stream):
        if row["sha256"] in baseline_hashes:
            hash_hits[row["sha256"]].append((row["relative_path"], row["split"]))
        if row["relative_path"] in baseline:
            matching = baseline[row["relative_path"]]
            matches.append(dict(path=row["relative_path"], same_sha256=row["sha256"] == matching["sha256"],
                                same_decoded_sha256=row["decoded_sha256"] == matching["decoded_sha256"]))
summary = dict(baseline_images=len(baseline), identical_paths=len(matches),
               identical_path_and_bytes=sum(r["same_sha256"] for r in matches),
               identical_path_and_pixels=sum(r["same_decoded_sha256"] for r in matches),
               baseline_files_found_by_hash=len(hash_hits),
               baseline_hashes_in_both_release_folders=sum(len({split for _, split in hits}) > 1 for hits in hash_hits.values()))
write_csv(sample / "release_membership.csv", ("path", "same_sha256", "same_decoded_sha256"), matches)
(sample / "release_membership_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
