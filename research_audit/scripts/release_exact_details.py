"""Summarize exact groups and confirm that all decoded matches are byte matches."""
import csv
from collections import Counter, defaultdict
import json
from inventory import ROOT

path = ROOT / "manifests/duplicate_groups.csv"
groups = defaultdict(lambda: defaultdict(list))
with path.open() as stream:
    for row in csv.DictReader(stream):
        groups[row["method"]][row["group"]].append(row)
memberships = {method: {frozenset(r["path"] for r in members) for members in index.values()}
               for method, index in groups.items()}
sha = groups["sha256"]
cross = [members for members in sha.values() if len({r["split"] for r in members}) > 1]
summary = dict(groups=len(sha), member_images=sum(map(len, sha.values())),
               split_spanning_groups=len(cross), split_spanning_members=sum(map(len, cross)),
               decoded_matches_equal_byte_matches=memberships.get("sha256") == memberships.get("decoded_sha256"),
               conflicting_label_groups=sum(len({r["class"] for r in members}) > 1 for members in sha.values()),
               cross_strata=dict(Counter("/".join(sorted({r["path"].split("/")[1] for r in members}))
                                         for members in cross)),
               cross_class_group_counts=dict(Counter(members[0]["class"] for members in cross)),
               cross_individual_images_by_split=dict(Counter(r["split"] for members in cross for r in members)))
(ROOT / "manifests/release_exact_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
