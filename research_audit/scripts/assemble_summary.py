"""Assemble resource provenance, local pipeline status and the lightweight share ZIP."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile

from acquire import ARCHIVES, MD5, ROOT, SIZE
from inventory import write_csv

MANIFESTS = ROOT / "manifests"
SAMPLE = MANIFESTS / "baseline_sample"
BASE = "https://advanced.onlinelibrary.wiley.com"
SUPPLEMENTS = [("adfm202424553-sup-0001-SuppMat.docx", "9 MB"),
               ("adfm202424553-sup-0002-MovieS1.mp4", "13.1 MB"),
               ("adfm202424553-sup-0003-MovieS2.mp4", "12.1 MB"),
               ("adfm202424553-sup-0004-MovieS3.mp4", "13.4 MB")]


def read_summary(path):
    return json.loads(path.read_text()) if path.is_file() else None


def write_resources(extraction):
    archive = ARCHIVES / "sub-buildplate-images.zip"
    code = ROOT / "original_code/aiPRINT-Publication.zip"
    def verified(path, size, expected):
        if not path.is_file() or path.stat().st_size != size:
            return False
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "md5").hexdigest() == expected

    release_verified = verified(archive, SIZE, MD5)
    code_verified = verified(code, 2817454, "9d4afbc1fd4443f23a74e9e85b4b2017")
    if not release_verified or not code_verified:
        raise ValueError("One or more official ZIP archives failed verification")
    fields = ("resource", "version", "url", "expected_size", "checksum", "access_status",
              "extraction_status", "archive_entries", "local_path")
    records = [
        ("Official imagery dataset", "v1", "https://zenodo.org/api/records/13939763/files/sub-buildplate-images.zip/content",
         str(SIZE), "md5:" + MD5, "checksum_verified" if release_verified else "incomplete",
         "complete_CRC_checked" if extraction else "pending", "610735",
         "raw_data/archives/sub-buildplate-images.zip"),
        ("Original published software", "Publication",
         "https://zenodo.org/records/13981630/files/psykodan/aiPRINT-Publication.zip",
         "2817454", "md5:9d4afbc1fd4443f23a74e9e85b4b2017", "checksum_verified" if code_verified else "missing",
         "complete" if (ROOT / "original_code/extracted").exists() else "pending",
         str(len(zipfile.ZipFile(code).infolist())) if code.exists() else "",
         "original_code/aiPRINT-Publication.zip"),
        ("Existing CNN", "cabce488df98933a730fd7e6f6dff35abace65a5",
         "https://github.com/I-DK-10/3D-BIOPRINTING--CNN.git", "", "git:cabce488df98933a730fd7e6f6dff35abace65a5",
         "cloned", "checked_out", "", "original_code/baseline"),
        ("Version of record", "2025", "https://doi.org/10.1002/adfm.202424553", "", "", "read_online", "", "", ""),
        ("Preprint", "v1", "https://www.biorxiv.org/content/10.1101/2024.12.07.627315v1", "", "",
         "abstract_accessible", "", "", ""),
        ("Cited hardware precursor", "2025", "https://doi.org/10.1088/1758-5090/adaa22", "", "",
         "read_abstract", "", "", ""),
        ("Cited hardware companion code", "GPL-2.0",
         "https://github.com/vsergis/In-situ-quality-monitoring-during-embedded-bioprinting-using-integrated-microscopy-and-classical-CV",
         "", "", "repository_listed", "", "", ""),
    ]
    for name, size in SUPPLEMENTS:
        local = ROOT / "literature" / name
        url = BASE + "/action/downloadSupplement?doi=10.1002%2Fadfm.202424553&file=" + name
        records.append((name, "publisher supplement", url, size, "",
                        "downloaded" if local.exists() else "HTTP_403_on_download", "", "",
                        str(local.relative_to(ROOT).as_posix()) if local.exists() else ""))
    write_csv(MANIFESTS / "resource_inventory.csv", fields, (dict(zip(fields, row)) for row in records))


def assemble():
    extraction = read_summary(ROOT / "raw_data/extraction_summary.json")
    write_resources(extraction)
    data = {
        "release": read_summary(MANIFESTS / "inventory_summary.json"),
        "archive_directory": read_summary(MANIFESTS / "archive_directory_summary.json"),
        "extraction": extraction,
        "jpeg_metadata": read_summary(MANIFESTS / "image_metadata_summary.json"),
        "release_exact_duplicates": read_summary(MANIFESTS / "release_exact_summary.json"),
        "release_appearance": read_summary(MANIFESTS / "release_appearance_summary.json"),
        "release_near_duplicate_screen": read_summary(MANIFESTS / "release_near_summary.json"),
        "baseline_inventory": read_summary(SAMPLE / "inventory_summary.json"),
        "baseline_metrics": read_summary(SAMPLE / "baseline_summary.json"),
        "baseline_release_membership": read_summary(SAMPLE / "release_membership_summary.json"),
        "training_performed": False,
        "group_independent_split_available": False,
        "geometry": read_summary(MANIFESTS / "geometry_summary.json"),
    }
    (MANIFESTS / "audit_summary.json").write_text(json.dumps(data, indent=2))
    output = ROOT / "research_audit_share.zip"
    allow_files = {"resource_inventory.csv", "dataset_counts.csv", "audit_summary.json",
                   "geometry_sample_measurements.csv", "archive_directory_summary.json",
                   "inventory_summary.json", "release_near_summary.json", "image_metadata_summary.json",
                   "decoded_counts.csv", "stratified_sample.csv", "baseline_summary.json",
                   "manual_geometry_review.csv", "manual_width_landmarks.csv", "manual_width_results.csv",
                   "release_membership_summary.json", "release_exact_summary.json", "release_appearance_summary.json",
                   "geometry_summary.json", "published_code_holdout_values.csv", "duplicate_groups.csv", "release_near_duplicate_candidates.csv"}
    files = [*ROOT.glob("reports/*.md"), *ROOT.glob("scripts/*.py"), *ROOT.glob("scripts/*.md"),
             *ROOT.glob("scripts/*.txt"), *ROOT.glob("figures/**/*.jpg"), *ROOT.glob("figures/**/*.png")]
    files.extend(path for path in MANIFESTS.rglob("*") if path.is_file() and path.name in allow_files)
    temporary = output.with_suffix(".assembling")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        for path in sorted(files):
            archive.write(path, Path("research_audit") / path.relative_to(ROOT))
    with zipfile.ZipFile(temporary) as archive:
        bad = archive.testzip()
        if bad:
            raise SystemExit(f"Share ZIP verification failed at {bad}")
    temporary.replace(output)
    print(f"{output} ({output.stat().st_size:,} bytes, {len(files)} files)")


if __name__ == "__main__":
    assemble()



