"""Extract and CRC-check the official image ZIP, keeping verified existing members."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZipFile
import zlib

from acquire import ROOT


def check_or_write(job):
    path, expected, checksum, content = job
    if path.is_file():
        data = path.read_bytes()
        if len(data) == expected and zlib.crc32(data) == checksum:
            return "reused"
    with path.open("wb") as stream:
        stream.write(content)
    return "written"


def extract(archive, workers=16):
    target = ROOT / "raw_data" / "extracted"
    target.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with ZipFile(archive) as zipped:
        members = zipped.infolist()
        required = sum(item.file_size for item in members) + len(members) * 4096
        if shutil.disk_usage(target).free < required:
            raise SystemExit(f"Insufficient free space for extraction: {required} bytes required")
        names = set()
        files = []
        for item in members:
            relative = PurePosixPath(item.filename)
            if relative.is_absolute() or ".." in relative.parts or any(
                    ":" in part or "\\" in part for part in relative.parts):
                raise ValueError(f"Unsafe archive member {item.filename}")
            safe_path = target.joinpath(*relative.parts)
            if item.filename.casefold() in names:
                raise ValueError(f"Overlapping archive filename {item.filename}")
            names.add(item.filename.casefold())
            if item.is_dir():
                safe_path.mkdir(parents=True, exist_ok=True)
                counts["explicit_directories"] += 1
            else:
                files.append((safe_path, item))
        for parent in {path.parent for path, _ in files}:
            parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for offset in range(0, len(files), 512):
                batch = files[offset:offset + 512]
                jobs = ((path, item.file_size, item.CRC, zipped.read(item)) for path, item in batch)
                counts.update(pool.map(check_or_write, jobs))
                if offset and offset % 25600 == 0:
                    print(f"Extracted or verified {offset:,} files", flush=True)
    counts["total_files"] = counts["reused"] + counts["written"]
    output = ROOT / "raw_data/extraction_summary.json"
    output.write_text(json.dumps(dict(counts), indent=2))
    print(json.dumps(dict(counts), indent=2), flush=True)
    return counts


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    extract(args.archive, args.workers)
