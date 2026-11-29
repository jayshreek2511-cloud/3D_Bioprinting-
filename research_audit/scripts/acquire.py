"""Fetch and verify the official image release, optionally by resumable byte ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT / "raw_data" / "archives"
SIZE = 6512228340
MD5 = "daed76ffe746e7c163a4107e846b05ea"
URL = "https://zenodo.org/records/13939763/files/sub-buildplate-images.zip"
CENTRAL = 6435641348


def fetch(start, end, output):
    expected = end - start + 1
    for attempt in range(4):
        current = output.stat().st_size if output.exists() else 0
        if current == expected:
            return output
        if current > expected:
            raise ValueError(f"Oversize range {output}")
        headers = output.with_suffix(".headers")
        segment = output.with_suffix(".segment")
        subprocess.run(["curl", "-fsSL", "--max-time", "240", "--range",
                        f"{start + current}-{end}", "-D", str(headers), "-o", str(segment),
                        f"{URL}?range={start}-{end}-{current}"])
        header = headers.read_text(errors="replace").lower() if headers.exists() else ""
        if f"content-range: bytes {start + current}-{end}/{SIZE}" in header and segment.exists():
            with output.open("ab") as destination, segment.open("rb") as source:
                shutil.copyfileobj(source, destination)
        segment.unlink(missing_ok=True)
        headers.unlink(missing_ok=True)
        if output.exists() and output.stat().st_size == expected:
            return output
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Incomplete range {start}-{end}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory-only", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    ARCHIVES.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ARCHIVES).free < (SIZE * 3 if not args.directory_only else 2 * (SIZE - CENTRAL)):
        raise SystemExit("Insufficient free space")
    if args.directory_only:
        fetch(CENTRAL, SIZE - 1, ARCHIVES / "directory-range.bin")
        return
    archive = ARCHIVES / "sub-buildplate-images.zip"
    if not archive.exists():
        parts = ARCHIVES / "ranges"
        parts.mkdir(exist_ok=True)
        step = 64 * 1024 * 1024
        jobs = [(start, min(start + step, SIZE) - 1, parts / f"{start:010}.bin")
                for start in range(0, SIZE, step)]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            paths = list(pool.map(lambda job: fetch(*job), jobs))
        partial = archive.with_suffix(".assembling")
        with partial.open("wb") as destination:
            for path in paths:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, destination)
    else:
        partial = archive
    with partial.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "md5").hexdigest()
    if partial.stat().st_size != SIZE or checksum != MD5:
        raise SystemExit(f"Verification failed: {checksum}")
    if partial != archive:
        partial.replace(archive)
    print(f"Verified {archive} {checksum}", flush=True)
    if args.extract:
        from extract_release import extract

        extract(archive)

if __name__ == "__main__":
    main()

