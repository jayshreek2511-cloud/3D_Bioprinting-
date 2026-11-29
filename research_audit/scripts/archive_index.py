"""Read central-directory metadata without extracting image payloads."""
import collections
import csv
import json
from pathlib import Path, PurePosixPath
import zipfile

from acquire import CENTRAL, ROOT, SIZE

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif", ".gif"}


class DirectoryRange:
    def __init__(self, stream):
        self.stream = stream
        self.seek(0, 2)
        if self.tell() != SIZE:
            raise ValueError("Incomplete ZIP directory range")

    def seek(self, offset, whence=0):
        if whence == 0:
            offset -= CENTRAL
        return self.stream.seek(offset, whence) + CENTRAL

    def tell(self):
        return self.stream.tell() + CENTRAL

    def read(self, size=-1):
        return self.stream.read(size)


def labels(path):
    tokens = PurePosixPath(path).parts
    for token in tokens:
        words = token.lower().split("_")
        if len(words) >= 2 and words[-2] in {"real", "synth", "synthetic"} and words[-1] in {"line", "infill"}:
            domain = "real" if words[-2] == "real" else "synthetic"
            return (domain, words[-1],
                    next((x for x in tokens if x in {"good", "under", "over"}), "unknown"),
                    next((x for x in tokens if x in {"train", "test", "validation", "val"}), "unknown"),
                    "augmented_directory" if "augmented" in words else "unknown")
    return ("unknown",) * 5


def inspect(zipped):
    counts = collections.Counter()
    other = collections.Counter()
    directories = collections.Counter()
    compressed = 0
    uncompressed = 0
    for item in zipped.infolist():
        if item.is_dir():
            directories[item.filename] += 1
            continue
        ext = PurePosixPath(item.filename).suffix.lower()
        if ext in IMAGE_EXTENSIONS and "__MACOSX" not in PurePosixPath(item.filename).parts:
            counts[labels(item.filename) + (ext,)] += 1
        else:
            other[ext] += 1
        compressed += item.compress_size
        uncompressed += item.file_size
    with (ROOT / "manifests/dataset_counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("domain", "pattern", "class", "split", "augmentation_directory", "extension", "count"))
        writer.writerows((*key, count) for key, count in sorted(counts.items()))
    summary = dict(images=sum(counts.values()), other=dict(other), explicit_directories=sum(directories.values()),
                   unknown_labels=sum(v for k, v in counts.items() if "unknown" in k[:4]),
                   compressed_payload_bytes=compressed, uncompressed_payload_bytes=uncompressed,
                   directory_examples=list(directories)[:60])
    (ROOT / "manifests/archive_directory_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    with args.source.open("rb") as stream:
        source = DirectoryRange(stream) if args.source.stat().st_size == SIZE - CENTRAL else stream
        with zipfile.ZipFile(source) as zipped:
            inspect(zipped)
