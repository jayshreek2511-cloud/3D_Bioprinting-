"""Check released JPEG header markers for embedded metadata and inventory nonimage payloads."""
from collections import Counter
import csv
from io import BytesIO
import json
import zipfile
from PIL import Image, ExifTags

from inventory import ROOT


def headers(payload):
    if payload[:2] != b"\xff\xd8":
        return {"jpeg_signature_missing"}
    flags = set()
    start = 2
    while start + 4 <= len(payload) and payload[start] == 255:
        marker = payload[start + 1]
        if marker in (0xDA, 0xD9):
            return flags
        length = int.from_bytes(payload[start + 2:start + 4], "big")
        if length < 2:
            break
        prefix = payload[start + 4:start + 38]
        if marker == 0xE1 and prefix.startswith(b"Exif\x00\x00"):
            flags.add("EXIF")
        elif marker == 0xE1 and prefix.startswith(b"http://ns.adobe.com/xap/"):
            flags.add("XMP")
        elif marker == 0xE2 and prefix.startswith(b"ICC_PROFILE\x00"):
            flags.add("ICC")
        elif marker == 0xED and prefix.startswith(b"Photoshop 3.0"):
            flags.add("Photoshop_APP13")
        elif marker == 0xFE:
            flags.add("JPEG_comment")
        start += length + 2
    flags.add("header_scan_incomplete")
    return flags


counters = Counter()
with zipfile.ZipFile(ROOT / "raw_data/archives/sub-buildplate-images.zip") as zipped:
    output = ROOT / "manifests/image_metadata_markers.csv"
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "flags", "EXIF_tag_names"])
        for item in zipped.infolist():
            if item.is_dir():
                continue
            if not item.filename.lower().endswith((".jpeg", ".jpg")):
                print(f"Nonimage file {item.filename} {item.file_size} bytes", flush=True)
                continue
            with zipped.open(item) as entry:
                payload = entry.read(65536)
            flags = headers(payload)
            counters.update(flags or {"none"})
            if flags:
                names = []
                if "EXIF" in flags:
                    with Image.open(BytesIO(zipped.read(item))) as image:
                        names = sorted(ExifTags.TAGS.get(number, str(number)) for number in image.getexif())
                writer.writerow([item.filename, " ".join(sorted(flags)), " ".join(names)])
    (ROOT / "manifests/image_metadata_summary.json").write_text(json.dumps(dict(counters), indent=2))
print(dict(counters))
