"""Download released source material, verify the code ZIP and pin the baseline checkout."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import zipfile

from acquire import ROOT

COMMIT = "cabce488df98933a730fd7e6f6dff35abace65a5"
CODE_URL = "https://zenodo.org/records/13981630/files/psykodan/aiPRINT-Publication.zip"
PUBLISHER = "https://advanced.onlinelibrary.wiley.com/action/downloadSupplement?doi=10.1002%2Fadfm.202424553&file="
SUPPLEMENTS = ["adfm202424553-sup-0001-SuppMat.docx", "adfm202424553-sup-0002-MovieS1.mp4",
               "adfm202424553-sup-0003-MovieS2.mp4", "adfm202424553-sup-0004-MovieS3.mp4"]


def get(url, destination):
    if destination.is_file() and destination.stat().st_size > 0:
        return True
    temporary = destination.with_suffix(destination.suffix + ".part")
    completed = subprocess.run(["curl", "-fLsS", "--max-time", "60", "-C", "-", "-o",
                                str(temporary), url])
    if completed.returncode:
        print(f"Unavailable {url} (curl code {completed.returncode})", flush=True)
        return False
    temporary.replace(destination)
    return True


def main():
    code = ROOT / "original_code"
    literature = ROOT / "literature"
    for path in (code, literature):
        path.mkdir(exist_ok=True)
    archive = code / "aiPRINT-Publication.zip"
    if not get(CODE_URL, archive):
        raise SystemExit("Official code download failed")
    with archive.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "md5").hexdigest()
    if archive.stat().st_size != 2817454 or checksum != "9d4afbc1fd4443f23a74e9e85b4b2017":
        raise SystemExit("Official software archive verification failed")
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(code / "extracted")
        print(f"Verified and extracted {len(zipped.infolist())} software ZIP entries", flush=True)
    baseline = code / "baseline"
    if not baseline.exists():
        subprocess.run(["git", "clone", "--no-checkout", "https://github.com/I-DK-10/3D-BIOPRINTING--CNN.git",
                        str(baseline)], check=True)
        subprocess.run(["git", "-C", str(baseline), "checkout", "--detach", COMMIT], check=True)
    version = subprocess.check_output(["git", "-C", str(baseline), "rev-parse", "HEAD"], text=True).strip()
    if version != COMMIT:
        raise SystemExit(f"Existing baseline checkout is {version}; expected {COMMIT}")
    for record, name in [(13939763, "dataset"), (13981630, "software")]:
        get(f"https://zenodo.org/api/records/{record}", literature / f"{name}_record.json")
    for name in SUPPLEMENTS:
        get(PUBLISHER + name, literature / name)


if __name__ == "__main__":
    main()
