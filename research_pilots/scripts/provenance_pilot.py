"""Inspect release filenames, G-code state changes, and local prerequisites."""
from collections import Counter, defaultdict
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT.parent / "research_audit"
source = next((AUDIT / "original_code/extracted").glob("*/01 Data Generation"))
rows = defaultdict(Counter)
with (AUDIT / "manifests/image_manifest.csv").open() as stream:
    for row in csv.DictReader(stream):
        stem = PurePosixPath(row["relative_path"]).stem
        prefix = tuple(row[k] for k in ("domain", "pattern", "split", "extrusion_class"))
        rows[prefix]["numeric_filenames" if stem.isascii() and stem.isdecimal() else "other_filenames"] += 1
gcode = next(source.rglob("Big Data Gather.gcode"))
commands = []
for index,line in enumerate(gcode.read_text(errors="replace").splitlines(),1):
    match = re.search(r"^M221\s+S([\d.]+)", line)
    if match:
        commands.append(dict(gcode_line=index, programmed_percent=float(match[1])))
with (ROOT / "manifests/gcode_zones.csv").open("w", newline="") as stream:
    out = csv.DictWriter(stream, fieldnames=commands[0].keys())
    out.writeheader()
    out.writerows(commands)
file_hashes = {str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*")
               if p.is_file() and p.name != ".DS_Store"}
release = dict(directory_strata=[dict(domain=k[0],pattern=k[1],split=k[2],extrusion_class=k[3],**v)
                                 for k,v in sorted(rows.items())],
               gcode_M221_count=len(commands), gcode_percent_counts=dict(Counter(r["programmed_percent"] for r in commands)),
               source_file_sha256=file_hashes,
               working_scene_sha256=hashlib.sha256((ROOT/"simulation/working.blend").read_bytes()).hexdigest())
(ROOT/"manifests/provenance.json").write_text(json.dumps(release,indent=2))
class Memory(ctypes.Structure):
    _fields_=[("length",ctypes.c_uint32),("load",ctypes.c_uint32)]+[(name,ctypes.c_uint64)
               for name in ("total_phys","avail_phys","total_page","avail_page","total_virtual","avail_virtual","extended")]
memory=Memory()
memory.length=ctypes.sizeof(memory)
has_memory=ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
gpu = subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],
                     capture_output=True,text=True)
environment=dict(os=platform.platform(),python=platform.python_version(),cpu_count=os.cpu_count(),
                 disk_free_bytes=shutil.disk_usage(ROOT).free, total_ram_bytes=memory.total_phys if has_memory else None,
                 available_ram_bytes=memory.avail_phys if has_memory else None, gpu=gpu.stdout.strip(),
                 cpu_registry=subprocess.run(["reg","query",r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                                              "/v","ProcessorNameString"],capture_output=True,text=True).stdout.strip())
(ROOT/"manifests/environment.json").write_text(json.dumps(environment,indent=2))
print(environment)
print("G-code extrusion override counts:",release["gcode_percent_counts"])
print("Filename classes:",Counter({k:sum(v[k] for v in rows.values()) for k in ("numeric_filenames","other_filenames")}))
