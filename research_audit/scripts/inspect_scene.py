"""Inspect embedded Blender datablocks and settings without loading or executing the scene."""
from collections import Counter
import re
import struct

from inventory import ROOT

HEADER = struct.Struct("<4sIQII")
OBJECT_TYPES = {"SC": "Scene", "OB": "Object", "ME": "Mesh", "CA": "Camera",
                "LA": "Light", "MA": "Material", "WO": "World", "IM": "Image", "TE": "Texture"}
ATOMS = {"char": "b", "uchar": "B", "short": "h", "ushort": "H", "int": "i",
         "uint": "I", "float": "f", "double": "d", "int8_t": "b", "uint8_t": "B"}


def blocks(data):
    offset = 12
    while offset + HEADER.size <= len(data):
        raw, size, pointer, index, count = HEADER.unpack_from(data, offset)
        code = raw.rstrip(b"\0").decode("ascii", errors="replace")
        offset += HEADER.size
        if code == "ENDB":
            return
        if offset + size > len(data):
            raise ValueError(f"Truncated block: {code}")
        yield code, index, count, data[offset:offset + size]
        offset += size


def sdna(data):
    offset = 4

    def tag(expected):
        nonlocal offset
        if data[offset:offset + 4] != expected:
            raise ValueError(f"Expected SDNA section {expected}")
        offset += 4

    def string_table():
        nonlocal offset
        total, = struct.unpack_from("<I", data, offset)
        offset += 4
        values = []
        for _ in range(total):
            end = data.index(b"\0", offset)
            values.append(data[offset:end].decode("ascii"))
            offset = end + 1
        offset = (offset + 3) & ~3
        return values

    tag(b"NAME")
    names = string_table()
    tag(b"TYPE")
    types = string_table()
    tag(b"TLEN")
    lengths = struct.unpack_from(f"<{len(types)}H", data, offset)
    offset = (offset + len(types) * 2 + 3) & ~3
    tag(b"STRC")
    total, = struct.unpack_from("<I", data, offset)
    offset += 4
    structs = []
    fields_by_type = {}
    for _ in range(total):
        type_index, fields = struct.unpack_from("<HH", data, offset)
        offset += 4
        members = {}
        field_offset = 0
        for _ in range(fields):
            member_type, name_index = struct.unpack_from("<HH", data, offset)
            offset += 4
            declaration = names[name_index]
            name = re.search(r"[a-zA-Z_]\w*", declaration).group()
            count = 1
            for dimension in re.findall(r"\[(\d+)\]", declaration):
                count *= int(dimension)
            pointer = "*" in declaration
            members[name] = (field_offset, types[member_type], count, pointer)
            field_offset += count * (8 if pointer else lengths[member_type])
        struct_name = types[type_index]
        structs.append(struct_name)
        if field_offset == lengths[type_index]:
            fields_by_type[struct_name] = members
    return structs, fields_by_type


def field(payload, type_name, path, definitions):
    offset = 0
    for name in path.split("."):
        relative, type_name, count, pointer = definitions[type_name][name]
        offset += relative
    if pointer:
        return None
    if type_name == "char" and count > 1:
        return payload[offset:offset + count].split(b"\0", 1)[0].decode(errors="replace")
    format_code = ATOMS[type_name]
    values = struct.unpack_from(f"<{count}{format_code}", payload, offset)
    return [round(x, 6) if isinstance(x, float) else x for x in values] if count > 1 else round(values[0], 6)


path = next((ROOT / "original_code/extracted").rglob("sim.blend"))
data = path.read_bytes()
header = data[:12].decode("ascii")
if header != "BLENDER-v400":
    raise SystemExit(f"Unexpected Blender header: {header}")
items = list(blocks(data))
types, fields = sdna(next(payload for code, _, _, payload in items if code == "DNA1"))
requested = {
    "Camera": ("type", "lens", "sensor_x", "sensor_y", "ortho_scale", "clip_start", "clip_end"),
    "Lamp": ("type", "energy", "r", "g", "b", "sun_angle"),
    "Scene": ("r.engine", "r.xsch", "r.ysch", "r.size", "r.sfra", "r.efra", "r.frs_sec"),
    "Object": ("loc", "rot", "scale", "size"),
    "FluidDomainSettings": ("type", "resolution_max", "maxres", "simulation_method", "cache_frame_start", "cache_frame_end", "cache_directory"),
    "FluidFlowSettings": ("type", "behavior", "source", "surface_distance"),
}
counts = Counter()
print(f"{header} {len(data)} bytes")
for code, index, _, payload in items:
    type_name = types[index]
    if code not in OBJECT_TYPES and type_name not in {"FluidDomainSettings", "FluidFlowSettings"}:
        continue
    counts[type_name] += 1
    name = ""
    try:
        name = field(payload, type_name, "id.name", fields)[2:]
    except KeyError:
        pass
    settings = {}
    for member in requested.get(type_name, ()):
        try:
            settings[member] = field(payload, type_name, member, fields)
        except KeyError:
            continue
    print(type_name, name, settings or "")
print(dict(counts))

