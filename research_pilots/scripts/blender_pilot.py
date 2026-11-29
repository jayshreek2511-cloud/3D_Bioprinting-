"""Small deterministic experiment on a copy of the authors' Blender scene."""
import bpy
import os
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import hashlib
import json
from pathlib import Path
import random
import struct
import time

ROOT = Path(bpy.data.filepath).parent.parent
mode = os.environ.get("PILOT_RUN", "smoke")
extended = mode != "smoke"
prefix = mode + "_" if extended else ""
SIM = ROOT / "simulation"
RENDERS = ROOT / "figures" / "renders"
RENDERS.mkdir(exist_ok=True)
scene = bpy.context.scene
emitter = scene.objects["Cylinder.001"]
domain = scene.objects["Liquid Domain"]
fluid = next(mod.domain_settings for mod in domain.modifiers if mod.type == "FLUID")
sun = scene.objects["Sun"]
camera = scene.camera
seed = 13939763
source_sha = hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()


def save(name, value):
    path = ROOT / "manifests" / (prefix + name + ".json")
    path.write_text(json.dumps(value, indent=2))


def label(scale):
    return "under" if scale < 2.5 else "good" if scale < 3.5 else "over"


def object_settings(obj):
    return dict(location=list(obj.location), rotation=list(obj.rotation_euler),
                scale=list(obj.scale), dimensions=list(obj.dimensions),
                constraints=[{"type": c.type, "name": c.name,
                              "target": c.target.name if getattr(c, "target", None) else None}
                             for c in obj.constraints],
                materials=[slot.material.name for slot in obj.material_slots if slot.material])


def evaluated_geometry(obj):
    graph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    try:
        digest = hashlib.sha256()
        for vertex in mesh.vertices:
            digest.update(struct.pack("<3f", *(evaluated.matrix_world @ vertex.co)))
        for face in mesh.polygons:
            indices = tuple(face.vertices)
            digest.update(struct.pack("<" + "I" * (len(indices) + 1), len(indices), *indices))
        return dict(geometry_sha256=digest.hexdigest(), vertices=len(mesh.vertices), faces=len(mesh.polygons))
    finally:
        evaluated.to_mesh_clear()


def material_buffers(name, geometry):
    if geometry["vertices"] <= len(domain.data.vertices):
        return {"mask_available": False, "depth_available": False,
                "exclusion": "domain cage fallback or empty liquid mesh"}
    graph = bpy.context.evaluated_depsgraph_get()
    obj = domain.evaluated_get(graph)
    mesh = obj.to_mesh()
    try:
        bvh = BVHTree.FromPolygons([obj.matrix_world @ v.co for v in mesh.vertices],
                                    [tuple(f.vertices) for f in mesh.polygons])
    finally:
        obj.to_mesh_clear()
    camera_eval = camera.evaluated_get(graph)
    world = camera_eval.matrix_world
    corners = camera.data.view_frame(scene=scene)
    left, right = min(v.x for v in corners), max(v.x for v in corners)
    bottom, top = min(v.y for v in corners), max(v.y for v in corners)
    size = 112
    depths = np.zeros((size, size), dtype=np.float32)
    for y in range(size):
        for x in range(size):
            direction = Vector((left + (right-left)*(x+.5)/size,
                                top +(bottom-top)*(y+.5)/size, corners[0].z))
            hit, _, _, distance = bvh.ray_cast(world.translation, (world.to_3x3() @ direction).normalized())
            if hit is not None:
                depths[y, x] = distance
    mask = np.uint8(depths > 0) * 255
    folder = ROOT / "figures" / "buffers"
    folder.mkdir(exist_ok=True)
    np.save(folder / (name + "-depth.npy"), depths)
    mask_path = folder / (name + "-mask.pgm")
    mask_path.write_bytes(f"P5\n{size} {size}\n255\n".encode() + mask.tobytes())
    return dict(mask_available=True, depth_available=True, mask_path=mask_path.relative_to(ROOT).as_posix(),
                depth_path=(folder / (name + "-depth.npy")).relative_to(ROOT).as_posix(),
                mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                depth_sha256=hashlib.sha256(depths.tobytes()).hexdigest(), projected_material_pixels=int((mask>0).sum()))

def record_render(name, bake_id, frame, intervention):
    before = time.perf_counter()
    scene.frame_set(frame)
    name = prefix + name
    scene.render.filepath = str(RENDERS / f"{name}.png")
    geometry = evaluated_geometry(domain)
    bpy.ops.render.render(write_still=True)
    output = Path(scene.render.filepath)
    if not output.is_file() or not output.stat().st_size:
        raise RuntimeError(f"No render saved at {output}")
    row = dict(image_id=name, scene_id=source_sha[:16], bake_id=bake_id, frame_id=frame, seed=seed,
               emitter_scale=emitter.scale.x, nominal_class=label(emitter.scale.x),
               output_image_path=output.relative_to(ROOT).as_posix(), intervention=intervention,
               appearance_id=intervention if intervention.startswith(("light", "material")) else "original",
               camera_id=intervention if intervention.startswith("camera") else "original",
               camera_matrix=[list(r) for r in camera.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world],
               focal_length=camera.data.lens, light_energy=sun.data.energy, light_rotation=list(sun.rotation_euler),
               trajectory="source scene constraints and animation", material_parameters=materials,
               seconds=time.perf_counter() - before, depth_available=False, mask_available=False,
               validation_status="render saved; evaluated world mesh fingerprint recorded", **geometry)
    row["geometry_id"] = geometry["geometry_sha256"][:16]
    if extended:
        row.update(material_buffers(name, geometry))
    rendered.append(row)
    save("renders", rendered)
    return row


materials = {}
for material in bpy.data.materials:
    bsdf = [node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"] if material.use_nodes else []
    materials[material.name] = [
        {key: list(node.inputs[key].default_value) if key == "Base Color" else node.inputs[key].default_value
         for key in ("Base Color", "Roughness", "Metallic") if key in node.inputs} for node in bsdf]
save("scene_inspection", dict(blender=bpy.app.version_string, source_sha256=source_sha,
     engine=scene.render.engine, image_format=scene.render.image_settings.file_format,
     resolution=[scene.render.resolution_x, scene.render.resolution_y], scene_frames=[scene.frame_start, scene.frame_end],
     objects={obj.name: object_settings(obj) for obj in scene.objects}, materials=materials,
     camera=dict(lens=camera.data.lens, sensor_width=camera.data.sensor_width, type=camera.data.type),
     sun=dict(type=sun.data.type, energy=sun.data.energy),
     fluid=dict(cache_directory=fluid.cache_directory, cache_type=fluid.cache_type, use_mesh=fluid.use_mesh,
                domain_type=fluid.domain_type, resolution_max=fluid.resolution_max,
                simulation_method=fluid.simulation_method),
     flow=dict(flow_source=next(m.flow_settings.flow_source for m in emitter.modifiers if m.type=="FLUID"))))
rng = random.Random(seed)
keyframes = []
for index in range(10):
    value = rng.randint(1, 7)
    emitter.scale = (value, value, .933)
    emitter.keyframe_insert(data_path="scale", frame=index * 100)
    keyframes.append([index * 100, value])
alignment = []
scene.frame_set(1)
for frame in range(1, 1001):
    before = emitter.scale.x
    scene.frame_set(frame)
    after = emitter.scale.x
    alignment.append(dict(frame=frame, before=before, after=after, original_label=label(before), aligned_label=label(after)))
save("frame_alignment", dict(seed=seed, keyframes=keyframes, frames=alignment,
     disagreements=sum(r["original_label"] != r["aligned_label"] for r in alignment)))

# Keep the authors' path and constraints. Small scale-controlled modular bakes.
rendered = []
bakes = []
scene.render.image_settings.file_format = "PNG"
scene.render.resolution_percentage = 100 if extended else 30
scene.frame_end = 405 if mode == "infill" else (96 if extended else 24)
scene.render.engine = "BLENDER_EEVEE" if mode == "eevee" else "CYCLES"
scene.cycles.samples = 8
scene.cycles.device = "CPU"
scene.render.threads_mode = "FIXED"
scene.render.threads = 6
emitter.animation_data_clear()
bpy.ops.object.select_all(action="DESELECT")
domain.select_set(True)
bpy.context.view_layer.objects.active = domain
fluid.resolution_max = 50 if extended else 32
fluid.cache_type = "MODULAR"
for value in ([3.0] if mode in ("eevee", "transition", "infill") else [2.0, 4.0] if mode == "controls" else [3.0, 2.0, 4.0]):
    treatment = "step-2-to-4" if mode == "transition" else f"scale-{value:g}"
    bake_id = prefix + f"{treatment}-f01-f{scene.frame_end}-r{fluid.resolution_max}"
    cache = SIM / bake_id
    if cache.exists() and any(p.is_file() for p in cache.rglob("*")):
        raise RuntimeError(f"Cache already exists. Move it aside before rerunning: {cache}")
    cache.mkdir(exist_ok=True)
    fluid.cache_directory = str(cache)
    fluid.cache_frame_start = 1
    fluid.cache_frame_end = scene.frame_end
    emitter.scale = (value, value, .933)
    if mode == "transition":
        for frame, scale in [(1,2.0),(47,2.0),(48,4.0),(96,4.0)]:
            emitter.scale = (scale, scale, .933)
            emitter.keyframe_insert(data_path="scale", frame=frame)
    scene.frame_set(1)
    start = time.perf_counter()
    data = bpy.ops.fluid.bake_data()
    mesh = bpy.ops.fluid.bake_mesh()
    bakes.append(dict(bake_id=bake_id, emitter_scale=None if mode=="transition" else value, data=list(data), mesh=list(mesh),
                      seconds=time.perf_counter() - start, bytes=sum(p.stat().st_size for p in cache.rglob("*") if p.is_file())))
    save("bakes", bakes)
    if not (cache / "mesh").is_dir() or not any((cache / "mesh").iterdir()):
        raise RuntimeError("Bake produced no liquid mesh cache")
    reference = record_render(bake_id.removeprefix(prefix), bake_id, scene.frame_end, "geometry_scale")
    if mode == "transition":
        for frame in (40, 46, 47, 48, 49, 52, 56, 64, 80):
            record_render(f"f{frame}", bake_id, frame, "emitter_step")
    if mode == "controls":
        for frame in (40, 47, 48, 49, 52, 56, 64, 80):
            record_render(f"scale-{value:g}-f{frame}", bake_id, frame, "constant_control")
    if mode == "infill":
        for frame in (330, 365):
            record_render(f"f{frame}", bake_id, frame, "infill_coverage")
    if value == 3 and mode not in ("transition", "eevee", "infill"):
        for frame in ((24, 48, 72) if extended else (8, 16)):
            record_render(f"reference-f{frame}", bake_id, frame, "geometry_time")
        energy = sun.data.energy
        sun.data.energy *= 2
        light = record_render("light-intensity", bake_id, scene.frame_end, "light_intensity")
        sun.data.energy = energy
        original_rotation = sun.rotation_euler.copy()
        sun.rotation_euler.y += .35
        direction = record_render("light-direction", bake_id, scene.frame_end, "light_direction")
        sun.rotation_euler = original_rotation
        focal = camera.data.lens
        camera.data.lens *= 1.12
        record_render("camera-focal", bake_id, scene.frame_end, "camera_magnification")
        camera.data.lens = focal
        if extended:
            original_shift = camera.data.shift_x
            camera.data.shift_x += .035
            record_render("camera-shift", bake_id, scene.frame_end, "camera_shift")
            camera.data.shift_x = original_shift
            original_location = camera.location.copy()
            camera.location.x += 1.0
            record_render("camera-position", bake_id, scene.frame_end, "camera_position")
            camera.location = original_location
            original_rotation = camera.rotation_euler.copy()
            camera.rotation_euler.y += .025
            record_render("camera-angle", bake_id, scene.frame_end, "camera_angle")
            camera.rotation_euler = original_rotation
            gel = domain.active_material
            if gel and gel.use_nodes:
                shader = next((node for node in gel.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
                if shader:
                    base = shader.inputs["Base Color"]
                    old = tuple(base.default_value)
                    base.default_value = (.03, .48, .8, 1)
                    record_render("material-color", bake_id, scene.frame_end, "material_color")
                    base.default_value = old
                    rough = shader.inputs["Roughness"]
                    old_roughness = rough.default_value
                    rough.default_value = .75 if old_roughness < .5 else .12
                    record_render("material-roughness", bake_id, scene.frame_end, "material_roughness")
                    rough.default_value = old_roughness
        save("appearance_geometry_validation", {r["image_id"]: r["geometry_sha256"] == reference["geometry_sha256"]
             for r in (light, direction)})
    bpy.ops.fluid.free_mesh()
    bpy.ops.fluid.free_data()
