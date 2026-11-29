"""Summarize evaluated liquid buffers and render controlled and official comparison panels."""
import csv
import json
from pathlib import Path

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT.parent / "research_audit"
M = ROOT / "manifests"


def read(name):
    return json.loads((M / (name + ".json")).read_text())


def rgb(row):
    with Image.open(ROOT / row["output_image_path"]) as image:
        return np.asarray(image.convert("RGB"))


def mask(row):
    with Image.open(ROOT / row["mask_path"]) as image:
        return np.asarray(image) > 0


def width_stations(region):
    # Source trajectory at these frames is approximately horizontal on the left.
    # Suppress detached droplets and clipping for this explicit cross-section-only proxy.
    runs = []
    for x in range(6, 29):
        col = region[:, x]
        if col[0] or col[-1] or not col.any():
            continue
        starts = np.count_nonzero(col[1:] & ~col[:-1])
        if starts == 1:
            runs.append(int(col.sum()))
    return (float(np.median(runs)), float(np.std(runs))) if len(runs) >= 18 else (None, None)


def montage(items, name, cols=4):
    canvas = Image.new("RGB", (cols * 182, ((len(items)+cols-1)//cols)*196), "white")
    draw = ImageDraw.Draw(canvas)
    for i,(im,title) in enumerate(items):
        tile = Image.fromarray(im) if isinstance(im,np.ndarray) else im.copy()
        tile.thumbnail((174,164))
        x,y = (i%cols)*182,(i//cols)*196
        canvas.paste(tile,(x,y))
        draw.multiline_text((x,y+166),title,fill="black")
    canvas.save(ROOT / "figures" / name)


render_sets = {name:read(name + "renders") for name in ("", "extended_", "eevee_", "transition_", "controls_", "infill_")
               if (M / (name+"renders.json")).exists()}
extended = render_sets["extended_"]
ref = extended[0]
reference = rgb(ref)
# Pixel-space blur keeps the source geometry and camera metadata fixed.
blur_path = ROOT / "figures/renders/extended_sensor_blur.png"
Image.fromarray(reference).filter(ImageFilter.GaussianBlur(3)).save(blur_path)
blur = dict(ref, image_id="extended_sensor_blur", intervention="sensor_blur",
            appearance_id="sensor_blur",output_image_path=blur_path.relative_to(ROOT).as_posix(),
            validation_status="pixel-space blur derived from fixed RGB reference; shared source buffers")
# A background-only compositing proxy uses the neutral source pixels outside
# the opaque/chromatic scene features. It is recorded as compositing, not a relight.
background = reference.copy()
neutral = (np.ptp(reference.astype(np.int16),axis=2) <= 6) & (reference.mean(axis=2)>140)
background[neutral] = np.clip(background[neutral].astype(int) + np.array([-17,1,12]),0,255)
bg_path = ROOT / "figures/renders/extended_background_composite.png"
Image.fromarray(background).save(bg_path)
bg = dict(ref, image_id="extended_background_composite", intervention="background_composite",
          appearance_id="background_composite",output_image_path=bg_path.relative_to(ROOT).as_posix(),
          validation_status="neutral background pixel composite; shared source buffers")
results = []
for row in [r for group in render_sets.values() for r in group] + [blur,bg]:
    record = dict(row)
    if row.get("mask_available"):
        region = mask(row)
        record["mask_coverage_percent"] = round(100 * region.mean(), 4)
        count, _, stats, _ = cv.connectedComponentsWithStats(np.uint8(region))
        widths = (None, None) if row["image_id"].startswith("infill_") else width_stations(region)
        record["width_median_mask_px"], record["width_sd_mask_px"] = widths
        contours, hierarchy = cv.findContours(np.uint8(region), cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
        record["enclosed_holes"] = 0 if hierarchy is None else int((hierarchy[0,:,3] >= 0).sum())
        record["outline_length_mask_px"] = float(sum(cv.arcLength(c,True) for c in contours))
        record["central_64x64_coverage_percent"] = float(100*region[24:88,24:88].mean())
        record["components"] = count - 1
        record["largest_component_share"] = float(stats[1:, 4].max()/region.sum()) if region.any() else None
    if row["image_id"].startswith("extended_"):
        original = rgb(row)
        record["rgb_mean_absolute_change_vs_scale3_frame96"] = round(float(np.abs(original.astype(float)-reference).mean()), 4)
        record["same_world_mesh_as_reference"] = row["geometry_sha256"] == ref["geometry_sha256"]
        record["same_mask_and_depth_as_reference"] = (row.get("mask_sha256")==ref["mask_sha256"] and
                                                      row.get("depth_sha256")==ref["depth_sha256"])
        magenta = ((original[:,:,0].astype(float)-original[:,:,1]>25) &
                   (original[:,:,2].astype(float)-original[:,:,1]>20) & (original[:,:,0]>original[:,:,2]))
        yy,xx = np.nonzero(magenta)
        record["nozzle_ring_color_centroid_estimate_px"] = [round(float(xx.mean()),1),round(float(yy.mean()),1)] if len(xx) else None
    if record["intervention"] == "material_color":
        record["configured_shader_change"] = {"base_color_linear_rgba":[.03,.48,.8,1]}
    if record["intervention"] == "material_roughness":
        record["configured_shader_change"] = {"roughness_rule":"0.75 when baseline <0.5, otherwise 0.12"}
    camera_deltas = {"camera_magnification":{"focal_multiplier":1.12},"camera_shift":{"shift_x_delta":.035},
                     "camera_position":{"authored_location_x_delta":1.0},"camera_angle":{"authored_rotation_y_delta_radians":.025}}
    if record["intervention"] in camera_deltas:
        record["configured_camera_change"] = camera_deltas[record["intervention"]]
    if record["vertices"] <= 8:
        record["validation_status"] = "excluded: domain cage fallback"
    results.append(record)
(M/"paired_data.json").write_text(json.dumps(results,indent=2))
changes = [r for r in results if r["image_id"].startswith("extended_") and
           r["intervention"].startswith(("material","light","camera","sensor","background"))]
montage([(rgb(ref),"Fixed reference")] + [(rgb(r),r["intervention"].replace("_"," ")) for r in changes],
        "controlled_comparisons.jpg")
geometry = [r for r in results if r["image_id"].startswith("extended_scale-")]
montage([(im, title) for r in sorted(geometry,key=lambda r:r["emitter_scale"])
         for im,title in [(rgb(r),f"Scale {r['emitter_scale']:g}"),
                          (np.uint8(mask(r))*255, f"Mask | {r['projected_material_pixels']} pixels")]],"geometry_masks.jpg", cols=6)
archive_examples = []
with (AUDIT/"manifests/stratified_sample.csv").open() as stream:
    for row in csv.DictReader(stream):
        if row["domain"]=="synthetic" and row["pattern"]=="line" and len(archive_examples)<3:
            with Image.open(AUDIT/"raw_data/extracted"/row["relative_path"]) as im:
                archive_examples.append((im.copy(),f"Official line {row['image_id'][:8]}"))
eevee = render_sets.get("eevee_",[])
render_comparison = []
for row in ([eevee[0]] if eevee else [ref]):
    im = Image.fromarray(rgb(row))
    render_comparison.append((im,"Pilot raw render"))
    render_comparison.append((im.crop((100,100,600,600)).resize((224,224)), "Pilot central crop"))
montage(render_comparison+archive_examples,"official_comparison.jpg", cols=5)
temporal = sorted([r for r in results if r["image_id"].startswith("transition_")],key=lambda r:r["frame_id"])
if temporal:
    fields=["frame_id","emitter_scale","nominal_class","projected_material_pixels","width_median_mask_px",
            "width_sd_mask_px","components","largest_component_share"]
    with (M/"transition_measurements.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(temporal)
    fig, axes=plt.subplots(3,1,figsize=(8,7),sharex=True,layout="constrained")
    for axis, key, ylabel in zip(axes,["emitter_scale","projected_material_pixels","width_median_mask_px"],
                                ["Emitter scale","Projected area (mask px²)","Station width (mask px)"]):
        axis.plot([r["frame_id"] for r in temporal],[r.get(key) for r in temporal],".-")
        if key != "emitter_scale":
            for level in (2.0,4.0):
                constant = sorted([r for r in results if r["image_id"].startswith("controls_")
                                   and r["emitter_scale"]==level],key=lambda r:r["frame_id"])
                if constant:
                    axis.plot([r["frame_id"] for r in constant],[r.get(key) for r in constant],
                              "--", label=f"Fixed {level:g}")
            axis.legend(loc="upper left")
        axis.axvline(48,color="grey",linestyle=":")
        axis.set_ylabel(ylabel)
    axes[-1].set_xlabel("Frame number")
    fig.savefig(ROOT/"figures/transition_response.png",dpi=130)
    montage([(rgb(r),f"Frame {r['frame_id']} | scale {r['emitter_scale']:g}") for r in temporal],
            "transition_contact_sheet.jpg")
print("Geometry settings:",[(r["emitter_scale"],r["projected_material_pixels"],r["width_median_mask_px"]) for r in geometry])
print("Interventions:",[(r["intervention"],r["rgb_mean_absolute_change_vs_scale3_frame96"],
                        r["same_mask_and_depth_as_reference"],r["nozzle_ring_color_centroid_estimate_px"]) for r in changes])
print("Transition:",[(r["frame_id"],r["emitter_scale"],r.get("projected_material_pixels"),
                      r.get("width_median_mask_px")) for r in temporal])

controls = [r for r in results if r["image_id"].startswith("controls_")]
print("Constant controls:",[(r["frame_id"],r["emitter_scale"],r.get("projected_material_pixels"),
                            r.get("width_median_mask_px")) for r in controls])
infill = sorted([r for r in results if r["image_id"].startswith("infill_")],key=lambda r:r["frame_id"])
if infill:
    montage([(i,title) for r in infill for i,title in [(rgb(r),f"Frame {r['frame_id']}"),
             (np.uint8(mask(r))*255,f"Mask | {r['mask_coverage_percent']:.1f}%")]],"infill_examples.jpg",cols=6)
    print("Infill:",[(r["frame_id"],r["mask_coverage_percent"],r["central_64x64_coverage_percent"],
                     r["enclosed_holes"],r["outline_length_mask_px"]) for r in infill])
