"""Measure actual Cycles Cryptomatte liquid entries, and compare ray-based diagnostics."""
import csv,json
from pathlib import Path
import OpenEXR
import numpy as np
from PIL import Image,ImageDraw

R=Path(__file__).resolve().parents[1]
records=[json.loads(line) for line in (R/'manifests/sim_A_visibilityv3.jsonl').read_text().splitlines()]
events=[json.loads(line) for line in (R/'logs/events_A_visibilityv3.jsonl').read_text().splitlines()]
results=[]
tiles=[]
for row in records:
    if row['appearance_id']!='base':
        continue
    frame=row['frame_id']
    event=next((r for r in events if r.get('frame')==frame and r.get('status')=='visibility_pass'),None)
    if event is None:
        continue
    exr=OpenEXR.File(str(R/event['path']),separate_channels=True)
    header=exr.header()
    channels=exr.channels()
    manifest=json.loads(next(v for k,v in header.items() if k.startswith('cryptomatte/') and k.endswith('/manifest')))
    liquid=manifest['Liquid Domain']
    raw=int(liquid,16)
    if (raw>>23)&255 in (0,255):
        raw ^= 1<<23
    layer=next(v for k,v in header.items() if k.startswith('cryptomatte/') and k.endswith('/name'))
    coverage=np.zeros_like(channels[layer+'00.r'].pixels)
    for i in range(3):
        base=f'{layer}{i:02}.'
        for ident,total in [('r','g'),('b','a')]:
            ids=channels[base+ident].pixels.view(np.uint32)
            coverage += np.where(ids==raw,channels[base+total].pixels,0)
    visible=coverage>.5
    with np.load(R/row['buffer_path']) as f:
        projected=np.asarray(Image.fromarray(np.uint8(f['depth']>0)).resize((128,128),Image.Resampling.NEAREST))>0
        proxy=np.asarray(Image.fromarray(f['visible_proxy']).resize((128,128),Image.Resampling.NEAREST))>0
    def iou(a,b):
        return float((a&b).sum()/max(1,(a|b).sum()))
    record=dict(frame=frame,pattern=row['pattern'],opaque_liquid_proxy_pixels=int(proxy.sum()),
                liquid_projection_pixels=int(projected.sum()),cryptomatte_liquid_pixels_gt_half=int(visible.sum()),
                cryptomatte_max_coverage=float(coverage.max()),cryptomatte_nonzero_pixels=int((coverage>0).sum()),
                solid_nozzle_proxy_vs_projected_iou=iou(proxy,projected),
                cryptomatte_vs_projected_iou=iou(visible,projected),
                cryptomatte_vs_nozzle_proxy_iou=iou(visible,proxy))
    rgb=np.asarray(Image.open(R/row['image_path']).convert('RGB'))
    world=next((r for r in events if r.get('frame')==frame and r.get('status')=='world_shader'),None)
    if world:
        world_rgb=np.asarray(Image.open(R/world['path']).convert('RGB'))
        record.update(world_shader_rgb_mae=float(np.abs(rgb.astype(float)-world_rgb).mean()),
                      world_shader_same_geometry=world['geometry_equal'],world_shader_same_buffers=world['buffers_equal'])
    results.append(record)
    if frame in (72,96,335,365):
        tiles.extend([(Image.fromarray(rgb),f'RGB | frame {frame}'),(Image.fromarray(np.uint8(projected)*255),'Liquid projection'),
                      (Image.fromarray(np.uint8(proxy)*255),'Opaque nozzle proxy'),
                      (Image.fromarray(np.uint8(np.clip(coverage,0,1)*255)),'Cryptomatte object')])
(R/'results/visibility_comparison.json').write_text(json.dumps(results,indent=2))
canvas=Image.new('RGB',(4*154,((len(tiles)+3)//4)*156),'white')
draw=ImageDraw.Draw(canvas)
for i,(im,title) in enumerate(tiles):
    x,y=(i%4)*154,(i//4)*156
    canvas.paste(im.resize((128,128)),(x,y))
    draw.text((x,y+129),title,fill='black')
canvas.save(R/'figures/visibility_comparison.jpg')
print(json.dumps(results,indent=2))
