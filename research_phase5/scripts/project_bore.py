"""Evaluate the source bore ring directly in Blender's camera coordinates."""
import bpy,json,os,math,statistics
from bpy_extras.object_utils import world_to_camera_view
from pathlib import Path
s=bpy.context.scene
n=s.objects['Cylinder']
c=s.camera
s.frame_set(96)
ring=[v.co.copy() for v in n.data.vertices if abs(v.co.z+1.033)<.002 and abs(math.hypot(v.co.x,v.co.y)-.607)<.002]
assert len(ring)==32
original=c.data.lens
out={}
for k,factor in [('base',1.),('zoom',1.15),('phase3_camera',1.1)]:
    c.data.lens=original*factor
    bpy.context.view_layer.update()
    g=bpy.context.evaluated_depsgraph_get()
    m=n.evaluated_get(g).matrix_world
    cam=c.evaluated_get(g)
    p=[world_to_camera_view(s,cam,m@v) for v in ring]
    dx=(max(v.x for v in p)-min(v.x for v in p))*80
    dy=(max(v.y for v in p)-min(v.y for v in p))*80
    out[k]=dict(focal_length=c.data.lens,diameter_x_grid_px=dx,diameter_y_grid_px=dy,
               bore_grid_px=(dx*dy)**.5,front_ring_vertices=len(ring))
p=Path(bpy.data.filepath).parent.parent/'manifests/bore_projection.json'
p.write_text(json.dumps(out,indent=2))
print(json.dumps(out))
