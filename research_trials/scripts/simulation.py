"""Run bounded Blender sweeps and produce independent liquid / opaque-nozzle ray diagnostics."""
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view
import numpy as np
import csv, hashlib, json, math, os, struct, time
from pathlib import Path

R=Path(bpy.data.filepath).parent.parent
conf=json.loads((R/'configs/simulation.json').read_text())
key=os.environ['TRIAL_CONFIGURATION']
suite=os.environ.get('TRIAL_SUITE','steady')
scene=bpy.context.scene
domain=scene.objects['Liquid Domain']
emitter=scene.objects['Cylinder.001']
nozzle=scene.objects['Cylinder']
camera=scene.camera
sun=scene.objects['Sun']
fluid=next(m.domain_settings for m in domain.modifiers if m.type=='FLUID')
original={'flip_ratio':fluid.flip_ratio,'resolution':fluid.resolution_max,'engine':scene.render.engine}
gel=domain.active_material
shader=next(n for n in gel.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
base_color=tuple(shader.inputs['Base Color'].default_value)
sun_base=sun.data.energy
sun_rotate=sun.rotation_euler.copy()
camera_matrix=camera.location.copy()
lens=camera.data.lens
for folder in ('synthetic','buffers'):
    (R/'simulation'/folder).mkdir(exist_ok=True)
scene.render.engine='CYCLES'
scene.cycles.device='CPU'
scene.cycles.samples=4
scene.cycles.seed=1393
scene.render.threads_mode='FIXED'
scene.render.threads=4
scene.render.image_settings.file_format='PNG'
scene.render.resolution_x=scene.render.resolution_y=conf['render_size']
scene.render.resolution_percentage=100
fluid.resolution_max=conf['resolution_max']
fluid.flip_ratio=conf['configurations'][key]
fluid.cache_type='MODULAR'
bpy.ops.object.select_all(action='DESELECT')
domain.select_set(True)
bpy.context.view_layer.objects.active=domain
manifest=R/'manifests'/f'sim_{key}_{suite}.jsonl'
status=R/'logs'/f'events_{key}_{suite}.jsonl'
if manifest.exists():
    raise SystemExit(f'Previous manifest exists: {manifest}')


def emit(path,data):
    with path.open('a') as out:
        out.write(json.dumps(data)+'\n')


def mesh(obj, graph):
    evaluated=obj.evaluated_get(graph)
    temp=evaluated.to_mesh()
    try:
        vertices=[evaluated.matrix_world @ v.co for v in temp.vertices]
        faces=[tuple(f.vertices) for f in temp.polygons]
        return vertices,faces
    finally:
        evaluated.to_mesh_clear()


def buffers(frame):
    graph=bpy.context.evaluated_depsgraph_get()
    vertices,faces=mesh(domain,graph)
    if len(vertices)<=len(domain.data.vertices) or not faces:
        return None
    h=hashlib.sha256()
    for v in vertices:
        h.update(struct.pack('<3f',*v))
    for f in faces:
        h.update(struct.pack('<'+'I'*(len(f)+1),len(f),*f))
    liquid=BVHTree.FromPolygons(vertices,faces)
    no=BVHTree.FromPolygons(*mesh(nozzle,graph))
    c=camera.evaluated_get(graph)
    world=c.matrix_world.copy()
    corners=camera.data.view_frame(scene=scene)
    x0,x1=min(v.x for v in corners),max(v.x for v in corners)
    y0,y1=min(v.y for v in corners),max(v.y for v in corners)
    N=conf['ray_grid']
    depth=np.zeros((N,N),np.float32)
    visible=np.zeros((N,N),np.uint8)
    for y in range(N):
        for x in range(N):
            direction=Vector((x0+(x1-x0)*(x+.5)/N,y1-(y1-y0)*(y+.5)/N,corners[0].z))
            direction=(world.to_3x3()@direction).normalized()
            hit,_,_,d=liquid.ray_cast(world.translation,direction)
            if hit is not None:
                depth[y,x]=d
                near,_,_,nd=no.ray_cast(world.translation,direction)
                visible[y,x]=near is None or d<nd
    return h.hexdigest(),depth,visible,len(vertices)


def stations(mask):
    # Screen four directions. Use the nearest robust span beyond a central nozzle footprint.
    n=mask.shape[0]
    choices=[]
    for direction in range(4):
        plane=np.rot90(mask,direction)
        windows=[]
        for a,b in [(5,13),(13,21),(21,28)]:
            widths=[]
            for col in plane[:,a:b].T:
                if col.any() and not col[0] and not col[-1] and np.count_nonzero(col[1:] & ~col[:-1])==1:
                    widths.append(int(col.sum()))
            windows.append(widths)
        choices.append((sum(map(len,windows)),direction,windows))
    _,direction,windows=max(choices)
    return direction,[float(np.median(w)) if len(w)>=5 else None for w in windows],[
        float(np.std(w)) if len(w)>=5 else None for w in windows]


def settings(style):
    shader.inputs['Base Color'].default_value=base_color
    sun.data.energy=sun_base
    sun.rotation_euler=sun_rotate
    camera.location=camera_matrix
    camera.data.lens=lens
    if style=='light':
        sun.data.energy=sun_base*1.65
        sun.rotation_euler.y+=.25
    if style=='color':
        shader.inputs['Base Color'].default_value=(.06,.46,.70,1.)
    if style=='held_palette':
        shader.inputs['Base Color'].default_value=(.45,.62,.06,1.)
        sun.data.energy=sun_base*.7
    if style=='camera':
        camera.location.x+=.8
        camera.data.lens=lens*1.10


def capture(bake,frame,transition,render,styles):
    scene.frame_set(frame)
    settings('base')
    bpy.context.view_layer.update()
    base=buffers(frame)
    if base is None:
        emit(status,dict(bake_id=bake,frame=frame,status='invalid_cage'))
        return
    geometry,depth,visible,vertices=base
    mask=depth>0
    if not mask.any():
        emit(status,dict(bake_id=bake,frame=frame,status='empty_projection'))
        return
    scale=float(emitter.scale.x)
    pattern='infill' if 315<frame<758 else 'line'
    direction,width,width_sd=stations(mask) if pattern=='line' else (None,[None]*3,[None]*3)
    border=np.count_nonzero(mask[1:]!=mask[:-1])+np.count_nonzero(mask[:,1:]!=mask[:,:-1])
    path_position=list(emitter.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.translation)
    frame_id=f'{bake}-f{frame:03}'
    common=dict(configuration=key,bake_id=bake,frame_id=frame,trajectory='source_path',
                geometry_id=geometry,nominal_class='under' if scale<2.5 else 'good' if scale<3.5 else 'over',
                emitter_scale=scale,transition_status=transition,pattern=pattern,projected_area=int(mask.sum()),
                visibility_proxy_area=int(visible.sum()),visibility_proxy_status='opaque nozzle surface, plate omitted',
                local_area=int(mask[30:50,30:50].sum()),local_coverage=float(mask[30:50,30:50].mean()),
                boundary_length_4connected=int(border),station_widths=width,station_width_sd=width_sd,
                width_eligible=any(x is not None for x in width),width_direction_quarter_turns=direction,
                path_position=path_position,mesh_vertices=vertices,
                partition='development' if key==conf['validation_configuration'] else 'train',
                validation_status='valid projected liquid mesh')
    if not render:
        emit(R/'manifests'/f'measure_{key}_{suite}.jsonl',common)
        return
    def save_buffer(name,data):
        p=R/'simulation/buffers'/f'{name}.npz'
        np.savez_compressed(p,depth=data[1],visible_proxy=data[2])
        return p.relative_to(R).as_posix()
    original_buffer=save_buffer(frame_id,base)
    for style in styles:
        settings(style)
        bpy.context.view_layer.update()
        data=base if style=='base' else buffers(frame)
        if data is None:
            continue
        identical_projection=np.array_equal(depth,data[1]) and np.array_equal(visible,data[2])
        geometry_equal=geometry==data[0]
        if not geometry_equal or (style!='camera' and not identical_projection):
            emit(status,dict(bake_id=bake,frame=frame,style=style,status='pair_integrity_failed'))
            continue
        image_id=f'{frame_id}-{style}'
        output=R/'simulation/synthetic'/f'{image_id}.png'
        scene.render.filepath=str(output)
        bpy.ops.render.render(write_still=True)
        if not output.exists() or not output.stat().st_size:
            emit(status,dict(bake_id=bake,frame=frame,style=style,status='render_missing'))
            continue
        row=dict(common,image_id=image_id,appearance_id=style,camera_id='shifted' if style=='camera' else 'base',
                 projected_geometry_matches_base=identical_projection,world_geometry_matches_base=geometry_equal,
                 buffer_path=original_buffer if identical_projection else save_buffer(image_id,data),
                 camera_projected_area=int((data[1]>0).sum()),image_path=output.relative_to(R).as_posix())
        emit(manifest,row)
    settings('base')


def run(name, end, scales, anchor=None):
    bake=f'{key}-{name}'
    cache=R/'simulation'/f'cache_{bake}'
    if cache.exists() and any(p.is_file() for p in cache.rglob('*')):
        raise ValueError(f'Nonempty cache {cache}')
    cache.mkdir(exist_ok=True)
    fluid.cache_directory=str(cache)
    fluid.cache_frame_start=1
    fluid.cache_frame_end=end
    scene.frame_end=end
    emitter.animation_data_clear()
    if anchor:
        for frame,value in [(1,scales[0]),(anchor-1,scales[0]),(anchor,scales[1]),(end,scales[1])]:
            emitter.scale=(value,value,.933)
            emitter.keyframe_insert(data_path='scale',frame=frame)
    else:
        emitter.scale=(scales[0],scales[0],.933)
    scene.frame_set(1)
    start=time.perf_counter()
    a=bpy.ops.fluid.bake_data()
    b=bpy.ops.fluid.bake_mesh()
    emit(status,dict(bake_id=bake,scales=scales,anchor=anchor,configuration=key,flip_ratio=fluid.flip_ratio,
                     seconds=time.perf_counter()-start,data=list(a),mesh=list(b),initial=original,
                     cache_bytes=sum(p.stat().st_size for p in cache.rglob('*') if p.is_file())))
    if 'FINISHED' in a and 'FINISHED' in b:
        if anchor:
            for offset in (-4,-1,0,1,4,8,16,24):
                frame=anchor+offset
                do_render=offset in (-4,1,8,24)
                capture(bake,frame,'pre_step' if offset<0 else 'post_step',do_render,
                        ['base','color','held_palette' if key=='C' else 'light'])
        else:
            target=[f for f in conf['line_frames']+conf['infill_frames'] if f<=end]
            for frame in target:
                styles=['base','color','held_palette' if key=='C' else 'light']
                if frame in (96,365):
                    styles=styles+['camera']
                capture(bake,frame,'steady',True,['base'] if suite.startswith('visibility') else styles)
                if suite.startswith('visibility'):
                    scene.frame_set(frame)
                    if buffers(frame) is None:
                        continue
                    scene.view_layers[0].use_pass_cryptomatte_object=True
                    scene.view_layers[0].pass_cryptomatte_depth=6
                    scene.render.image_settings.media_type='MULTI_LAYER_IMAGE'
                    scene.render.image_settings.file_format='OPEN_EXR_MULTILAYER'
                    scene.render.image_settings.color_depth='32'
                    output=R/'simulation'/'buffers'/f'{bake}-f{frame:03}-crypto.exr'
                    scene.render.filepath=str(output)
                    bpy.ops.render.render(write_still=True)
                    emit(status,dict(bake_id=bake,frame=frame,status='visibility_pass',path=output.relative_to(R).as_posix()))
                    scene.render.image_settings.media_type='IMAGE'
                    scene.render.image_settings.file_format='PNG'
                    scene.render.image_settings.color_depth='8'
                    scene.view_layers[0].use_pass_cryptomatte_object=False
                    world_shaders=[node for node in scene.world.node_tree.nodes if node.type=='BACKGROUND'] if scene.world.node_tree else []
                    if world_shaders:
                        socket=world_shaders[0].inputs['Color']
                        old=tuple(socket.default_value)
                        baseline_buffers=buffers(frame)
                        socket.default_value=(.22,.08,.35,1.)
                        changed=buffers(frame)
                        output=R/'simulation'/'synthetic'/f'{bake}-f{frame:03}-world-shader.png'
                        scene.render.filepath=str(output)
                        bpy.ops.render.render(write_still=True)
                        socket.default_value=old
                        emit(status,dict(bake_id=bake,frame=frame,status='world_shader',path=output.relative_to(R).as_posix(),
                                         geometry_equal=baseline_buffers[0]==changed[0],
                                         buffers_equal=all(np.array_equal(x,y) for x,y in zip(baseline_buffers[1:3],changed[1:3]))))
            if scales[0] in (2,3,4):
                for anchor in conf['transition_frames']:
                    for offset in (-4,-1,0,1,4,8,16,24):
                        capture(bake,anchor+offset,'steady_control',False,[])
    bpy.ops.fluid.free_mesh()
    bpy.ops.fluid.free_data()


if suite.startswith('visibility'):
    run(suite,365,[3.0])
elif suite=='steady':
    for scale in conf['scales']:
        run(f'fixed-{scale:g}',conf['bake_end'],[scale])
else:
    for anchor in conf['transition_frames']:
        for low,high in conf['transition_pairs']:
            run(f'step-{low:g}-{high:g}-at-{anchor}',anchor+24,[low,high],anchor)
