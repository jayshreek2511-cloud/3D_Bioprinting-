"""Author new Blender paths and reuse Phase 3 ray/mesh checks on the isolated scene copy."""
import math,os
from pathlib import Path
R=Path(__file__).resolve().parents[1]
family=os.environ['PHASE4_PATH']
mode=os.environ.get('PHASE4_MODE','smoke')
smoke=mode=='smoke'
source=(R.parent/'research_trials/scripts/simulation.py').read_text(encoding='utf-8')
# Reuse the published project helper code before its execution dispatch.
lo=source.index('def emit(')
hi=source.index('def run(')
import bpy,hashlib,json,struct,time
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view
import numpy as np
conf={'ray_grid':80}
key='P4'
scene=bpy.context.scene
domain=scene.objects['Liquid Domain']
emitter=scene.objects['Cylinder.001']
nozzle=scene.objects['Cylinder']
camera=scene.camera
sun=scene.objects['Sun']
fluid=next(m.domain_settings for m in domain.modifiers if m.type=='FLUID')
gel=domain.active_material
shader=next(n for n in gel.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
base_color=tuple(shader.inputs['Base Color'].default_value)
sun_base=sun.data.energy
sun_rotate=sun.rotation_euler.copy()
camera_matrix=camera.location.copy()
lens=camera.data.lens
exec(compile(source[lo:hi], 'phase3_simulation_helpers', 'exec'),globals())
scene.render.engine='CYCLES'
scene.cycles.device='CPU'
scene.cycles.samples=4
scene.cycles.seed=1109
scene.render.threads_mode='FIXED'
scene.render.threads=4
scene.render.image_settings.file_format='PNG'
scene.render.resolution_x=scene.render.resolution_y=128
scene.render.resolution_percentage=100
fluid.resolution_max=50
fluid.flip_ratio=.97
fluid.cache_type='MODULAR'
bpy.ops.object.select_all(action='DESELECT')
domain.select_set(True)
bpy.context.view_layer.objects.active=domain
for folder in ('renders','buffers'):
    (R/'simulation'/folder).mkdir(exist_ok=True)
status=R/'logs'/f'path_{family}_{mode}.jsonl'
manifest=R/'manifests'/f'path_{family}_{mode}.jsonl'
if manifest.exists():
    raise RuntimeError(f'Refusing to overwrite {manifest}')
if family=='straight':
    points=[(-12,-40,0),(18,39,0)]
elif family=='arc':
    points=[(28*math.cos(t),42*math.sin(t),0) for t in np.linspace(-2.7,.15,28)]
elif family.startswith('parallel'):
    spacing=10 if family=='parallel_tight' else 18
    points=[(-29,-spacing,0),(29,-spacing,0),(29,0,0),(-29,0,0),(-29,spacing,0),(29,spacing,0)]
    if family=='parallel_wide':
        points=[(x*.70-y*.70,x*.70+y*.70,z) for x,y,z in points]
else:
    raise ValueError(family)
shape=bpy.data.curves.new(f'Phase4-{family}','CURVE')
shape.dimensions='3D'
shape.use_path=True
line=shape.splines.new('POLY')
line.points.add(len(points)-1)
for p,(x,y,z) in zip(line.points,points):
    p.co=(x,y,z,1)
route=bpy.data.objects.new(shape.name,shape)
scene.collection.objects.link(route)
constraint=next(c for c in nozzle.constraints if c.type=='FOLLOW_PATH')
constraint.target=route
constraint.use_fixed_location=True
constraint.use_curve_follow=False
length=sum(math.dist(a,b) for a,b in zip(points,points[1:]))
end=math.ceil(length/.76)
for f,v in [(1,0.),(end,1.)]:
    constraint.offset_factor=v
    constraint.keyframe_insert(data_path='offset_factor',frame=f)
action=nozzle.animation_data.action
for layer in action.layers:
    for strip in layer.strips:
        for bag in strip.channelbags:
            for curve in bag.fcurves:
                if curve.data_path.endswith('offset_factor'):
                    for k in curve.keyframe_points:
                        k.interpolation='LINEAR'
is_infill=family.startswith('parallel')
# Inspect the second and third parallel passes, avoiding the turn.
steady=[int(end*x) for x in ((.47,.54,.62,.79,.87,.94) if is_infill else (.30,.43,.56,.69,.80,.94))]
anchor=int(end*(.52 if is_infill else .49))
targets=[3] if smoke else [2,3,4,(2,4),(4,2)]


def acquire(treatment):
    transition=isinstance(treatment,tuple)
    split='held_trajectory'
    if treatment==(3,2) or mode=="appearance":
        split='held_appearance'
    name=f'{family}-'+('step-%s-%s'%treatment if transition else f'fixed-{treatment}')
    name='p5-'+name
    if smoke:
        name='smoke-'+name
    cache=R/'simulation'/f'cache-{name}'
    if cache.exists() and any(p.is_file() for p in cache.rglob('*')):
        raise RuntimeError(f'Nonempty cache: {cache}')
    cache.mkdir(exist_ok=True)
    fluid.cache_directory=str(cache)
    fluid.cache_frame_start=1
    fluid.cache_frame_end=end
    scene.frame_end=end
    emitter.animation_data_clear()
    if transition:
        for frame,scale in [(1,treatment[0]),(anchor-1,treatment[0]),(anchor,treatment[1]),(end,treatment[1])]:
            emitter.scale=(scale,scale,.933)
            emitter.keyframe_insert(data_path='scale',frame=frame)
    else:
        emitter.scale=(treatment,treatment,.933)
    scene.frame_set(1)
    t=time.perf_counter()
    results=(bpy.ops.fluid.bake_data(),bpy.ops.fluid.bake_mesh())
    emit(status,dict(bake=name,seconds=time.perf_counter()-t,results=[sorted(x) for x in results],
                     path_length=length,end=end,points=points))
    frames=([steady[1],steady[-1]] if smoke else
            ([anchor-9,anchor+2,anchor+9,anchor+19,anchor+30] if transition else steady))
    for frame in frames:
        scene.frame_set(frame)
        settings('base')
        bpy.context.view_layer.update()
        data=buffers(frame)
        if data is None or (mask:=data[1]>0).sum()<24:
            emit(status,dict(bake=name,frame=frame,status='empty_or_invalid_mesh'))
            continue
        graph=bpy.context.evaluated_depsgraph_get()
        xyz=nozzle.evaluated_get(graph).matrix_world.translation
        center=world_to_camera_view(scene,camera.evaluated_get(graph),xyz)
        if center.z<=0 or not (.3<center.x<.7 and .3<center.y<.7):
            emit(status,dict(bake=name,frame=frame,status='nozzle_out_of_frame',uv=list(center)))
            continue
        scale=emitter.scale.x
        direction, widths, variability=stations(mask) if not is_infill else (None,[None]*3,[None]*3)
        render_id=f'{name}-f{frame:03}'
        buffer=R/'simulation'/'buffers'/f'{render_id}.npz'
        np.savez_compressed(buffer,depth=data[1],visible_proxy=data[2])
        for style in (['base'] if smoke else ['base','held_palette','zoom']):
            settings(style)
            bpy.context.view_layer.update()
            if style=='zoom': camera.data.lens=lens*1.15
            bpy.context.view_layer.update()
            verify=buffers(frame)
            if verify is None or verify[0]!=data[0] or (style!='zoom' and not np.array_equal(verify[1],data[1])):
                emit(status,dict(bake=name,frame=frame,status='pair_integrity_fail',style=style))
                continue
            style_buffer=buffer
            if style=='zoom':
                style_buffer=R/'simulation'/'buffers'/f'{render_id}-zoom.npz'
                np.savez_compressed(style_buffer,depth=verify[1],visible_proxy=verify[2])
            ident=f'{render_id}-{style}'
            output=R/'simulation'/'renders'/f'{ident}.png'
            scene.render.filepath=str(output)
            bpy.ops.render.render(write_still=True)
            emit(manifest,dict(image_id=ident,bake_id=name,frame_id=frame,trajectory=family,partition=split,
                 pattern='infill' if is_infill else 'line',appearance_id=style,camera_id='source_tracking',
                 geometry_id=data[0],world_nozzle_position=list(xyz),camera_nozzle_uv=list(center),
                 transition_status='steady' if not transition else 'pre_step' if frame<anchor else 'post_step',
                 step_anchor=anchor if transition else None,emitter_scale=scale,
                 nominal_class='under' if scale<2.5 else 'good' if scale<3.5 else 'over',
                 projected_area=int(mask.sum()),local_coverage=float(mask[30:50,30:50].mean()),
                 station_widths=widths,station_width_sd=variability,width_direction_quarter_turns=direction,
                 geometry_verified=True,projected_geometry_matches_base=(style!='zoom'),mesh_vertices=data[3],
                 buffer_path=style_buffer.relative_to(R).as_posix(),image_path=output.relative_to(R).as_posix()))
        if not smoke and frame==frames[-1]:
            settings('base')
            bpy.context.view_layer.update()
            scene.view_layers[0].use_pass_cryptomatte_object=True
            scene.view_layers[0].pass_cryptomatte_depth=6
            scene.render.image_settings.media_type='MULTI_LAYER_IMAGE'
            scene.render.image_settings.file_format='OPEN_EXR_MULTILAYER'
            scene.render.image_settings.color_depth='32'
            exr=R/'simulation'/'buffers'/f'{render_id}.exr'
            scene.render.filepath=str(exr)
            bpy.ops.render.render(write_still=True)
            emit(status,dict(bake=name,frame=frame,status='cryptomatte',path=exr.relative_to(R).as_posix(),
                             image_id=render_id+'-base'))
            scene.render.image_settings.media_type='IMAGE'
            scene.render.image_settings.file_format='PNG'
            scene.render.image_settings.color_depth='8'
            scene.view_layers[0].use_pass_cryptomatte_object=False
    bpy.ops.fluid.free_mesh()
    bpy.ops.fluid.free_data()


for task in targets:
    acquire(task)

