import bpy,json
s=bpy.context.scene
objs={}
for o in s.objects:
 d=dict(loc=list(o.location),dims=list(o.dimensions),parent=o.parent.name if o.parent else None,
        constraints=[dict(type=c.type,target=c.target.name if getattr(c,'target',None) else None,
                          offset=getattr(c,'offset',None),offset_factor=getattr(c,'offset_factor',None),
                          use_fixed_location=getattr(c,'use_fixed_location',None)) for c in o.constraints])
 if o.type=='CURVE':
  d.update(path_duration=o.data.path_duration,eval_time=o.data.eval_time,splines=[dict(kind=x.type,cnt=len(x.points),
    first=[list(y.co) for y in list(x.points)[:3]]) for x in o.data.splines])
 objs[o.name]=d
print(json.dumps(objs,indent=2))
for f in (1,25,48,72,96,160,334):
 s.frame_set(f)
 g=bpy.context.evaluated_depsgraph_get()
 print(f,[(n,list(s.objects[n].evaluated_get(g).matrix_world.translation)) for n in ('Cylinder','Cylinder.001','Camera')])
