import bpy,json,collections
s=bpy.context.scene
n=s.objects['Cylinder']
print('nozzle material slots',[(i,m.material.name) for i,m in enumerate(n.material_slots)])
for m in n.material_slots:
 print(m.material.name,tuple(m.material.diffuse_color))
vs=n.data.vertices
print('local z/rings',collections.Counter((round(v.co.z,3),round((v.co.x**2+v.co.y**2)**.5,3)) for v in vs).most_common(35))
for i in range(len(n.material_slots)):
 vert={j for p in n.data.polygons if p.material_index==i for j in p.vertices}
 print(i,collections.Counter((round(vs[j].co.z,3),round((vs[j].co.x**2+vs[j].co.y**2)**.5,3)) for j in vert).most_common(20))
print('scale',list(n.scale),'camera',s.camera.data.lens)
