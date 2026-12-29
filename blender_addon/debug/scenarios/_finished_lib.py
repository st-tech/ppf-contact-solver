# File: scenarios/_finished_lib.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the scenarios of the finished view begin with: three pieces side by side, one
# sewn on the face of the first and one that only lies there.

FINISHED_LIB = r"""
import bmesh
import os
import traceback
import numpy as np

result.setdefault("errors", [])


def _sheet(name, x0, x1, nx, ny, z=0.0, bulge=0.0):
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(0.0, 1.0, ny + 1)
    verts = [(float(x), float(y), float(z + bulge * np.sin(np.pi * y * 4))) for y in ys for x in xs]
    k = lambda i, j: j * (nx + 1) + i
    faces = [(k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1)) for j in range(ny) for i in range(nx)]
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    column = lambda i: [k(i, j) for j in range(ny + 1)]
    return obj, column


for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
mod = lambda n: __import__(pkg + "." + n, fromlist=["x"])
groups = mod("models.groups")
registry = mod("core.uuid_registry")
seams = mod("mesh_ops.seam_ops")
ops = mod("mesh_ops.finished_ops")
bake = mod("ui.dynamics.bake_ops")
solver = mod("ops.api").solver
scene = bpy.context.scene
bpy.ops.object.create_group()
group = next(groups.iterate_active_object_groups(scene))
group.object_type = "SHELL"

def assign(obj):
    item = group.assigned_objects.add()
    item.name = obj.name
    item.uuid = registry.get_or_create_object_uuid(obj)

a, col_a = _sheet("A", 0.0, 0.4, 4, 10)
b, col_b = _sheet("B", 0.402, 0.8, 4, 10)
c, col_c = _sheet("C", 0.802, 1.2, 4, 15)          # more vertices along its seam
patch, col_p = _sheet("Patch", 0.1, 0.2, 2, 10, z=0.0005)      # sewn on the face of A
loose, _ = _sheet("Loose", 0.5, 0.7, 2, 10, z=1e-7)            # only lies on B
for obj in (a, b, c, patch, loose):
    assign(obj)
bpy.context.view_layer.update()
state = groups.get_addon_data(scene).state

def refuses(fn):
    try:
        fn()
    except ValueError as exc:
        return str(exc)
    return ""

def leftovers():
    return [
        [o.name for o in scene.objects if o.get(ops.MARK)],
        [g.name for g in bpy.data.node_groups if g.name.startswith("Finished View")],
        sorted({t.name for o in scene.objects for t in o.data.attributes if t.name.startswith("ppf_")}),
        [o.name for o in scene.objects if o.hide_render],
    ]

def shape(upto="Sew"):
    # The view's points and open edges after its modifier *upto*.
    view = ops.finished_view(scene)
    names = [m.name for m in view.modifiers]
    shown = [m.show_viewport for m in view.modifiers]
    for m in view.modifiers:
        m.show_viewport = names.index(m.name) <= names.index(upto)
    got = view.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = got.to_mesh()
    pts = np.array([v.co[:] for v in mesh.vertices])
    use = {}
    for p in mesh.polygons:
        for e in p.edge_keys:
            use[e] = use.get(e, 0) + 1
    rim = [e for e, n in use.items() if n == 1]
    got.to_mesh_clear()
    for m, was in zip(view.modifiers, shown):
        m.show_viewport = was
    return pts, rim
"""
