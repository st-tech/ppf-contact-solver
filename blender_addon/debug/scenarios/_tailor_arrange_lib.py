# File: scenarios/_tailor_arrange_lib.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Flat pattern pieces, a body and their seams, shared by bl_tailor_arrange and
# its _steps, _cut and _worn.

PIECES = r"""
import math

import numpy as np

S = 0.02
solver = mod("ops.api").solver
arrange_ops = mod("mesh_ops.arrange_ops")
start_check = mod("core.start_check")


def sheet(name, nx, ny, put, turn=False, step=S):
    uv = [(i * step, k * step) for k in range(ny + 1) for i in range(nx + 1)]
    w = nx + 1
    faces = [(k * w + i, k * w + i + 1, (k + 1) * w + i + 1, (k + 1) * w + i)
             for k in range(ny) for i in range(nx)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([put(*q) for q in uv], [], [f[::-1] for f in faces] if turn else faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    layer = mesh.uv_layers.new(name="Pattern")
    for loop in mesh.loops:
        layer.uv[loop.index].vector = uv[loop.vertex_index]
    sides = {"left": [k * w for k in range(ny + 1)], "right": [k * w + nx for k in range(ny + 1)],
             "low": list(range(w)), "top": [ny * w + i for i in range(w)]}
    return obj, sides


def tube(name, radius, depth, at=(0, 0, 0), turn=(0, 0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=radius, depth=depth, location=at, rotation=turn)
    bpy.context.object.name = name
    return bpy.context.object


def clean():
    tool("delete_all_groups")               # refuses when there is none
    state = mod("models.groups").get_addon_data(bpy.context.scene).state
    state.merge_pairs.clear()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)


def dress(pieces, solid=()):
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.param.enable_strain_limit = True
    cloth.param.strain_limit_percent = 5.0
    cloth.param.contact_gap = 0.001
    for obj in pieces:
        cloth.add(obj.name)
        solver.set_rest_shape_source(group_uuid=cloth.uuid, object_name=obj.name,
                                     source="UV_PATTERN", pattern_uv_map="Pattern")
    if solid:
        body = solver.create_group("Body", "STATIC")
        body.param.contact_gap = 0.001
        for obj in solid:
            body.add(obj.name)
        bodies.append(body)
    bpy.context.view_layer.update()


def found():
    report = start_check.check_start_pose(bpy.context)
    return {k: sum(row["count"] for row in report[k]) for k in ("crossing", "too_close", "over_strain")}


def places(*names):
    return b"".join(arrange_ops._local(bpy.data.objects[n].data).tobytes() for n in names)


bodies = []
NOTHING = {"crossing": 0, "too_close": 0, "over_strain": 0}


def panels():
    clean()
    n = round(math.pi * 0.128 / S)
    body = tube("Tube", 0.12, 0.5)
    front, fs = sheet("Front", n, 8, lambda u, v: (u - n * S / 2, -0.2, v - 0.08))
    back, bs = sheet("Back", n, 8, lambda u, v: (u - n * S / 2, 0.2, v - 0.08), True)
    dress([front, back], [body])
    solver.sew_seam("Front", fs["right"], "Back", bs["right"])
    solver.sew_seam("Front", fs["left"], "Back", bs["left"])


"""
