"""Seed the scan report behind the Mesh Cleaning screenshot.

Passed to ``blender_addon/capture.sh --pre-python`` (see
``docs/tools/shots/mesh.toml``). One cube carries a loose vertex, a duplicate
vertex and a missing face; **Scan Selected Meshes** is then run on it.
"""

import os
import runpy

import bmesh
import bpy

_HERE = os.path.dirname(os.path.abspath(__file__))

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

# Off screen: a changing viewport pixel would widen the panel crop.
bpy.ops.mesh.primitive_cube_add(size=2.0, location=(500.0, 0.0, 0.0))
cube = bpy.context.active_object
cube.name = "Crate"
mesh = bmesh.new()
mesh.from_mesh(cube.data)
mesh.faces.ensure_lookup_table()
bmesh.ops.delete(mesh, geom=[mesh.faces[0]], context="FACES_ONLY")
mesh.verts.ensure_lookup_table()
mesh.verts.new(mesh.verts[0].co)
mesh.verts.new((0.0, 0.0, 3.0))
mesh.to_mesh(cube.data)
mesh.free()

cube.select_set(True)
bpy.ops.object.scan_mesh_defects()

runpy.run_path(os.path.join(_HERE, "capture_only.py"),
               init_globals={"KEEP": "UTILITY_PT_UtilityTools"})
print("capture_mesh_scan: scanned")
