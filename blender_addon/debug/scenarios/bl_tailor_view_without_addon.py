# File: scenarios/bl_tailor_view_without_addon.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A finished view, saved and opened in a Blender without the add-on, as a render
# farm does. No solve is needed.
#
#   A. a_plain_blender_opens_it: the other Blender really has no add-on.
#   B. the_same_shapes: each object it shows has the same points, faces and materials.
#   C. nothing_reads_the_addon: every object attribute that a material reads, and
#      every driver, is found in the file itself.
#   D. the_same_attributes: what the view tells its materials has the same values.
#   E. the_same_picture: with a row of uneven stitches, stitch dents, wear and fuzz.
#      Without the dents the picture is another one, so it would show their loss.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# Run in both Blenders: what the file shows there.
_LOOK = r'''
import hashlib
import bpy
import numpy as np


def look(picture):
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    told = {"addon": hasattr(bpy.types.Object, "ppf_finished"), "shapes": {}, "read": {}, "lost": []}
    for obj in sorted(scene.objects, key=lambda o: o.name):
        if obj.hide_render or obj.type not in {"MESH", "CURVES"}:
            continue
        data = obj.evaluated_get(graph).data
        points = data.vertices if obj.type == "MESH" else data.points
        at = np.empty(3 * len(points), dtype=np.float32)
        points.foreach_get("co" if obj.type == "MESH" else "position", at)
        told["shapes"][obj.name] = [len(points), len(data.polygons) if obj.type == "MESH" else len(data.curves),
                                    [m.name if m else "" for m in data.materials],
                                    hashlib.sha256(np.round(at, 6).tobytes()).hexdigest()]
        told["read"][obj.name] = {}
        for layer in data.attributes:
            kind = {"FLOAT": ("value", 1), "FLOAT2": ("vector", 2), "FLOAT_VECTOR": ("vector", 3)}.get(layer.data_type)
            if layer.name.startswith("ppf_") and kind:
                at = np.empty(kind[1] * len(layer.data), dtype=np.float32)
                layer.data.foreach_get(kind[0], at)
                told["read"][obj.name][layer.name] = [len(at), round(float(np.abs(at).max(initial=0.0)), 5),
                                                      hashlib.sha256(np.round(at, 4).tobytes()).hexdigest()]
        trees = [m.node_tree for m in data.materials if m and m.node_tree]
        seen = set()
        while trees:
            tree = trees.pop()
            if tree in seen:
                continue
            seen.add(tree)
            for node in tree.nodes:
                if node.type == "GROUP" and node.node_tree:
                    trees.append(node.node_tree)
                if node.type == "ATTRIBUTE" and node.attribute_type == "OBJECT":
                    name = node.attribute_name
                    try:
                        found = obj[name] if name in obj else obj.path_resolve(name)
                    except ValueError:
                        found = None
                    if found is None:
                        told["lost"].append([obj.name, name])
        for curve in obj.animation_data.drivers if obj.animation_data else ():
            if not curve.is_valid or not curve.driver.is_valid or curve.driver.type == "SCRIPTED":
                told["lost"].append([obj.name, "driver of " + curve.data_path])
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    setattr(scene.cycles, "use_denoising", False)
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 120, 60, 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = picture
    bpy.ops.render.render(write_still=True)
    return told
'''

_DRIVER_BODY = r"""
import json, os, subprocess, tempfile, traceback
import numpy as np

result.setdefault("errors", [])
LOOK = <<LOOK>>
exec(LOOK)

try:
    scene = bpy.context.scene
    mod = lambda n: __import__(pkg + "." + n, fromlist=["x"])
    ops, seams = mod("mesh_ops.finished_ops"), mod("mesh_ops.seam_ops")
    solver = mod("ops.api").solver
    folder = tempfile.mkdtemp(prefix="ppf-view-")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.object.create_group()
    shell = next(mod("models.groups").iterate_active_object_groups(scene))
    shell.object_type = "SHELL"

    dents = "Stitch Dents"
    pieces = []
    for name, x0 in (("Left", 0.0), ("Right", 0.06)):
        at = [(x0 + 0.005 * i, 0.005 * j, 0.0) for i in range(13) for j in range(13)]
        faces = [t for i in range(12) for j in range(12) for a in [13 * i + j] for t in ([a, a + 13, a + 14], [a, a + 14, a + 1])]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(at, [], faces)
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            layer.data[loop.index].uv = at[loop.vertex_index][:2]
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        pieces.append(obj)
        item = shell.assigned_objects.add()
        item.name, item.uuid = name, mod("core.uuid_registry").get_or_create_object_uuid(obj)
    bpy.context.view_layer.update()
    seams.add_seam(scene, pieces[0], list(range(156, 169)), pieces[1], list(range(13)), name="middle")
    solver.topstitch("Left", path=[(0.045, 0.004), (0.045, 0.056)], name="Row")
    solver.add_finished_view(["Left"], smoothness=1, thickness=0.001)
    paint = bpy.data.materials.new("Dented")
    node = paint.node_tree.nodes.new("ShaderNodeGroup")
    node.node_tree = bpy.data.node_groups[dents]
    shader = next(n for n in paint.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    paint.node_tree.links.new(node.outputs[0], shader.inputs["Normal"])
    for obj in pieces:
        obj.data.materials.append(paint)
    solver.add_finished_view(["Left"], seam_lines=True, handmade=0.5, stitch_dents=1.0, wear=0.7)
    lamp = bpy.data.objects.new("Lamp", bpy.data.lights.new("Lamp", "SUN"))
    lamp.data.energy, lamp.rotation_euler = 3.0, (0.3, 1.25, 0.0)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.type, camera.data.ortho_scale, camera.location = "ORTHO", 0.03, (0.045, 0.03, 0.2)
    for obj in (lamp, camera):
        scene.collection.objects.link(obj)
    scene.camera = camera
    solver.add_finished_view(["Left"], fuzz=0.5)         # how many fibers follows the camera

    pixels = lambda path: (lambda i: np.array(i.pixels[:], dtype=np.float32).reshape(-1, 4)[:, :3])(bpy.data.images.load(path, check_existing=False))
    here = look(os.path.join(folder, "here.png"))
    blend, script, answer = (os.path.join(folder, n) for n in ("view.blend", "look.py", "there.json"))
    bpy.ops.wm.save_as_mainfile(filepath=blend, copy=True)
    with open(script, "w", encoding="utf-8") as f:
        f.write(LOOK + "\nimport json\njson.dump(look(%r), open(%r, 'w'))\n" % (os.path.join(folder, "there.png"), answer))
    run = subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", blend, "--python-exit-code", "7", "--python", script],
                         capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    there = json.load(open(answer, encoding="utf-8")) if run.returncode == 0 else {}
    mcp_check(result, "A_a_plain_blender_opens_it", here["addon"] and there.get("addon") is False, {"code": run.returncode, "end": run.stdout[-400:] + run.stderr[-400:]})
    mcp_check(result, "B_the_same_shapes", len(here["shapes"]) >= 2 and there.get("shapes") == here["shapes"], {"here": here["shapes"], "there": there.get("shapes")})
    mcp_check(result, "C_nothing_reads_the_addon", there.get("lost") == [], there.get("lost"))
    same = float(np.abs(pixels(os.path.join(folder, "here.png")) - pixels(os.path.join(folder, "there.png"))).max()) if there else 1.0
    ops.finished_view(scene, pieces[0]).ppf_finished.stitch_dents = 0.0
    look(os.path.join(folder, "none.png"))
    less = float(np.abs(pixels(os.path.join(folder, "here.png")) - pixels(os.path.join(folder, "none.png"))).max())
    read = {name: values for name, values in here["read"].items() if values}
    mcp_check(result, "D_the_same_attributes", read["Finished View"]["ppf_wear"][1] > 0.1 and any("Fuzz" in name for name in here["shapes"]) and there.get("read") == here["read"],
              {"here": here["read"], "there": there.get("read")})
    mcp_check(result, "E_the_same_picture", same < 0.01 and less > 0.05, {"apart": same, "without_dents": less})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return (ml.MCP_LIB + "\n" + _DRIVER_BODY).replace("<<LOOK>>", repr(_LOOK))


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
