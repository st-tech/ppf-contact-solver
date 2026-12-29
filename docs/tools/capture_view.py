"""Seed the scenes behind the viewport and Snap and Merge screenshots.

Passed to ``blender_addon/capture.sh --pre-python`` (see
``docs/tools/shots/view.toml``); ``action_frame.py`` then frames the
viewport. ``PPF_CAPTURE_VIEW`` picks the scene:

``snap_panel`` / ``snap_before``
    Two grids, chosen as Object A and Object B, not yet snapped.
``snap_pairs``
    The snapped pair, listed and selected in the Merge Pairs box.
``snap_after``
    The same after Snap A to B.
``snap_stitch``
    The snapped pair with Object A moved down, so the stitch lines show.
``tailor``
    Two patches sewn along facing edges, in Edit Mode with a second run
    picked on each, in the Tailor panel.
``tailor_mode``
    The sewn patches with Tailor Mode running, so its button is pressed.
``finished``
    The same with the finished view on, lined, and a seam changed since.
``garments``
    Two sewn garments, each with a finished view.
``hold``
    A skirt of two halves on a dress form, its waist held.
``fold`` / ``fold_mark``
    The two patches sewn, welded and folded: the panel, and the arc.
``weld_closed``
    The two patches sewn, their seam to weld once it has closed.
``fasten`` / ``fasten_view``
    A patch with three fastened buttons and a row of stitches: the panel with
    one button selected, and the viewport.
``bodice``
    Two curved pieces, Front and Back, for ``open_tailor_mode.py``.

``fold_lines`` / ``fold_lines_mark``
    A strip with fold lines inside it: the panel, and the lines with their arcs.
``wall`` / ``spheres``
    Invisible collider previews.
``overlay``
    A cube tinted by its group's overlay color.
"""

import os
import runpy

import bpy

_HERE = os.path.dirname(os.path.abspath(__file__))
VIEW = os.environ["PPF_CAPTURE_VIEW"]

from bl_ext.user_default.ppf_contact_solver.models.groups import get_addon_data
from bl_ext.user_default.ppf_contact_solver.ops.api import solver


def clear() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def state():
    return get_addon_data(bpy.context.scene).state


def patches(snap: bool, lower: bool = False) -> None:
    for name, x in (("PatchB", 0.0), ("PatchA", 2.6)):
        bpy.ops.mesh.primitive_grid_add(
            size=2.0, x_subdivisions=5, y_subdivisions=5, location=(x, 0.0, 0.0)
        )
        bpy.context.active_object.name = name
        group = solver.create_group(name, type="SHELL")
        group.add(name)
        # PatchB blue, PatchA magenta, so the two read apart in the figures.
        color = (0.75, 0.0, 0.75) if name == "PatchA" else (0.05, 0.2, 0.85)
        group.set_overlay_color(*color, 0.9)
    if snap:
        solver.snap("PatchA", "PatchB")
    if lower:
        bpy.data.objects["PatchA"].location.z -= 0.8
    for slot, name in (("snap_object_a", "PatchA"), ("snap_object_b", "PatchB")):
        uuid = next(
            a.uuid
            for index in (0, 1)
            for a in getattr(get_addon_data(bpy.context.scene),
                             f"object_group_{index}").assigned_objects
            if a.name == name
        )
        setattr(state(), slot, uuid)


def tailor():
    from bl_ext.user_default.ppf_contact_solver.mesh_ops import seam_ops
    patches(snap=False)
    a, b = bpy.data.objects["PatchA"], bpy.data.objects["PatchB"]

    def edge(obj, side):
        x = side * max(abs(v.co.x) for v in obj.data.vertices)
        run = [v for v in obj.data.vertices if abs(v.co.x - x) < 1e-6]
        return [v.index for v in sorted(run, key=lambda v: v.co.y)]

    seam_ops.add_seam(bpy.context.scene, a, edge(a, -1), b, edge(b, 1), name="Side")
    return a, b, edge


def fold() -> None:
    tailor()
    pair = state().merge_pairs[0]
    pair.weld = True
    pair.seam_fold = 2.0
    state().merge_pairs_index = 0


def weld_closed() -> None:
    from bl_ext.user_default.ppf_contact_solver.mesh_ops import seam_ops
    tailor()
    seam_ops.update_seam(bpy.context.scene, state().merge_pairs[0], 0, joins=True)
    state().merge_pairs_index = 0
    state().sew_first_frames = 30


def fold_lines() -> None:
    """A strip with two box pleats, pinned open enough to see the arcs."""
    x, z, vert, face = 0.0, 0.0, [], []
    for i in range(9):
        vert += [(x, 0.4 * j, z) for j in range(4)]
        x, z = x + (0.4 if i % 4 in (0, 2) else 0.16), 0.36 if i % 4 in (1, 2) else 0.0
    for i in range(8):
        face += [(4 * i + j, 4 * i + 4 + j, 4 * i + 5 + j, 4 * i + 1 + j) for j in range(3)]
    mesh = bpy.data.meshes.new("Pleats")
    mesh.from_pydata(vert, [], face)
    obj = bpy.data.objects.new("Pleats", mesh)
    bpy.context.collection.objects.link(obj)
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.add("Pleats")
    line = lambda i: [4 * i + j for j in range(4)]
    solver.set_fold_lines(cloth.uuid, "Pleats", [line(1), line(4), line(5)], angle=90, side="front")
    solver.set_fold_lines(cloth.uuid, "Pleats", [line(2), line(3), line(6), line(7)], angle=90, side="back")
    bpy.context.view_layer.objects.active = obj


def pick_runs() -> None:
    """Select the outer edge of each patch and edit both, so Sew shows."""
    _a, _b, edge = tailor()
    for name, side in (("PatchA", 1), ("PatchB", -1)):
        obj = bpy.data.objects[name]
        run = set(edge(obj, side))
        for v in obj.data.vertices:
            v.select = v.index in run
        for e in obj.data.edges:
            e.select = set(e.vertices) <= run
        for f in obj.data.polygons:
            f.select = False
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")


def finished() -> None:
    a, b, edge = tailor()
    bpy.data.materials.new("Satin")
    a.vertex_groups.new(name="Hem")
    solver.add_finished_view(lining="Satin", facing="Hem")
    from bl_ext.user_default.ppf_contact_solver.mesh_ops import seam_ops
    seam_ops.add_seam(bpy.context.scene, a, edge(a, 1), b, edge(b, -1), name="Back")


def garments() -> None:
    a, _b, edge = tailor()
    from bl_ext.user_default.ppf_contact_solver.mesh_ops import seam_ops
    more = []
    for name in ("VestA", "VestB"):
        obj = bpy.data.objects.new(name, a.data.copy())
        bpy.context.scene.collection.objects.link(obj)
        solver.create_group(name, type="SHELL").add(name)
        more.append(obj)
    seam_ops.add_seam(bpy.context.scene, more[0], edge(more[0], -1), more[1], edge(more[1], 1), name="Vest")
    for piece, name, thickness in ((a, "Shirt", 0.001), (more[0], "Vest", 0.003)):
        made = solver.add_finished_view([piece.name], thickness=thickness)
        bpy.data.objects[made["object"]].name = name


def hold() -> None:
    """A dress form and a skirt round it, both turned from a profile."""
    from math import cos, pi, sin

    def turned(name, profile, start, turn, sides, flare=0.0):
        """*profile* ``(height, radius)`` from the top, turned from *start*
        through *turn*; *flare* waves the edge as cloth hangs."""
        closed = turn > 1.99 * pi
        n = sides if closed else sides + 1
        top, low = profile[0][0], profile[-1][0]
        vert = []
        for z, r in profile:
            for k in range(n):
                t = start + turn * k / sides
                wide = r * (1.0 + flare * (top - z) / (top - low) * sin(8 * t))
                vert.append((1.18 * wide * cos(t), 0.86 * wide * sin(t), z))
        face = [(i * n + k, (i + 1) * n + k, (i + 1) * n + (k + 1) % n, i * n + (k + 1) % n)
                for i in range(len(profile) - 1) for k in range(sides)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vert, [], face)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        for polygon in mesh.polygons:
            polygon.use_smooth = True
        return obj, n

    def smooth(keys, steps):
        out = []
        for (z0, r0), (z1, r1) in zip(keys, keys[1:]):
            for k in range(steps):
                t = k / steps
                out.append((z0 + (z1 - z0) * t, r0 + (r1 - r0) * (3 * t * t - 2 * t ** 3)))
        return [*out, keys[-1]]

    turned("Form", smooth([(1.62, 0.052), (1.52, 0.055), (1.44, 0.150), (1.28, 0.150), (1.06, 0.108), (0.84, 0.158), (0.70, 0.150)], 10),
           0.0, 2 * pi, 96)
    skirt = smooth([(1.06, 0.112), (0.84, 0.170), (0.45, 0.235)], 14)
    gap = 0.004
    for name, start in (("Front", pi), ("Back", 0.0)):
        obj, n = turned(name, skirt, start + gap, pi - 2 * gap, 40, flare=0.10)
    rows = len(skirt)
    body, cloth = solver.create_group("Body", "STATIC"), solver.create_group("Cloth", "SHELL")
    body.add("Form")
    cloth.add("Front")
    cloth.add("Back")
    cloth.set_overlay_color(0.75, 0.55, 0.42, 1.0)
    first, last = [i * n for i in range(rows)], [i * n + n - 1 for i in range(rows)]
    solver.sew_seam("Front", first, "Back", last, name="Left side", weld=True)
    solver.sew_seam("Front", last, "Back", first, name="Right side", weld=True)
    for name in ("Front", "Back"):
        solver.hold_edge(name, range(n))


def paint(name: str, color) -> bpy.types.Material:
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    material.diffuse_color = color
    return material


def fasten() -> None:
    bpy.ops.mesh.primitive_grid_add(size=2.0, x_subdivisions=10, y_subdivisions=10)
    cloth = bpy.context.active_object
    cloth.name = "Front"
    group = solver.create_group("Front", type="SHELL")
    group.add("Front")
    cloth.data.materials.append(paint("Wool", (0.03, 0.08, 0.35, 1.0)))
    for k, v in enumerate((0.75, 0.5, 0.25)):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.14, depth=0.07)
        button = bpy.context.active_object
        button.name = f"Button {k + 1}"
        for vertex in button.data.vertices:
            vertex.co.z += 0.035
        button.data.materials.append(paint("Horn", (0.9, 0.55, 0.1, 1.0)))
        solver.fasten(button.name, "Front", at=(0.5, v))
    # Short strips along the right edge of the pattern, drawn at its u and v.
    verts, faces = [], []
    for k in range(16):
        low = 0.08 + 0.053 * k
        faces.append([len(verts) + i for i in range(4)])
        verts += [(0.9, low, 0.01), (0.915, low, 0.01), (0.915, low + 0.035, 0.01),
                  (0.9, low + 0.035, 0.01)]
    mesh = bpy.data.meshes.new("Stitches")
    mesh.from_pydata(verts, [], faces)
    stitches = bpy.data.objects.new("Stitches", mesh)
    mesh.materials.append(paint("Thread", (0.95, 0.95, 0.95, 1.0)))
    bpy.context.scene.collection.objects.link(stitches)
    solver.fasten("Stitches", "Front", bend=True)
    for obj in bpy.data.objects:
        obj.select_set(obj.name == "Button 1")
    bpy.context.view_layer.objects.active = bpy.data.objects["Button 1"]


def bodice() -> None:
    """Two curved panels whose facing edges bow apart, one a little longer."""
    for name, side, bow in (("Front", -1.0, 0.22), ("Back", 1.0, 0.14)):
        bpy.ops.mesh.primitive_grid_add(size=1.0, x_subdivisions=10, y_subdivisions=16)
        obj = bpy.context.active_object
        obj.name = name
        for v in obj.data.vertices:
            u, t = v.co.x + 0.5, v.co.y
            inner = u if side < 0 else 1.0 - u
            width = 1.0 if side < 0 else 0.7
            x = v.co.x * width + side * bow * inner * (1.0 - (2.0 * t) ** 2)
            v.co = (x, t * 1.5, 0.18 * (1.0 - (2.0 * (u - 0.5)) ** 2))
        obj.location.x = side * 0.85
        group = solver.create_group(name, type="SHELL")
        group.add(name)
        group.set_overlay_color(0.05, 0.45, 0.08, 0.9)


def colliders(kind: str) -> None:
    if kind == "wall":
        # The panel's own operator, so the preview starts on.
        bpy.ops.scene.add_invisible_collider(collider_type="WALL")
        return
    for x, invert, hemisphere in ((-3.0, False, False), (0.0, True, False),
                                  (3.0, False, True)):
        bpy.ops.scene.add_invisible_collider(collider_type="SPHERE")
        item = state().invisible_colliders[-1]
        item.position = (x, 0.0, 0.0)
        item.invert = invert
        item.hemisphere = hemisphere


def overlay() -> None:
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    bpy.context.active_object.name = "Cloth"
    bpy.context.active_object.show_wire = True
    solver.create_group("Cloth", type="SHELL").add("Cloth")
    # Studio lighting leaves a face unshaded in software rendering, so the cube
    # is drawn flat, with its edges shown to tell the faces apart.
    for area in bpy.context.window.screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.shading.light = "FLAT"


def stitch_lines():
    """A cloth with two stitch lines, listed in the Stitch Lines panel."""
    import importlib

    ops = importlib.import_module("bl_ext.user_default.ppf_contact_solver.mesh_ops.stitch_line_ops")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=2)
    cloth = bpy.context.object
    cloth.name = "Cloth"
    bpy.context.view_layer.update()
    ops.add_line(bpy.context.scene, cloth, points=[(-0.8, 0.5, 0), (0.8, 0.6, 0)], name="Neckline")
    ops.add_line(bpy.context.scene, cloth, points=[(-0.5, -0.5, 0), (0.5, -0.5, 0)],
                 name="Hem", preset="GATHER")


def refine():
    """A coat to refine and a shirt that keeps its mesh, with three passes set."""
    import importlib

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    solver = importlib.import_module("bl_ext.user_default.ppf_contact_solver.ops.api").solver
    for name, group, z in (("Coat", "Outer Layer", 0.2), ("Shirt", "Under Layer", 0.0)):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=2, location=(0.0, 0.0, z))
        bpy.context.object.name = name
        solver.create_group(group, type="SHELL").add(name)
    solver.set_object_refine_in_passes(group_uuid=solver.get_groups()[1].uuid, object_name="Shirt", refine_in_passes=False)
    state().run_passes = 3
    state().show_passes = True


def rest_angle_maps():
    """A cloth with two rest angle maps, listed in the Rest Angle Maps panel."""
    import importlib

    ops = importlib.import_module("bl_ext.user_default.ppf_contact_solver.mesh_ops.angle_map_ops")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=2)
    cloth = bpy.context.object
    cloth.name = "Cloth"
    cloth.vertex_groups.new(name="Elbow")
    bpy.context.view_layer.update()
    ops.add_map(bpy.context.scene, cloth, name="Elbow", source_type="VERTEX_GROUP", source_name="Elbow", strength=0.5)
    ops.add_map(bpy.context.scene, cloth, name="Soft Wrinkles", seed=3)


clear()
{
    "snap_panel": lambda: patches(snap=False),
    "stitch_lines": stitch_lines,
    "refine": refine,
    "rest_angle_maps": rest_angle_maps,
    "snap_before": lambda: patches(snap=False),
    "snap_after": lambda: patches(snap=True),
    "snap_pairs": lambda: patches(snap=True),
    "snap_stitch": lambda: patches(snap=True, lower=True),
    "tailor": pick_runs,
    "tailor_mode": tailor,
    "finished": finished,
    "garments": garments,
    "hold": hold,
    "fold": fold,
    "fold_mark": fold,
    "weld_closed": weld_closed,
    "fasten": fasten,
    "fasten_view": fasten,
    "bodice": bodice,
    "fold_lines": fold_lines,
    "fold_lines_mark": fold_lines,
    "wall": lambda: colliders("wall"),
    "spheres": lambda: colliders("spheres"),
    "overlay": overlay,
}[VIEW]()
if bpy.context.mode == "OBJECT" and VIEW != "fasten":
    bpy.ops.object.select_all(action="DESELECT")
if VIEW == "snap_pairs":
    state().merge_pairs_index = 0
if VIEW in ("snap_panel", "snap_pairs", "tailor", "tailor_mode", "finished", "garments", "fold", "weld_closed", "fasten", "fold_lines"):
    # Keep the objects off screen: a changing viewport pixel widens the crop.
    for obj in bpy.data.objects:
        obj.location.x += 500.0
if VIEW == "tailor_mode":
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.object.tailor_mode("INVOKE_DEFAULT")
if VIEW == "fasten_view":
    # The buttons and stitches in their own colors, without the toolbar.
    for area in bpy.context.window.screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.show_region_toolbar = False
            area.spaces.active.shading.color_type = "MATERIAL"
print(f"capture_view: view {VIEW}")

if os.environ.get("PPF_CAPTURE_ONLY"):
    runpy.run_path(os.path.join(_HERE, "capture_only.py"),
                   init_globals={"KEEP": os.environ["PPF_CAPTURE_ONLY"]})
