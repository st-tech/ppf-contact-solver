"""Seed the scenes behind the Dynamics Groups screenshots.

Passed to ``blender_addon/capture.sh --pre-python`` (see
``docs/tools/shots/groups.toml`` and ``material.toml``).
``PPF_CAPTURE_VIEW`` picks what the panel holds:

``empty`` (default)
    One new Solid group with no objects.
``cloth``
    A Shell group holding one mesh.
``shell``
    The same with Material Params open and its optional boxes switched on.
``solid``
    A Solid group with Material Params and the fTetWild overrides open.
``profile``
    A Shell group with a material profile file loaded.
``velocity``
    A PDRD body with four velocity keyframes and Material Params open.
``static`` / ``static_captured``
    A Static group holding a mesh bent by an animated armature, before and
    after Capture Deformation.
``static_ops``
    A Static group whose Transform box holds a Spin and a Move By op.
"""

import os
import runpy
import sys
import tempfile

import bpy

_HERE = os.path.dirname(os.path.abspath(__file__))
VIEW = os.environ.get("PPF_CAPTURE_VIEW", "empty")

_PKG = next(n.removesuffix(".ui.solver") for n in sys.modules
            if n.endswith(".ui.solver"))
groups_mod = __import__(_PKG + ".models.groups", fromlist=["x"])
from bl_ext.user_default.ppf_contact_solver.ops.api import solver


def clear() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def grid(name: str, location=(0.0, 0.0, 1.2)):
    bpy.ops.mesh.primitive_grid_add(
        size=2.0, x_subdivisions=24, y_subdivisions=24, location=location
    )
    bpy.context.active_object.name = name
    return bpy.context.active_object


def slot(index: int = 0):
    return groups_mod.get_addon_data(bpy.context.scene).object_group_0


def group_with(name: str, kind: str, obj_name: str):
    api = solver.create_group(name, type=kind)
    api.add(obj_name)
    return slot()


def empty() -> None:
    solver.create_group("", type="SOLID")


def cloth():
    grid("Cloth")
    return group_with("Cloth", "SHELL", "Cloth")


def shell() -> None:
    group = cloth()
    group.show_parameters = True
    group.enable_strain_limit = True
    group.enable_inflate = True
    group.enable_plasticity = True
    group.enable_bend_plasticity = True


def solid() -> None:
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    bpy.context.active_object.name = "Block"
    group = group_with("Rubber", "SOLID", "Block")
    group.show_parameters = True
    group.assigned_objects[0].ftetwild_override_edge_length_fac = True


def profile() -> None:
    group = cloth()
    path = os.path.join(tempfile.mkdtemp(), "materials.toml")
    with open(path, "w") as f:
        f.write('[Cotton]\nobject_type = "SHELL"\n\n[Silk]\nobject_type = "SHELL"\n')
    group.material_profile_path = path
    group.material_profile_selection = "Cotton"


def velocity() -> None:
    """A PDRD body, whose Material Params box is short, with four keyframes."""
    # Off screen: a changing viewport pixel would widen the crop.
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(500.0, 0.0, 0.0))
    bpy.context.active_object.name = "Crate"
    api = solver.create_group("Crate", type="PDRD")
    api.add("Crate")
    for frame, direction, speed in (
        (1, (0.0, 0.0, 1.0), 0.0), (30, (1.0, 0.0, 0.0), 0.5),
        (60, (0.0, 1.0, 0.0), 1.0), (90, (-1.0, 0.0, 0.0), 0.3),
    ):
        api.set_velocity("Crate", direction, speed, frame=frame)
    group = slot()
    group.show_parameters = True
    group.assigned_objects[0].velocity_keyframes_index = 1


def static_scene() -> None:
    """A post bent by an animated two-bone armature, in a Static group."""
    bpy.ops.mesh.primitive_cylinder_add(
        radius=0.3, depth=3.0, location=(0.0, 0.0, 1.5), vertices=24
    )
    post = bpy.context.active_object
    post.name = "Post"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=8)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.armature_add(location=(0.0, 0.0, 0.0))
    rig = bpy.context.active_object
    rig.name = "Armature"
    bpy.ops.object.mode_set(mode="EDIT")
    bones = rig.data.edit_bones
    bones[0].tail = (0.0, 0.0, 1.5)
    upper = bones.new("Upper")
    upper.head, upper.tail = (0.0, 0.0, 1.5), (0.0, 0.0, 3.0)
    upper.parent, upper.use_connect = bones[0], True
    lower_name = bones[0].name
    bpy.ops.object.mode_set(mode="OBJECT")
    for name, keep in ((lower_name, lambda z: z < 0.0), ("Upper", lambda z: z >= 0.0)):
        post.vertex_groups.new(name=name).add(
            [v.index for v in post.data.vertices if keep(v.co.z)], 1.0, "REPLACE"
        )
    post.modifiers.new("Armature", "ARMATURE").object = rig
    bone = rig.pose.bones["Upper"]
    bone.rotation_mode = "XYZ"
    for frame, angle in ((1, 0.0), (60, 1.2)):
        bone.rotation_euler = (angle, 0.0, 0.0)
        bone.keyframe_insert("rotation_euler", frame=frame)
    bpy.context.scene.frame_set(1)
    groups_mod.get_addon_data(bpy.context.scene).state.frame_count = 60
    group_with("Mannequin", "STATIC", "Post").assigned_objects_index = 0


def static_ops() -> None:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(500.0, 0.0, 0.0))
    bpy.context.active_object.name = "Paddle"
    group = group_with("Stirrer", "STATIC", "Paddle")
    group.assigned_objects_index = 0
    group.show_pin = True
    for kind in ("MOVE_BY", "SPIN"):
        bpy.ops.object.add_static_op(group_index=0, op_type=kind)
        if kind == "MOVE_BY":
            group.assigned_objects[0].static_ops[0].delta = (0.0, 0.0, 0.5)


def static_captured() -> None:
    """Capture synchronously: the button walks the frames from a timer."""
    static_scene()
    ops = __import__(_PKG + ".ui.dynamics.static_deform_ops", fromlist=["x"])
    errors: list = []
    entries = ops._build_entries(bpy.context.scene, [bpy.data.objects["Post"]], errors)
    ok, why = ops._start_job(bpy.context, entries)
    if not ok:
        raise RuntimeError(f"static capture refused: {why} {errors}")
    for _ in range(5000):
        if not ops._tick_job(bpy.context):
            break
    ops._finalize_job(bpy.context)
    ops._cleanup_after_job(bpy.context)


clear()
{
    "empty": empty,
    "cloth": cloth,
    "shell": shell,
    "solid": solid,
    "profile": profile,
    "velocity": velocity,
    "static": static_scene,
    "static_captured": static_captured,
    "static_ops": static_ops,
}[VIEW]()
print(f"capture_groups: view {VIEW}")

# For --action shots: hide the panels around the one photographed.
if os.environ.get("PPF_CAPTURE_ONLY"):
    runpy.run_path(os.path.join(_HERE, "capture_only.py"),
                   init_globals={"KEEP": os.environ["PPF_CAPTURE_ONLY"]})
