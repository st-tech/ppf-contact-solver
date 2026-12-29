"""Seed the scenes behind the Pins screenshots.

Passed to ``blender_addon/capture.sh --pre-python`` (see
``docs/tools/shots/pins.toml``). ``PPF_CAPTURE_VIEW`` picks the scene:

``section`` (default)
    A sheet with its top edge pinned and the Pins section open.
``rest``
    The banner of the pin tutorial, standing upright, for a viewport shot.
``operations``
    The ``section`` scene with a Spin and a Move By operation on the pin.
``follow``
    A skirt whose waistband follows the surface of a figure.
``armature``
    A banner whose pinned edge follows an animated armature, captured, at
    frame 30, for a viewport shot.
"""

import math
import os
import runpy
import sys

import bpy

_HERE = os.path.dirname(os.path.abspath(__file__))
VIEW = os.environ.get("PPF_CAPTURE_VIEW", "section")

os.environ.setdefault("PPF_CAPTURE_COLLIDER", "1" if VIEW == "follow" else "0")
if VIEW == "follow":
    os.environ.setdefault("PPF_CAPTURE_CLOTH", "Skirt")
    os.environ.setdefault("PPF_CAPTURE_PIN", "Waistband")
if VIEW not in ("section", "operations", "follow"):
    os.environ.setdefault("PPF_CAPTURE_CLOTH", "ClothBanner")
    os.environ.setdefault("PPF_CAPTURE_PIN", "TopEdge")
runpy.run_path(os.path.join(_HERE, "capture_scene.py"), run_name="__main__")

_PKG = next(n.removesuffix(".ui.solver") for n in sys.modules
            if n.endswith(".ui.solver"))
groups_mod = __import__(_PKG + ".models.groups", fromlist=["x"])
cap_ops = __import__(_PKG + ".ui.dynamics.pin_capture_ops", fromlist=["x"])

group = groups_mod.get_addon_data(bpy.context.scene).object_group_0
group.show_pin = True

cloth = bpy.data.objects[os.environ.get("PPF_CAPTURE_CLOTH", "Cloth")]

if VIEW == "follow":
    bpy.data.objects["Sphere"].name = "Figure"
    group.pin_vertex_groups[0].follow_surface = "Figure"
    groups_mod.get_addon_data(bpy.context.scene).object_group_1.name = "Figure"


def stand_up() -> None:
    """Turn the sheet upright, its pinned +Y edge on top."""
    cloth.rotation_euler = (math.radians(90.0), 0.0, 0.0)


def follow_armature() -> None:
    """Drive the sheet with a two-bone armature along its top edge."""
    bpy.ops.object.armature_add(location=(-1.0, 1.0, 1.2),
                                rotation=(0.0, math.radians(90.0), 0.0))
    rig = bpy.context.active_object
    rig.name = "Armature"
    bpy.ops.object.mode_set(mode="EDIT")
    bones = rig.data.edit_bones
    first = bones[0].name
    bones[first].head, bones[first].tail = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    second = bones.new("Tip")
    second.head, second.tail = (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)
    second.parent, second.use_connect = bones[first], True
    bpy.ops.object.mode_set(mode="OBJECT")
    for name, keep in ((first, lambda x: x < 0.0), ("Tip", lambda x: x >= 0.0)):
        cloth.vertex_groups.new(name=name).add(
            [v.index for v in cloth.data.vertices if keep(v.co.x)], 1.0, "REPLACE"
        )
    cloth.modifiers.new("Armature", "ARMATURE").object = rig
    bone = rig.pose.bones["Tip"]
    bone.rotation_mode = "XYZ"
    for frame, angle in ((1, 0.0), (60, 1.4)):
        bone.rotation_euler = (angle, 0.0, 0.0)
        bone.keyframe_insert("rotation_euler", frame=frame)

    scene = bpy.context.scene
    groups_mod.get_addon_data(scene).state.frame_count = 60
    scene.frame_set(scene.frame_start)
    errors: list = []
    entry = cap_ops._build_entry(scene, 0, 0, errors)
    ok, why = cap_ops._start_job(bpy.context, [entry])
    if not ok:
        raise RuntimeError(f"pin capture refused: {why} {errors}")
    for _ in range(5000):
        if not cap_ops._tick_job(bpy.context):
            break
    cap_ops._finalize_job(bpy.context)
    cap_ops._cleanup_after_job(bpy.context)
    scene.frame_set(30)


if VIEW == "rest":
    stand_up()
elif VIEW == "armature":
    follow_armature()
else:
    if VIEW == "operations":
        for kind in ("MOVE_BY", "SPIN"):
            bpy.ops.object.add_pin_operation(group_index=0, op_type=kind)
            if kind == "MOVE_BY":
                pin = group.pin_vertex_groups[0]
                pin.operations[0].delta = (0.0, 0.0, 0.5)
    # Off screen: a changing viewport pixel would widen a panel crop.
    cloth.location.x += 500.0
groups_mod.invalidate_overlays()
bpy.ops.object.select_all(action="DESELECT")
print(f"capture_pins: view {VIEW}")
