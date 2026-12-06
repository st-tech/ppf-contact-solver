# File: scenarios/bl_api_pin_animation_after_rename.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# ``Pin.set_animation`` writes the animation for the pin's own object after
# that object is renamed.
#
# Background: a ``Pin`` proxy finds its pin item by the object's UUID, which a
# rename does not change, but ``set_animation`` looked its mesh up by the name
# the proxy was created with. After a rename that name either named nothing,
# and the call was refused as "not a mesh", or named another mesh, which then
# received the cache while the renamed object's pin was marked captured.
#
#   A. animation_follows_renamed_object: the pinned mesh is renamed and a
#      second mesh with the same vertex group takes its old name. The call
#      succeeds, the renamed mesh holds the cache, and the other mesh holds
#      none.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    pc2 = __import__(pkg + ".core.pc2", fromlist=["has_pin_anim_pc2"])
    ctx = bpy.context

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    def make(name):
        me = bpy.data.meshes.new(name + "Mesh")
        me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
        me.update()
        ob = bpy.data.objects.new(name, me)
        ctx.collection.objects.link(ob)
        ob.vertex_groups.new(name="Hem").add([0], 1.0, "REPLACE")
        return ob

    cloth = make("RenamePinCloth")
    ctx.view_layer.update()
    group = solver_api.create_group("RenamePinG", "SHELL")
    group.add(cloth.name)
    pin = group.create_pin(cloth.name, "Hem")
    cloth.name = "RenamePinClothMoved"
    decoy = make("RenamePinCloth")
    ctx.view_layer.update()

    frames = [[tuple(v.co) for v in cloth.data.vertices]] * 3
    error = ""
    try:
        pin.set_animation(frames)
    except Exception as exc:
        error = type(exc).__name__ + ": " + str(exc)
    on_cloth = pc2.has_pin_anim_pc2(cloth, "Hem")
    on_decoy = pc2.has_pin_anim_pc2(decoy, "Hem")
    record("A_animation_follows_renamed_object",
           not error and on_cloth and not on_decoy,
           {"error": error, "renamed_object_has_cache": on_cloth,
            "other_object_has_cache": on_decoy})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
