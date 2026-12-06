# File: scenarios/bl_pin_identity_after_rename.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Pins are named and written by their object's identity after that object is
# renamed and another object takes its old name, within one script.
#
# Background: a pin item stores its object's UUID and, for display, the
# object's name, which the add-on brings up to date when it next resolves the
# pin or sees the rename in a depsgraph update. Until then the stored name is
# the old one, and the scripting API took it for the object:
#
#   A. object_name_follows_rename: ``Pin.object_name`` answered the name
#      the proxy was made with. It now answers the object's name.
#   B. get_pins_follow_renamed_object: ``Group.get_pins`` made each proxy
#      from the stored name and looked the object up by it, so the proxy for
#      the renamed object's pin was bound to the object that took the old
#      name, and ``pull`` through it wrote that object's pin. It now lists the
#      pin under the object's name and writes the pin's own item.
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
    groups_mod = __import__(pkg + ".models.groups",
                            fromlist=["get_group_by_uuid"])
    uuid_reg = __import__(pkg + ".core.uuid_registry",
                          fromlist=["get_or_create_object_uuid"])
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

    cloth = make("IdentityPinCloth")
    decoy = make("IdentityPinDecoy")
    ctx.view_layer.update()
    group = solver_api.create_group("IdentityPinG", "SHELL")
    group.add(cloth.name, decoy.name)
    pin = group.create_pin(cloth.name, "Hem")
    group.create_pin(decoy.name, "Hem")
    item_group = groups_mod.get_group_by_uuid(ctx.scene, group.uuid)
    cloth_uid = uuid_reg.get_or_create_object_uuid(cloth)
    decoy_uid = uuid_reg.get_or_create_object_uuid(decoy)

    def item_of(uid):
        return next(i for i in item_group.pin_vertex_groups
                    if i.object_uuid == uid)

    decoy.name = "IdentityPinDecoyMoved"
    cloth.name = "IdentityPinClothMoved"
    decoy.name = "IdentityPinCloth"

    record("A_object_name_follows_rename",
           pin.object_name == cloth.name,
           {"object_name": pin.object_name, "object": cloth.name})

    # The cloth's pin was created first, so it is listed first.
    proxies = group.get_pins()
    names = [p.object_name for p in proxies]
    error = ""
    try:
        proxies[0].pull(strength=7.0)
    except Exception as exc:
        error = type(exc).__name__ + ": " + str(exc)
    cloth_pull = [bool(item_of(cloth_uid).use_pull),
                  round(float(item_of(cloth_uid).pull_strength), 3)]
    decoy_pull = bool(item_of(decoy_uid).use_pull)
    record("B_get_pins_follow_renamed_object",
           not error and names == [cloth.name, decoy.name]
           and cloth_pull == [True, 7.0] and decoy_pull is False,
           {"names": names, "error": error, "cloth_pin": cloth_pull,
            "decoy_pulled": decoy_pull})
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
