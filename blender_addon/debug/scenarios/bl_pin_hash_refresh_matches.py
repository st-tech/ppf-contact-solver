# File: scenarios/bl_pin_hash_refresh_matches.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The content hashes the refresh after an edit writes are those of
# ``compute_vg_hash``, which reads one group at a time: for an empty group, one
# vertex, all of them, two pins on one mesh, a vertex in several groups, a mesh
# longer than one slice, a mesh open in Edit Mode, and a mesh in the pins of
# two scenes. A pin whose group is gone keeps its hash, and an object still
# within its quiet time is left alone.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def scenario():
    import bmesh

    dh = DriverHelpers(pkg, result)
    registry = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
    layer = bpy.context.view_layer
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")

    def grid(name, side, groups):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=side, y_subdivisions=side)
        obj = bpy.context.active_object
        obj.name = name
        for group, members in groups.items():
            obj.vertex_groups.new(name=group).add(members, 1.0, "REPLACE")
        cloth.add(obj.name)
        for group in groups:
            cloth.create_pin(obj.name, group)
        return obj

    small = grid("Small", 4, {"one": [3], "all": list(range(25)),
                              "some": [0, 3, 7]})
    large = grid("Large", 100, {"odd": list(range(1, 10201, 2)),
                                "last": [10200]})
    other = grid("Other", 4, {"kept": [1, 2]})

    def pins():
        return {(p.object_uuid, dh.groups.decode_vertex_group_identifier(p.name)[1]): p
                for g in dh.groups.iterate_object_groups(bpy.context.scene)
                for p in g.pin_vertex_groups}

    def pin(obj, group):
        return pins()[(registry.get_object_uuid(obj), group)]

    def spoil():
        for p in pins().values():
            p.vg_hash = "12345"

    def touch(*objs):
        layer.update()
        registry._edited_members.clear()
        for obj in objs:
            obj.data.update_tag()
        layer.update()

    def compare(obj):
        got = {g.name: pin(obj, g.name).vg_hash for g in obj.vertex_groups}
        want = {g.name: str(registry.compute_vg_hash(obj, g.name))
                for g in obj.vertex_groups}
        return got == want, {"got": got, "want": want}

    spoil()
    touch(small, large)
    noted = len(registry._edited_members)
    registry.refresh_edited_pin_hashes()
    ok_small, small_seen = compare(small)
    ok_large, large_seen = compare(large)
    dh.record("A_each_group_as_read_alone",
              noted == 2 and ok_small and ok_large and not registry._edited_members,
              {"noted": noted, "small": small_seen, "large": large_seen})
    dh.record("B_an_object_not_edited_is_left", pin(other, "kept").vg_hash == "12345",
              {"hash": pin(other, "kept").vg_hash})

    small.vertex_groups["all"].remove(list(range(25)))
    layer.update()
    registry.refresh_edited_pin_hashes()
    ok, seen = compare(small)
    dh.record("C_an_emptied_group", ok and pin(small, "all").vg_hash == "0", seen)

    spoil()
    touch(small)
    registry.refresh_edited_pin_hashes(quiet_for=1000.0)
    dh.record("D_within_the_quiet_time",
              pin(small, "one").vg_hash == "12345"
              and len(registry._edited_members) == 1,
              {"hash": pin(small, "one").vg_hash})
    registry._edited_members.clear()

    # The edit session is ahead of the mesh data-block.
    layer.objects.active = large
    bpy.ops.object.mode_set(mode="EDIT")
    session = bmesh.from_edit_mesh(large.data)
    weights = session.verts.layers.deform.verify()
    session.verts.ensure_lookup_table()
    odd = large.vertex_groups["odd"].index
    for at in range(1, 9000, 2):
        del session.verts[at][weights][odd]
    bmesh.update_edit_mesh(large.data)
    registry._edited_members.clear()
    registry._edited_members[registry.get_object_uuid(large)] = 0.0
    registry.refresh_edited_pin_hashes()
    in_edit = {n: pin(large, n).vg_hash for n in ("odd", "last")}
    bpy.ops.object.mode_set(mode="OBJECT")
    ok, seen = compare(large)
    dh.record("E_the_edit_session_is_read",
              in_edit == seen["want"], dict(seen, in_edit=in_edit))

    # A pin whose group is gone, beside one that is not.
    spoil()
    with registry.settled():
        small.vertex_groups.remove(small.vertex_groups["some"])
        registry._edited_members.clear()
        registry._edited_members[registry.get_object_uuid(small)] = 0.0
        registry.refresh_edited_pin_hashes()
        dh.record("F_a_group_that_is_gone",
                  pin(small, "some").vg_hash == "12345"
                  and pin(small, "one").vg_hash
                  == str(registry.compute_vg_hash(small, "one"))
                  and not registry._edited_members,
                  {"some": pin(small, "some").vg_hash,
                   "one": pin(small, "one").vg_hash})

    # The same object in the pins of a second scene.
    first = bpy.context.scene
    bpy.ops.scene.new(type="LINK_COPY")
    second = bpy.context.scene
    for scene in (first, second):
        for g in dh.groups.iterate_object_groups(scene):
            for p in g.pin_vertex_groups:
                p.vg_hash = "12345"
    registry._edited_members.clear()
    registry._edited_members[registry.get_object_uuid(large)] = 0.0
    registry.refresh_edited_pin_hashes()
    want = str(registry.compute_vg_hash(large, "odd"))
    uid = registry.get_object_uuid(large)
    found = [p.vg_hash for s in (first, second)
             for g in dh.groups.iterate_object_groups(s)
             for p in g.pin_vertex_groups
             if p.object_uuid == uid and p.name.endswith("[odd]")]
    dh.record("G_the_pins_of_every_scene", found == [want, want],
              {"found": found, "want": want})


try:
    scenario()
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
