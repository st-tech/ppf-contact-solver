# File: scenarios/bl_mcp_curve_and_scan_guards.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# create_curve and scan_meshes: what they destroy, stamp and accept.
#
#   A. create_curve_keeps_a_same_name_mesh -- clear_existing=true on a name a
#      MESH object holds is refused naming the object, and the mesh object is
#      still there with its data.
#   B. create_curve_keeps_a_group_member -- the same for a CURVE object a
#      simulation group holds: refused, still present, still in the group.
#   C. create_curve_still_replaces_a_free_curve -- an unassigned curve of the
#      name is replaced, as before (the accept test).
#      The replaced curve's data is removed with it (no orphan datablock, the
#      new curve keeps the name). C2: clear_existing=false leaves the
#      same-name curve alone.
#   D. create_curve_bevel_depth_range -- negative, past 100 and NaN are
#      refused and create no builder; 0 and 100 are accepted.
#   E. scan_stamps_nothing -- scan_meshes on a mesh with no identifier leaves
#      it with none (and the call keeps reporting).
#   F. scan_wider_than_a_small_mesh_is_refused -- a threshold that reaches
#      every vertex of an 8 vertex cube is refused; a threshold that finds the
#      one seeded near-duplicate pair on it is accepted.
#
# No server, no solver, no transfer.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bh = __import__(pkg + ".mcp.blender_handlers", fromlist=["create_curve"])
    gh = __import__(pkg + ".mcp.handlers.group", fromlist=["create_group"])
    mc = __import__(pkg + ".mcp.handlers.mesh_cleaning", fromlist=["scan_meshes"])

    def new_mesh(name, coords, faces):
        me = bpy.data.meshes.new(name + "Mesh")
        obj = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(obj)
        me.from_pydata([tuple(c) for c in coords], [], [tuple(f) for f in faces])
        me.update()
        return obj

    def make_curve(name):
        bh.create_curve({"name": name})
        bh.add_curve_spline({"name": name, "points": [[0, 0, 0], [1, 0, 0]]})
        return bh.finalize_curve({"name": name})

    # A: a mesh object holding the name.
    quad = new_mesh("Held", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2, 3)])
    reply = bh.create_curve({"name": "Held"})
    still_held = bpy.data.objects.get("Held")
    dh.record("A_create_curve_keeps_a_same_name_mesh",
              reply.get("status") == "error" and "Held" in reply.get("message", "")
              and still_held is not None and still_held.type == "MESH"
              and len(still_held.data.vertices) == 4
              and "Held" not in bh._PENDING_CURVE_BUILDERS,
              {"reply": reply, "kept": still_held is not None})

    # B: a curve a ROD group holds.
    made = make_curve("Strand")
    group = gh.create_group({"name": "Rods", "type": "ROD"})["group_uuid"]
    added = gh.add_objects_to_group({"group_uuid": group, "object_names": ["Strand"]})
    held_before = [a.name for a in gh.get_active_group_by_uuid_helper(group).assigned_objects]
    strand = bpy.data.objects.get("Strand")
    reply = bh.create_curve({"name": "Strand"})
    held_after = [a.name for a in gh.get_active_group_by_uuid_helper(group).assigned_objects]
    dh.record("B_create_curve_keeps_a_group_member",
              added.get("status") == "success" and held_before == ["Strand"]
              and reply.get("status") == "error" and "Strand" in reply.get("message", "")
              and "group" in reply.get("message", "")
              and bpy.data.objects.get("Strand") is strand and held_after == ["Strand"],
              {"added": added.get("status"), "reply": reply, "after": held_after})

    # C: a free curve is replaced.
    make_curve("Free")
    free = bpy.data.objects.get("Free")
    curves_before = len(bpy.data.curves)
    reply = bh.create_curve({"name": "Free"})
    # The replaced curve's data goes with its object: the new one keeps the
    # name ("Free", not "Free.001") and no datablock is left behind.
    dh.record("C_create_curve_still_replaces_a_free_curve",
              reply.get("status") == "success" and bpy.data.objects.get("Free") is None
              and "Free" in bh._PENDING_CURVE_BUILDERS
              and len(bpy.data.curves) == curves_before
              and bpy.data.curves.get("Free") is not None
              and bpy.data.curves.get("Free.001") is None,
              {"reply": reply, "curves": sorted(c.name for c in bpy.data.curves)})

    # C2: clear_existing=false leaves the same-name curve where it is.
    make_curve("Kept")
    kept = bpy.data.objects.get("Kept")
    reply = bh.create_curve({"name": "Kept", "clear_existing": False})
    still = bpy.data.objects.get("Kept")
    dh.record("C2_create_curve_without_clear_existing_keeps_the_curve",
              reply.get("status") == "success" and still is kept
              and reply.get("clear_existing") is False,
              {"reply": reply, "kept": still is kept})

    # D: bevel_depth range.
    cases = {}
    for label, value in (("negative", -0.5), ("huge", 101.0), ("nan", float("nan"))):
        before = len(bpy.data.curves)
        reply = bh.create_curve({"name": "Bev" + label, "bevel_depth": value})
        cases[label] = (reply.get("status"), len(bpy.data.curves) - before,
                        "Bev" + label in bh._PENDING_CURVE_BUILDERS)
    good = {}
    for label, value in (("zero", 0.0), ("top", 100.0)):
        reply = bh.create_curve({"name": "Bev" + label, "bevel_depth": value})
        good[label] = reply.get("status")
    dh.record("D_create_curve_bevel_depth_range",
              all(c == ("error", 0, False) for c in cases.values())
              and good == {"zero": "success", "top": "success"},
              {"refused": cases, "accepted": good})

    # E: a scan stamps no identifier.
    plain = new_mesh("Plain", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2, 3)])
    keys_before = sorted(plain.keys())
    scan = mc.scan_meshes({"object_names": ["Plain"]})
    dh.record("E_scan_stamps_nothing",
              scan.get("status") == "success" and keys_before == []
              and sorted(plain.keys()) == [] and not plain.get("_solver_uuid"),
              {"scan": scan.get("status"), "keys": sorted(plain.keys())})

    # F: a small mesh.
    cube = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    small = new_mesh("Small", cube + [(1.0, 1.0, 1.00005)], faces)
    wide = mc.scan_meshes({"object_names": ["Small"], "merge_threshold": 10.0})
    fine = mc.scan_meshes({"object_names": ["Small"], "merge_threshold": 1e-4})
    near = (fine.get("reports") or [{}])[0].get("defects", {}).get("near_duplicates", {}).get("count", -1)
    dh.record("F_scan_wider_than_a_small_mesh_is_refused",
              wide.get("status") == "error" and "merge" in wide.get("message", "").lower()
              and fine.get("status") == "success" and near == 1,
              {"wide": wide.get("message", "")[:160], "fine": fine.get("status"), "near": near})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
