# File: scenarios/bl_mcp_argument_checks.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An MCP argument of the wrong type, or a number that is not finite, is
# refused before anything is written; a curve call that cannot succeed leaves
# what it would have replaced.
#
#   A. wrong_types_write_nothing: a string for a list of names, fractions and
#      booleans for vertex indices, an object for a name.
#   B. right_types_still_work: the same calls with well-typed values,
#      including an integer where a float is expected, a whole float where an
#      integer is expected, an empty list and weight 0.
#   C. non_finite_numbers_write_nothing: "nan" and "inf" strings, and the
#      JSON spellings NaN, Infinity and 1e999.
#   D. a_bad_curve_dimension_keeps_the_object: create_curve over an existing
#      name with dimensions Blender does not have.
#   E. a_pending_curve_does_not_outlive_its_file: a builder opened before a
#      file is opened is gone after it, and says to create it again.
#   F. unstorable_text_writes_nothing: a NUL character, where Blender cuts a
#      string (naming another object), and a lone surrogate, which it raises
#      on after the writes before it. Over MCP the transport refuses the
#      lone surrogate before any handler (it is not Unicode text).
#   G. an_integer_past_32_bits_writes_nothing: a checkpoint list holding one
#      keeps the list it was to replace; the 32-bit maximum is read, and
#      refused by the handler by that number as past the timeline's last
#      frame, which is taken.
#   H. a_name_blender_would_cut_is_refused: a vertex group, a curve and a
#      curve material longer than their fields; one byte shorter is taken.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS runners block loopback HTTP to Blender's in-process MCP server, so the
# rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [100]


def call(name, arguments):
    # The payload of the reply, or the JSON-RPC error, either way with a status.
    _rid[0] += 1
    envelope, response = mcp_call(
        pkg, url, "tools/call", {"name": name, "arguments": arguments},
        request_id=_rid[0])
    if "error" in envelope:
        return {"status": "error", "message": envelope["error"].get("message", "")}
    return mcp_tool_payload(envelope)


def triangle(name):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def memberships(name):
    obj = bpy.data.objects[name]
    return {g.name: [v.index for v in obj.data.vertices
                     if any(e.group == g.index for e in v.groups)]
            for g in obj.vertex_groups}


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    call("clear_solver", {})
    for name in ("a", "b", "Q"):
        triangle(name)
    root = __import__(pkg + ".models.groups",
                      fromlist=["get_addon_data"]).get_addon_data(bpy.context.scene)
    group_uuid = call("create_group", {})["group_uuid"]
    group = root.object_group_0

    # ----- A --------------------------------------------------------
    replies = [
        call("add_objects_to_group", {"group_uuid": group_uuid, "object_names": "ab"}),
        call("create_vertex_group",
             {"object_name": "Q", "name": "frac", "indices": [0.9, 1.7]}),
        call("create_vertex_group",
             {"object_name": "Q", "name": "flags", "indices": [True, "2"]}),
        call("create_vertex_group",
             {"object_name": "Q", "name": {"a": 1}, "indices": [0]}),
    ]
    mcp_check(result, "A_wrong_types_write_nothing",
              all(x.get("status") == "error" for x in replies)
              and len(group.assigned_objects) == 0 and memberships("Q") == {},
              {"replies": replies, "assigned": len(group.assigned_objects),
               "groups": memberships("Q")})

    # ----- B --------------------------------------------------------
    replies = [
        call("add_objects_to_group",
             {"group_uuid": group_uuid, "object_names": ["a", "b"]}),
        call("create_vertex_group",
             {"object_name": "Q", "name": "good", "indices": [0, 2.0], "weight": 0}),
        call("create_vertex_group",
             {"object_name": "Q", "name": "none", "indices": []}),
    ]
    got = memberships("Q")
    mcp_check(result, "B_right_types_still_work",
              replies[0].get("status") == "success"
              and replies[1].get("status") == "success"
              and sorted(o.name for o in group.assigned_objects) == ["a", "b"]
              and got.get("good") == [0, 2],
              {"replies": replies, "groups": got,
               "assigned": [o.name for o in group.assigned_objects]})

    # ----- C --------------------------------------------------------
    colliders = len(root.state.invisible_colliders)
    density = group.solid_density
    replies = [
        call("add_invisible_sphere", {"position": ["nan", 0, 0], "radius": 1.0}),
        call("add_invisible_sphere", {"position": [0, 0, 0], "radius": "inf"}),
    ]
    raw = {}
    for spelling in ("NaN", "Infinity", "-Infinity", "1e999"):
        body, headers = mcp_build(
            "tools/call",
            {"name": "set_group_material_properties",
             "arguments": {"group_uuid": group_uuid,
                           "properties": {"solid_density": 1234567}}}, 900)
        data = json.dumps(body).replace("1234567", spelling).encode("utf-8")
        request = urllib.request.Request(url, data=data, method="POST", headers=headers)
        box = {}

        def send(request=request, box=box):
            try:
                with urllib.request.urlopen(request, timeout=8) as response:
                    box.update(status=response.status, body=response.read().decode())
            except urllib.error.HTTPError as error:
                box.update(status=error.code, body=error.read().decode())

        thread = threading.Thread(target=send, daemon=True)
        thread.start()
        deadline = time.time() + 10
        process = __import__(pkg + ".mcp.task_system",
                             fromlist=["process_mcp_tasks"]).process_mcp_tasks
        while thread.is_alive() and time.time() < deadline:
            process()
            time.sleep(0.02)
        raw[spelling] = box
    mcp_check(result, "C_non_finite_numbers_write_nothing",
              all(x.get("status") == "error" for x in replies)
              and len(root.state.invisible_colliders) == colliders
              and all(x.get("status") == 400 for x in raw.values())
              and group.solid_density == density,
              {"replies": replies, "raw": raw, "density": [density, group.solid_density],
               "colliders": [colliders, len(root.state.invisible_colliders)]})

    # ----- D --------------------------------------------------------
    kept = triangle("keep")
    reply = call("create_curve", {"name": "keep", "dimensions": "4D"})
    survived = "keep" in bpy.data.objects and bpy.data.objects["keep"].type == "MESH"
    flat = call("create_curve", {"name": "flat", "dimensions": "2D"})
    mcp_check(result, "D_a_bad_curve_dimension_keeps_the_object",
              reply.get("status") == "error" and survived
              and flat.get("status") == "success" and flat.get("dimensions") == "2D",
              {"reply": reply, "survived": survived, "accepted": flat})

    # ----- F --------------------------------------------------------
    before = (len(root.object_group_0.assigned_objects), group.name,
              sum(1 for g in range(32)
                  if getattr(root, "object_group_%d" % g).active))
    triangle("c")
    replies = {
        "nul_object": call("add_objects_to_group",
                           {"group_uuid": group_uuid,
                            "object_names": ["c\u0000junk"]}),
        "nul_rename": call("rename_group",
                           {"group_uuid": group_uuid, "name": "\u0000z"}),
        "surrogate": call("create_group", {"name": "a\ud800b"}),
        "curve": call("create_curve", {"name": "a\ud800b"}),
        "key": call("set_group_material_properties",
                    {"group_uuid": group_uuid,
                     "properties": {"solid_density\u0000x": 5.0}}),
    }
    after = (len(group.assigned_objects), group.name,
             sum(1 for g in range(32)
                 if getattr(root, "object_group_%d" % g).active))
    accepted = call("rename_group", {"group_uuid": group_uuid,
                                     "name": "\u5e03 \U0001f9f5"})
    mcp_check(result, "F_unstorable_text_writes_nothing",
              # A lone surrogate is refused by the transport (-32600, no id)
              # before any handler: the message is not Unicode text. NUL is
              # text, refused by the argument check that names it.
              all(x.get("status") == "error" and (
                  "not Unicode text" in x.get("message", "")
                  if k in ("surrogate", "curve") else "Parameter" in x.get("message", ""))
                  for k, x in replies.items())
              and after == before
              and accepted.get("status") == "success"
              and group.name == "\u5e03 \U0001f9f5",
              {"replies": replies, "before": before, "after": after,
               "accepted": accepted})

    # ----- G --------------------------------------------------------
    call("set_save_checkpoint_frames", {"frames": [4, 9]})
    huge = call("set_save_checkpoint_frames", {"frames": [5, 2**31]})
    kept = [i.frame for i in root.state.save_checkpoint_frames]
    # The 32-bit maximum passes the integer check and reaches the handler,
    # which refuses it as past the timeline's last frame by that number; the
    # last frame the timeline holds is taken.
    extreme = call("set_save_checkpoint_frames", {"frames": [2**31 - 1]})
    kept_extreme = [i.frame for i in root.state.save_checkpoint_frames]
    edge = call("set_save_checkpoint_frames", {"frames": [1048574]})
    mcp_check(result, "G_an_integer_past_32_bits_writes_nothing",
              huge.get("status") == "error"
              and "2147483647" in huge.get("message", "") and kept == [4, 9]
              and extreme.get("status") == "error"
              and "Checkpoint frame 2147483647" in extreme.get("message", "")
              and kept_extreme == [4, 9]
              and edge.get("status") == "success"
              and [i.frame for i in root.state.save_checkpoint_frames]
              == [1048574],
              {"huge": huge, "kept": kept, "extreme": extreme,
               "kept_extreme": kept_extreme, "edge": edge})
    call("clear_save_checkpoint_frames", {})

    # ----- H --------------------------------------------------------
    vg_before = sorted(memberships("Q"))
    long_group = call("create_vertex_group",
                      {"object_name": "Q", "name": "v" * 64, "indices": [1]})
    fits = call("create_vertex_group",
                {"object_name": "Q", "name": "v" * 63, "indices": [1]})
    long_curve = call("create_curve", {"name": "c" * 256})
    call("create_curve", {"name": "k" * 255})
    call("add_curve_spline",
         {"name": "k" * 255, "points": [[0, 0, 0], [1, 0, 0]]})
    materials = len(bpy.data.materials)
    long_material = call("set_curve_material",
                         {"name": "k" * 255, "spline_index": 0,
                          "material_name": "m" * 256, "create_if_missing": True})
    none_made = len(bpy.data.materials) == materials
    fit_material = call("set_curve_material",
                        {"name": "k" * 255, "spline_index": 0,
                         "material_name": "m" * 255, "create_if_missing": True})
    mcp_check(result, "H_a_name_blender_would_cut_is_refused",
              all(x.get("status") == "error" and "bytes" in x.get("message", "")
                  for x in (long_group, long_curve, long_material))
              and none_made
              and fits.get("status") == "success"
              and sorted(memberships("Q")) == sorted(vg_before + ["v" * 63])
              and fit_material.get("status") == "success"
              and "m" * 255 in bpy.data.materials,
              {"long_group": long_group, "long_curve": long_curve,
               "long_material": long_material, "fits": fits.get("status"),
               "fit_material": fit_material.get("status"),
               "groups": sorted(memberships("Q"))})

    # ----- E --------------------------------------------------------
    path = os.path.join(tempfile.mkdtemp(), "blank.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    call("create_curve", {"name": "Pending"})
    bpy.ops.wm.open_mainfile(filepath=path)
    reply = call("add_curve_spline",
                 {"name": "Pending", "points": [[0, 0, 0], [1, 0, 0]]})
    mcp_check(result, "E_a_pending_curve_does_not_outlive_its_file",
              reply.get("status") == "error"
              and "create_curve" in reply.get("message", "")
              and "removed" not in reply.get("message", ""),
              {"reply": reply})
    mcp_mod.stop_mcp_server()
except BaseException as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
