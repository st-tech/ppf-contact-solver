# File: scenarios/bl_ambient_state_restored.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A control that changes the artist's ambient state for a moment (the mode of
# an Edit Mode session, the timeline's position) puts every part of it back,
# on every way out, a refusal included.
#
#   A. isolated_panel_keeps_edit_session / B. triangulate_panel_keeps_edit_session:
#      the Remove Isolated Vertices and Triangulate Faces buttons leave Edit
#      Mode to rewrite a mesh datablock. Three meshes were in ONE Edit Mode
#      session (two selected, one not); after the button, finished or refused,
#      all three are in Edit Mode again with the same selection and the same
#      active object. They used to leave the session in Object Mode, which the
#      tool of the same name (remove_isolated_static_vertices,
#      triangulate_degenerate_faces) never did.
#   C. refused_resolve_keeps_subframe: a Resolve Intersections the tool refuses
#      ("Nothing to resolve") read the starting frame and put back only the
#      WHOLE frame, so a timeline resting at 1.25 came back at 1.0.
#   D. mark_restores_subframe: core.frame_mark puts back the frame and the
#      subframe, and says whether the timeline is already there.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# headless-ok: modes and the frame are read from bpy data, no window needed.

_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    uuid_mod = __import__(pkg + ".core.uuid_registry",
                          fromlist=["get_or_create_object_uuid"])
    marks = __import__(pkg + ".core.frame_mark", fromlist=["frame_mark"])
    enc_mesh = __import__(pkg + ".core.encoder.mesh", fromlist=["evaluate_at_start_frame"])
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    dh.reset_scene_to_pinned_plane(name="AmbientBase")
    root = dh.configure_state(project_name="ambient_restored", frame_count=2)
    view_layer = bpy.context.view_layer
    scene = bpy.context.scene

    def leave_edit_mode():
        for o in list(view_layer.objects):
            if o.mode == "EDIT":
                view_layer.objects.active = o
                bpy.ops.object.mode_set(mode="OBJECT")

    def make(names, coords, faces):
        leave_edit_mode()
        objs = []
        for name in names:
            me = bpy.data.meshes.new(name + "Mesh")
            me.from_pydata(coords, [], faces)
            me.update()
            ob = bpy.data.objects.new(name, me)
            bpy.context.collection.objects.link(ob)
            objs.append(ob)
        view_layer.update()
        return objs

    def assign(group, objs):
        while len(group.assigned_objects):
            group.assigned_objects.remove(len(group.assigned_objects) - 1)
        for ob in objs:
            item = group.assigned_objects.add()
            item.name = ob.name
            item.uuid = uuid_mod.get_or_create_object_uuid(ob)

    def session(objs):
        # One Edit Mode session over all of objs, the last one not selected.
        for o in view_layer.objects:
            o.select_set(False)
        for o in objs:
            o.select_set(True)
        view_layer.objects.active = objs[0]
        bpy.ops.object.mode_set(mode="EDIT")
        objs[-1].select_set(False)

    def state(objs):
        return {"modes": [o.mode for o in objs],
                "sel": [o.select_get() for o in objs],
                "active": view_layer.objects.active.name}

    def call(fn):
        try:
            return repr(fn()), ""
        except Exception as exc:
            return "", type(exc).__name__ + ": " + str(exc)

    # A. Remove Isolated Vertices (finished, then refused).
    iso_co = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (5, 5, 5)]
    dh.api.solver.create_group("Colliders", "STATIC")
    group = root.object_group_0
    a, b, c = make(["IsoA", "IsoB", "IsoC"], iso_co, [(0, 1, 2)])
    assign(group, [a, b])
    session([a, b, c])
    want = state([a, b, c])
    status, error = call(lambda: bpy.ops.ssh.remove_isolated_vertices())
    got = state([a, b, c])
    dh.record("A_isolated_panel_keeps_edit_session",
              "FINISHED" in status and got == want and want["modes"] == ["EDIT"] * 3
              and len(a.data.vertices) == 3,
              {"status": status, "error": error, "want": want, "got": got,
               "verts": len(a.data.vertices)})
    # Nothing left to remove: the button answers cancelled, the session stays.
    want = state([a, b, c])
    status, error = call(lambda: bpy.ops.ssh.remove_isolated_vertices())
    got = state([a, b, c])
    dh.record("A2_isolated_panel_cancelled_keeps_edit_session",
              got == want and want["modes"] == ["EDIT"] * 3,
              {"status": status, "error": error, "want": want, "got": got})

    # B. Triangulate Faces (vertex 1 on the straight edge 0-2).
    quad_co = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0)]
    q = make(["QuadA", "QuadB", "QuadC"], quad_co, [(0, 1, 2, 3)])
    group.object_type = "SHELL"
    assign(group, q[:2])
    session(q)
    want = state(q)
    status, error = call(lambda: bpy.ops.ssh.triangulate_degenerate_faces())
    got = state(q)
    dh.record("B_triangulate_panel_keeps_edit_session",
              got == want and want["modes"] == ["EDIT"] * 3,
              {"status": status, "error": error, "want": want, "got": got})

    leave_edit_mode()

    # C. A refused Resolve Intersections leaves the timeline where it was.
    scene.frame_set(1, subframe=0.25)
    before = (scene.frame_current, scene.frame_subframe)
    state_data = groups.get_addon_data(scene).state
    with enc_mesh.evaluate_at_start_frame(bpy.context, state_data):
        pass
    after = (scene.frame_current, scene.frame_subframe)
    dh.record("C_start_frame_read_keeps_subframe", after == before,
              {"before": list(before), "after": list(after)})
    reg = __import__(pkg + ".mcp.decorators", fromlist=["x"]).get_handler_registry()
    scene.frame_set(1, subframe=0.25)
    reply = reg["resolve_intersections"]["func"]({"object_names": [a.name]})
    after_tool = (scene.frame_current, scene.frame_subframe)
    dh.record("C2_refused_resolve_keeps_subframe",
              reply.get("status") == "error" and after_tool == before,
              {"reply": str(reply)[:200], "after": list(after_tool)})

    # D. The mark.
    scene.frame_set(7, subframe=0.5)
    mark = marks.frame_mark(scene)
    scene.frame_set(3)
    moved = marks.at_mark(scene, mark)
    marks.restore_mark(scene, mark)
    dh.record("D_mark_restores_subframe",
              mark == (7, 0.5) and not moved and marks.at_mark(scene, mark)
              and scene.frame_subframe == 0.5,
              {"mark": list(mark), "now": [scene.frame_current, scene.frame_subframe]})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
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
