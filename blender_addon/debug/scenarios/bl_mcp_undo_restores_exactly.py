# File: scenarios/bl_mcp_undo_restores_exactly.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Ctrl+Z after an MCP call or a panel button brings back exactly the state
# before it, the viewport overlay included, and a refused call leaves nothing
# behind for an undo to miss.
#
#   A. pin_overlay_redrawn_after_undo: remove a pin over MCP, undo, and the
#      overlay draws the pin again; redo, and it is gone. The overlay's cache
#      key held the scene's overlay_version, which is saved in the file: the
#      undo wound it back and the bump that follows landed on the number the
#      pinless state had been drawn at, so the dots stayed off.
#   B. refused_add_keeps_identifiers: add_objects_to_group refused for a mesh
#      a SAND group does not take leaves that mesh without an identifier. The
#      call stamped it while checking it and left no undo step to take the
#      stamp back.
#   C. panel_writers_are_one_step: Pick from Selection (snap object), Pick and
#      Clear Reference Object, Use Filename and Clear Log Path each leave
#      one undo step, which takes back what they wrote and nothing before it.
#      They wrote the file and declared no UNDO, so Ctrl+Z after them took
#      back the user's previous edit and kept theirs.
#   D. snap_pick_first_press: Pick from Selection on a mesh never picked
#      before is accepted the first time. It stamped the mesh, then refused it
#      for having had no identifier, and accepted the second press.
#   E. refused_pick_writes_nothing: a Pick Reference Object refused for the
#      wrong topology leaves the picked object without an identifier.
#      (A panel refusal leaves no undo step either.)
#   F. undo_between_encode_stages_stops_them: Transfer and Run encode the
#      scene in stages, one per timer tick, and the interface runs between
#      them; an undo there put back another state of the scene, so the
#      geometry of one went out with the parameters and topology record of
#      the other. The next stage now stops the job and says why.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS runners block loopback HTTP to Blender's in-process MCP server.
PLATFORMS = ("linux", "win32")

# Undo history and viewport drawing, which a background Blender has neither
# of.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def module(name):
    return __import__(pkg + "." + name, fromlist=["_"])


window = bpy.context.window_manager.windows[0]


def in_window():
    return bpy.context.temp_override(window=window)


def push(message="rig"):
    with in_window():
        bpy.ops.ed.undo_push(message=message)


def undo():
    with in_window():
        bpy.ops.ed.undo()


def redo():
    with in_window():
        bpy.ops.ed.redo()


def scene():
    return window.scene


def state():
    return module("models.groups").get_addon_data(scene()).state


def obj(name):
    return bpy.data.objects[name]


def stamp(name):
    return obj(name).get("_solver_uuid")


def mesh(name, verts, faces, loc=(0.0, 0.0, 0.0)):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    scene().collection.objects.link(ob)
    return ob


def grid(name, z):
    verts = [(x * 0.5, y * 0.5, 0.0) for y in range(3) for x in range(3)]
    faces = [(y * 3 + x, y * 3 + x + 1, y * 3 + x + 4, y * 3 + x + 3)
             for y in range(2) for x in range(2)]
    return mesh(name, verts, faces, (0.0, 0.0, z))


def pin_dots():
    for area in window.screen.areas:
        area.tag_redraw()
    with in_window():
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
    return len(module("ui.dynamics.overlay")._overlay_cache["pin_data"])


def kept_mark(mark):
    return scene().get("rig_mark") == mark


try:
    with in_window():
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    port, _ = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    counter = {"id": 100}

    def call(tool, /, **args):
        counter["id"] += 1
        envelope, _ = mcp_call(pkg, url, "tools/call",
                               {"name": tool, "arguments": args},
                               request_id=counter["id"], timeout=60.0)
        payload = mcp_tool_payload(envelope)
        return payload if payload else envelope

    grid("Cloth", 0.0)
    grid("Copy", 1.0)
    for name, x in (("Tri", 3.0), ("Odd", 5.0)):
        mesh(name, [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)], (x, 0.0, 0.0))
    push("fixture")

    # ----- A -----------------------------------------------------------
    shell = call("create_group", name="Shell", type="SHELL")["group_uuid"]
    call("add_objects_to_group", group_uuid=shell, object_names=["Cloth"])
    call("create_vertex_group", object_name="Cloth", name="hold", indices=[0, 1, 2])
    call("add_pin_vertex_group", group_uuid=shell,
         vertex_group_identifier="[Cloth][hold]")
    drawn = [pin_dots()]
    push("before the call")
    version = state().overlay_version
    removed = call("remove_pin_vertex_group", group_uuid=shell,
                   vertex_group_identifier="[Cloth][hold]")
    # A call that bumps the version once, as most do: the undo winds it back
    # to the number before and bumps it, onto this one.
    state().overlay_version = version + 1
    drawn.append(pin_dots())
    undo()
    drawn.append(pin_dots())
    redo()
    drawn.append(pin_dots())
    mcp_check(result, "A_pin_overlay_redrawn_after_undo",
              removed.get("status") == "success" and drawn == [3, 0, 3, 0],
              {"dots before, after, undone, redone": drawn, "reply": removed})

    # ----- B -----------------------------------------------------------
    sand = call("create_group", name="Sand", type="SAND")["group_uuid"]
    before = stamp("Tri")
    refused = call("add_objects_to_group", group_uuid=sand, object_names=["Tri"])
    mcp_check(result, "B_refused_add_keeps_identifiers",
              refused.get("status") == "error" and before is None
              and stamp("Tri") is None,
              {"reply": refused, "before": before, "after": stamp("Tri")})

    # ----- C, D --------------------------------------------------------
    def select(name):
        for ob in scene().objects:
            ob.select_set(ob.name == name)
        bpy.context.view_layer.objects.active = obj(name)

    def press(idname, **props):
        area, name = idname.split(".")
        with in_window():
            # The third argument asks for the undo step the button leaves.
            try:
                return getattr(getattr(bpy.ops, area), name)(
                    "EXEC_DEFAULT", True, **props)
            except RuntimeError as exc:
                # An ERROR report: the button refused.
                return {"CANCELLED", str(exc)[:80]}

    marks = {"n": 0}

    def one_step(label, read, idname, **props):
        # (pressed, wrote, undone to the value before, kept the mark, redone)
        marks["n"] += 1
        scene()["rig_mark"] = marks["n"]
        push("mark")
        value = read()
        pressed = press(idname, **props)
        after = read()
        undo()
        back = read()
        mark = kept_mark(marks["n"])
        redo()
        return label, (pressed == {"FINISHED"}, after != value, back == value,
                       mark, read() == after)

    rows = []
    select("Copy")
    first = press("object.pick_snap_object", target="A")
    picked = state().snap_object_a == stamp("Copy")
    state().snap_object_a = "NONE"
    push("cleared")
    select("Tri")
    rows.append(one_step("pick_snap_object", lambda: (state().snap_object_a,
                                                      stamp("Tri")),
                         "object.pick_snap_object", target="B"))
    state().log_file_path = "/tmp/rig.log"
    push("log path")
    rows.append(one_step("clear_log_path", lambda: state().log_file_path,
                         "debug.clear_log_path"))
    state().project_name = "rig_project"
    push("project")
    rows.append(one_step("project_name_from_file", lambda: state().project_name,
                         "main.project_name_from_file"))
    call("set_group_material_properties", group_uuid=shell,
         properties={"bend_rest_angle_source": "FROM_REFERENCE"})
    cloth_uuid = stamp("Cloth")
    index = module("models.groups").get_group_slot_index(scene(), shell)

    def assigned():
        for group in module("models.groups").iterate_active_object_groups(scene()):
            for item in group.assigned_objects:
                if item.uuid == cloth_uuid:
                    return item.bend_ref_uuid
        return "missing"

    select("Odd")
    refused_pick = press("object.pick_bend_reference", group_index=index,
                         object_uuid=cloth_uuid)
    select("Copy")
    rows.append(one_step("pick_bend_reference", assigned,
                         "object.pick_bend_reference", group_index=index,
                         object_uuid=cloth_uuid))
    rows.append(one_step("clear_bend_reference", assigned,
                         "object.clear_bend_reference", group_index=index,
                         object_uuid=cloth_uuid))
    wrong = {label: row for label, row in rows if row != (True,) * 5}
    mcp_check(result, "C_panel_writers_are_one_step", not wrong,
              {"rows (pressed, wrote, undone, kept mark, redone)": rows})
    mcp_check(result, "D_snap_pick_first_press",
              first == {"FINISHED"} and picked,
              {"first press": first, "picked": picked})
    mcp_check(result, "E_refused_pick_writes_nothing",
              "CANCELLED" in refused_pick and stamp("Odd") is None,
              {"refused": refused_pick, "Odd": stamp("Odd")})

    # ----- F -----------------------------------------------------------
    async_op = module("core.async_op")

    class Staged:
        # The staged-modal machinery of Transfer and Run, without the modal.
        _timer = None
        _run = _watch = None
        _slice_ended = 0.0

        def __init__(self):
            self.reports, self.ran = [], []

        def report(self, kind, text):
            self.reports.append(text)

        def setup_modal(self, context):
            pass

        _stage_owner = None
        _end_stages = async_op.AsyncOperator._end_stages
        cleanup_modal = async_op.AsyncOperator.cleanup_modal

    op = Staged()
    cloth = obj("Cloth")
    cloth.location.x = 0.5
    push("moved")
    with in_window():
        async_op.AsyncOperator.start_stages(op, bpy.context, [
            ("geometry", lambda c: op.ran.append(round(cloth.location.x, 3))),
            ("parameters", lambda c: op.ran.append(round(obj("Cloth").location.x, 3))),
        ])
        first_tick = async_op.AsyncOperator._run_stage_tick(op, bpy.context)
    undo()
    with in_window():
        second_tick = async_op.AsyncOperator._run_stage_tick(op, bpy.context)
    op._end_stages()
    mcp_check(result, "F_undo_between_encode_stages_stops_them",
              first_tick == {"PASS_THROUGH"} and second_tick == {"CANCELLED"}
              and op.ran == [0.5] and any("undo" in t for t in op.reports),
              {"ticks": (first_tick, second_tick), "ran": op.ran,
               "reports": op.reports})
    module("mcp.mcp_server").stop_mcp_server()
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
