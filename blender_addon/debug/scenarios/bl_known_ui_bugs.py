# File: scenarios/bl_known_ui_bugs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A set of panel and tool defects, each checked on a real scene.
#
#   A. triangulate_writes_all_or_nothing: Triangulate Faces over two meshes
#      that fails on the second leaves the first as it was, and splits both
#      when nothing fails.
#   B. static_op_reorder_redraws: moving a static or a pin operation bumps the
#      overlay version.
#   C. preset_picker_resets_after_failure: a material preset whose apply
#      raises leaves the picker on NONE.
#   D. pin_operators_refuse_like_tools: the pin buttons refuse on a STATIC
#      group, and on a PDRD group what a rigid pin cannot take.
#   E. removal_keeps_selected_row: removing an earlier object from a group leaves
#      the list selection on the row it was on.
#   F. reports_stay_in_their_scene: violation and exemption records are of the
#      scene that was bound, not of another one shown afterwards.
#   G. rename_after_membership_edit: a pin follows its vertex group through an
#      assign and then a rename.
#   H. repeat_is_not_a_stale_dialog: a dialog operator run again by Repeat
#      Last, which hands it the first run's properties, is not refused.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)

    def mod(name, *names):
        return __import__(pkg + "." + name, fromlist=list(names) or ["_"])

    uuid_mod = mod("core.uuid_registry")
    cleanup = mod("ui.geometry_cleanup_ops")
    client = mod("core.client")
    presets = mod("core.material_presets")
    group_ops = mod("mcp.handlers.group")

    dh.reset_scene_to_pinned_plane(name="KnownBase")
    root = dh.configure_state(project_name="known_ui_bugs", frame_count=2)
    view_layer = bpy.context.view_layer

    def make(name, coords, faces):
        me = bpy.data.meshes.new(name + "Mesh")
        me.from_pydata(coords, [], faces)
        me.update()
        ob = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(ob)
        view_layer.update()
        return ob

    def assign(group, objs):
        for ob in objs:
            item = group.assigned_objects.add()
            item.name = ob.name
            item.uuid = uuid_mod.get_or_create_object_uuid(ob)

    def call(fn):
        try:
            return repr(fn()), ""
        except Exception as exc:
            return "", type(exc).__name__ + ": " + str(exc)

    def version():
        return root.state.overlay_version

    # -- A. Vertex 1 sits on the straight edge from vertex 0 to vertex 2.
    quad_co = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0)]
    dh.api.solver.create_group("Cloth", "SHELL")
    shell = root.object_group_0
    quads = [make(n, quad_co, [(0, 1, 2, 3)]) for n in ("QuadA", "QuadB")]
    assign(shell, quads)
    real = cleanup.triangulate_degenerate_faces
    seen = []

    def second_fails(obj, found=None, staged=None):
        seen.append(obj.name)
        if len(seen) == 2:
            raise RuntimeError("injected")
        return real(obj, found=found, staged=staged)

    cleanup.triangulate_degenerate_faces = second_fails
    try:
        _, error = call(lambda: bpy.ops.ssh.triangulate_degenerate_faces())
    finally:
        cleanup.triangulate_degenerate_faces = real
    failed = [len(o.data.polygons) for o in quads]
    call(lambda: bpy.ops.ssh.triangulate_degenerate_faces())
    done = [len(o.data.polygons) for o in quads]
    dh.record("A_triangulate_writes_all_or_nothing",
              "injected" in error and failed == [1, 1] and done == [2, 2],
              {"error": error, "after_failure": failed, "after_success": done})

    # -- C.
    name = next(item[0] for item in presets.get_preset_items("SHELL")
                if item[0] != "NONE")
    real_apply = presets.apply_material_preset

    def raising(*_):
        raise RuntimeError("injected")

    presets.apply_material_preset = raising
    try:
        call(lambda: setattr(shell, "material_preset_selection", name))
    finally:
        presets.apply_material_preset = real_apply
    dh.record("C_preset_picker_resets_after_failure",
              shell.material_preset_selection == "NONE",
              {"picker": shell.material_preset_selection, "preset": name})

    # -- G. Pin, assign, rename.
    cloth = make("Pinned", [(0, 0, 3), (1, 0, 3), (1, 1, 3), (0, 1, 3)],
                 [(0, 1, 2, 3)])
    assign(shell, [cloth])
    vg = cloth.vertex_groups.new(name="hold")
    vg.add([0], 1.0, "REPLACE")
    view_layer.update()
    pin = shell.pin_vertex_groups.add()
    pin.name = "[Pinned][hold]"
    pin.object_uuid = uuid_mod.get_object_uuid(cloth)
    shell.pin_vertex_groups_index = 0
    pin.vg_hash = str(uuid_mod.compute_vg_hash(cloth, "hold"))
    vg.add([1, 2], 1.0, "REPLACE")
    view_layer.update()
    uuid_mod.refresh_edited_pin_hashes()
    vg.name = "kept"
    view_layer.update()
    uuid_mod.resolve_pin(pin)
    dh.record("G_rename_after_membership_edit",
              pin.name.endswith("[kept]"),
              {"pin": pin.name})

    # The assign and the rename both made while the object is in Edit Mode.
    view_layer.objects.active = cloth
    for o in view_layer.objects:
        o.select_set(o is cloth)
    cloth.vertex_groups.active_index = vg.index
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.object.vertex_group_assign()
    view_layer.update()
    uuid_mod.refresh_edited_pin_hashes()
    cloth.vertex_groups["kept"].name = "edited"
    bpy.ops.object.mode_set(mode="OBJECT")
    view_layer.update()
    uuid_mod.resolve_pin(pin)
    dh.record("G_rename_after_assign_in_edit_mode",
              pin.name.endswith("[edited]"), {"pin": pin.name})

    # -- D and B.
    pins_before = len(shell.pin_vertex_groups)
    bpy.ops.object.add_pin_operation(group_index=0, op_type="MOVE_BY")
    bpy.ops.object.add_pin_operation(group_index=0, op_type="SPIN")
    before = version()
    bpy.ops.object.move_pin_operation(group_index=0, direction=1)
    pin_bumped = version() > before

    shell.object_type = "PDRD"
    ops_before = len(shell.pin_vertex_groups[0].operations)
    _, rigid_op = call(lambda: bpy.ops.object.add_pin_operation(
        group_index=0, op_type="SCALE"))
    _, rigid_key = call(lambda: bpy.ops.object.make_pin_keyframe(group_index=0))
    ops_after = len(shell.pin_vertex_groups[0].operations)
    dh.api.solver.create_group("Wall", "STATIC")
    static = root.object_group_1
    static.pin_vertex_groups.add().name = "[Pinned][edited]"
    static.pin_vertex_groups_index = 0
    _, static_op = call(lambda: bpy.ops.object.add_pin_operation(
        group_index=1, op_type="MOVE_BY"))
    _, static_key = call(lambda: bpy.ops.object.make_pin_keyframe(group_index=1))
    dh.record("D_pin_operators_refuse_like_tools",
              "PDRD" in rigid_op and "PDRD" in rigid_key
              and "STATIC" in static_op and "STATIC" in static_key
              and ops_after == ops_before
              and len(static.pin_vertex_groups[0].operations) == 0,
              {"rigid_op": rigid_op, "rigid_key": rigid_key,
               "static_op": static_op, "static_key": static_key,
               "pins_before": pins_before})

    wall = make("WallMesh", [(0, 0, -3), (1, 0, -3), (1, 1, -3)], [(0, 1, 2)])
    assign(static, [wall])
    static.assigned_objects_index = 0
    bpy.ops.object.add_static_op(group_index=1, op_type="MOVE_BY")
    bpy.ops.object.add_static_op(group_index=1, op_type="SPIN")
    before = version()
    bpy.ops.object.move_static_op(group_index=1, direction=1)
    dh.record("B_reorder_redraws", pin_bumped and version() > before,
              {"pin": pin_bumped, "static": [before, version()]})

    # -- E. Three objects, the last selected, the first removed by the tool.
    dh.api.solver.create_group("Rows", "SHELL")
    rows = root.object_group_2
    objs = [make("Row%d" % i, [(i, 5, 0), (i + 0.5, 5, 0), (i, 6, 0)],
                 [(0, 1, 2)]) for i in range(3)]
    assign(rows, objs)
    rows.assigned_objects_index = 2
    rep = group_ops.remove_object_from_group(
        {"group_uuid": rows.uuid, "object_name": "Row0"})
    index = rows.assigned_objects_index
    dh.record("E_removal_keeps_selected_row",
              rep.get("status") == "success" and index == 1
              and rows.assigned_objects[index].uuid
              == uuid_mod.get_object_uuid(objs[2]),
              {"reply": rep, "index": index})

    # -- H.
    utils = mod("ui.dynamics.utils", "dialog_target_changed")
    reported = []
    op = type("Op", (), {})()
    op.opened_for = "one"
    op.report = lambda level, text: reported.append(text)
    op.options = type("Options", (), {})()
    op.options.is_repeat_last = op.options.is_repeat = False
    stale = utils.dialog_target_changed(op, "two")
    op.options.is_repeat_last = True
    repeated = utils.dialog_target_changed(op, "two")
    dh.record("H_repeat_is_not_a_stale_dialog",
              stale and not repeated and len(reported) == 1,
              {"stale": stale, "repeated": repeated, "reported": reported})

    # -- F.
    first = bpy.context.scene
    second = bpy.data.scenes.new("Other")
    client.bind_report_scene(first)
    here, there = client.reports_describe(first), client.reports_describe(second)
    client.forget_report_scene()
    taken = client.reports_describe(second)
    client.forget_report_scene()
    bpy.data.scenes.remove(second)
    dh.record("F_reports_stay_in_their_scene",
              here and not there and taken,
              {"here": here, "there": there, "unbound": taken})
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
