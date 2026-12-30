# File: scenarios/bl_list_buttons_follow_poll.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Behavior guard for Remove and move buttons that stayed lit when they could
# not act. The panel draws each list's buttons through a recording layout, and
# a button is read as lit only when it and every container above it is enabled.
#
#   A. empty_lists_grey_every_button: with every list empty, no Remove, move
#      up or move down button is lit.
#   B. one_row_lists_lit_remove_only: with one row selected, Remove is lit and
#      the two move buttons are grey.
#   C. two_row_lists_follow_position: with two rows, the top row can only move
#      down and the bottom row only up.
#
#   D. force_field_groups_remove_follows_row: the group list of a force field
#      (the script's and a field object's) draws Remove grey while it is empty
#      or no row is selected, and lit on a selected row.
#
# Lists drawn: material maps (and their samples), velocity keyframes, collision
# windows, static ops, pin vertex groups, pin operations (PDRD pins) and force
# field groups.
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


class Fake:
    # A layout that records operators. Anything else it is asked to draw is
    # accepted and ignored.
    def __init__(self, parent=None, log=None):
        self.enabled = True
        self.parent = parent
        self.log = log if log is not None else []

    def lit(self):
        node = self
        while node is not None:
            if not node.enabled:
                return False
            node = node.parent
        return True

    def _child(self, *a, **k):
        return Fake(self, self.log)

    row = column = box = split = grid_flow = column_flow = _child

    def operator(self, idname, *a, **k):
        entry = types_ns(idname=idname, lit=self.lit())
        self.log.append(entry)
        return entry

    def operator_menu_enum(self, idname, *a, **k):
        return self.operator(idname)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: types_ns()


import types
types_ns = types.SimpleNamespace

BUTTONS = {
    "object.ppf_remove_material_map": "remove",
    "object.ppf_remove_material_map_sample": "remove",
    "object.remove_velocity_keyframe": "remove",
    "object.remove_collision_window": "remove",
    "object.remove_static_op": "remove",
    "object.move_static_op": "move",
    "object.move_pin_vertex_group": "move",
    "object.remove_pin_operation": "remove",
    "object.move_pin_operation": "move",
    "scene.force_field_remove_group": "remove",
}


def drawn(fn, *args):
    layout = Fake()
    fn(layout, *args)
    out = []
    for entry in layout.log:
        kind = BUTTONS.get(entry.idname)
        if kind:
            out.append((entry.idname, kind, getattr(entry, "direction", 0), entry.lit))
    return out


try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    panels = __import__(pkg + ".ui.dynamics.panels", fromlist=["x"])
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.active_object
    cube.name = "ListCube"
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.active_object.name = "PinCube"

    def group_of(kind, member):
        grp = solver_api.create_group("List" + kind, kind)
        grp.add(member)
        root = groups_mod.get_addon_data(bpy.context.scene)
        for i in range(32):
            g = getattr(root, "object_group_" + str(i), None)
            if g is not None and g.uuid == grp.uuid:
                return g, i
        raise AssertionError("group not found")

    pdrd, pdrd_i = group_of("PDRD", "PinCube")
    shell, shell_i = group_of("SHELL", cube.name)
    shell.assigned_objects_index = 0
    assigned = shell.assigned_objects[0]

    def draw_all(rows):
        # Reset every list to *rows* entries, selecting the row *pick*.
        def fill(coll, n):
            while len(coll) > n:
                coll.remove(len(coll) - 1)
            while len(coll) < n:
                coll.add()
        fill(shell.material_maps, rows)
        shell.material_maps_index = rows - 1 if rows else 0
        for m in shell.material_maps:
            fill(m.samples, rows)
            m.samples_index = rows - 1 if rows else 0
        fill(assigned.velocity_keyframes, rows)
        assigned.velocity_keyframes_index = rows - 1 if rows else 0
        fill(assigned.collision_windows, rows)
        assigned.collision_windows_index = rows - 1 if rows else 0
        fill(assigned.static_ops, rows)
        assigned.static_ops_index = rows - 1 if rows else 0
        fill(pdrd.pin_vertex_groups, rows)
        pdrd.pin_vertex_groups_index = rows - 1 if rows else 0
        for pin in pdrd.pin_vertex_groups:
            fill(pin.operations, rows)
            pin.operations_index = rows - 1 if rows else 0
        found = []
        found += drawn(panels._draw_pdrd_pins, pdrd, pdrd_i, bpy.context)
        found += drawn(panels._draw_material_maps, shell, shell_i)
        found += drawn(panels._draw_velocity_keyframes, shell, shell_i)
        shell.use_collision_windows = True
        found += drawn(panels._draw_collision_windows, shell, shell_i)
        found += drawn(panels._draw_static_ops, shell, shell_i)
        return found

    # The force field group lists, the script's and a field object's.
    targets = __import__(pkg + ".models.force_field_targets", fromlist=["x"])
    state = groups_mod.get_addon_data(bpy.context.scene).state
    bpy.ops.object.effector_add(type="WIND")
    field = bpy.context.active_object
    state.force_field_script_all = False
    targets.set_targets(bpy.context.scene, state, field, [shell.uuid])

    def remove_buttons(source, rows, pick):
        _, coll, owner, index_attr = targets.source_view(state, source)
        coll.clear()
        for _ in range(rows):
            coll.add()
        setattr(owner, index_attr, pick)
        name = source if source == targets.SCRIPT else source.name
        return [on for _, _, _, on in drawn(
            panels._draw_force_field_targets, bpy.context, state, source, name)]

    seen = {}
    for label, source in (("script", targets.SCRIPT), ("object", field)):
        seen[label] = [remove_buttons(source, 0, 0), remove_buttons(source, 1, -1),
                       remove_buttons(source, 2, 1)]
    record("D_force_field_groups_remove_follows_row",
           all(v == [[False], [False], [True]] for v in seen.values()), seen)

    def lit(found, kind, direction=None):
        return [(n, d) for n, k, d, on in found if k == kind and on
                and (direction is None or d == direction)]

    empty = draw_all(0)
    record("A_empty_lists_grey_every_button",
           len(empty) >= 5 and not [e for e in empty if e[3]], {"drawn": empty})
    one = draw_all(1)
    record("B_one_row_lists_lit_remove_only",
           len(lit(one, "remove")) == len([e for e in one if e[1] == "remove"]) > 0
           and not lit(one, "move"), {"drawn": one})
    two = draw_all(2)
    # The selected row is the bottom one: up is lit, down is grey.
    ups = [e for e in two if e[1] == "move" and e[2] == -1]
    downs = [e for e in two if e[1] == "move" and e[2] == 1]
    record("C_two_row_lists_follow_position",
           ups and downs and all(e[3] for e in ups) and not any(e[3] for e in downs),
           {"drawn": two})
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
