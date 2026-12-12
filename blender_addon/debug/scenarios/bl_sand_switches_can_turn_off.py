# File: scenarios/bl_sand_switches_can_turn_off.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A SAND group that holds Allow Existing Intersections or Allow Rest Proximity
# on can turn it off, in the panel and over MCP.
#
# Background: a SAND group is never offered either checkbox, and the build
# refuses a SAND group that carries one on ("Turn it off on this group"). A
# group switched to SAND while it held one on (or one a paste or an older file
# brought) therefore could not be built, and nothing could clear the switch:
# the panel did not draw it, set_group_material_properties refused the name for
# a SAND group, and get_group_material_properties did not list it.
#
#   A. report_lists_a_switch_that_is_on -- the report of a SAND group lists
#      each of the two switches that is on, with its value, and lists neither
#      once they are off.
#   B. turning_one_on_is_refused -- writing true is refused by name and
#      writes nothing.
#   C. turning_one_off_is_accepted -- writing false is accepted and the
#      property reads False from Blender.
#   D. clean_sand_group_still_refuses_the_name -- with the switch off, a SAND
#      group refuses the name as before.
#   E. panel_draws_a_switch_that_is_on -- the Allow Intersections box draws
#      each of the two checkboxes on the SOLID group (where it is always
#      drawn) and, once the group is SAND, exactly while it is on.
#   F. lock_description_names_load_profile -- set_group_material_locks says
#      load_profile keeps a locked value (it does, and reports 'kept_locked').
#
# Pure UI scenario: no server, no solver, no transfer.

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

SWITCHES = ("allow_existing_intersection", "allow_rest_proximity")


class Layout:
    # A recording stand-in for a bpy UILayout: the property names drawn.

    def __init__(self, sink):
        self.sink = sink
        self.enabled = True
        self.active = True
        self.alert = False

    def __getattr__(self, name):
        raise AttributeError(name)

    def box(self, **kw):
        return Layout(self.sink)

    row = column = split = box

    def label(self, *a, **kw):
        pass

    def prop(self, owner, name, **kw):
        self.sink.append(name)

    def template_list(self, *a, **kw):
        pass

    def operator(self, *a, **kw):
        return type("Op", (), {})()


try:
    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="SandSwitchMesh")
    root = dh.configure_state(project_name="sand_switches", frame_count=4)
    handlers = __import__(pkg + ".mcp.handlers.group", fromlist=["create_group"])
    panels = __import__(pkg + ".ui.dynamics.panels",
                        fromlist=["_draw_intersection_allowances"])

    made = handlers.create_group({"name": "Grains", "type": "SOLID"})
    uuid = made["group_uuid"]
    group = handlers.get_active_group_by_uuid_helper(uuid)

    def write(values):
        return handlers.set_group_material_properties(
            {"group_uuid": uuid, "properties": values})

    def listed():
        report = handlers.get_group_material_properties({"group_uuid": uuid})
        return sorted(n for n in SWITCHES if n in report.get("properties", {}))

    def drawn():
        sink = []
        panels._draw_intersection_allowances(Layout(sink), group, 0)
        return sorted(n for n in SWITCHES if n in sink)

    # The group holds both on while it is a SOLID group, and is then switched.
    first = write({n: True for n in SWITCHES})
    solid_draws = drawn()
    group.object_type = "SAND"

    report = handlers.get_group_material_properties({"group_uuid": uuid})
    values = {n: report["properties"][n]["value"]
              for n in SWITCHES if n in report.get("properties", {})}
    dh.record("A_report_lists_a_switch_that_is_on",
              first.get("status") == "success" and values == {n: True for n in SWITCHES},
              {"first": first.get("status"), "listed": values})

    refused = write({"allow_existing_intersection": True})
    dh.record("B_turning_one_on_is_refused",
              refused.get("status") == "error"
              and "allow_existing_intersection" in refused.get("message", "")
              and group.allow_existing_intersection is True,
              {"reply": refused, "held": group.allow_existing_intersection})

    dh.record("E_panel_draws_a_switch_that_is_on",
              solid_draws == sorted(SWITCHES) and drawn() == sorted(SWITCHES),
              {"solid": solid_draws, "sand": drawn()})

    done = write({"allow_existing_intersection": False})
    after_one = (group.allow_existing_intersection, group.allow_rest_proximity)
    done_two = write({"allow_rest_proximity": False})
    after_two = (group.allow_existing_intersection, group.allow_rest_proximity)
    dh.record("C_turning_one_off_is_accepted",
              done.get("status") == "success" and after_one == (False, True)
              and done_two.get("status") == "success"
              and after_two == (False, False) and listed() == [],
              {"one": done.get("status"), "after_one": after_one,
               "two": done_two.get("status"), "after_two": after_two,
               "listed": listed()})

    again = write({"allow_existing_intersection": False})
    dh.record("D_clean_sand_group_still_refuses_the_name",
              again.get("status") == "error"
              and "Invalid properties for SAND" in again.get("message", "")
              and drawn() == [],
              {"reply": again.get("message", "")[:120], "drawn": drawn()})

    from_doc = (handlers.set_group_material_locks.__doc__
                or getattr(handlers.set_group_material_locks, "_original_func",
                           handlers.set_group_material_locks).__doc__ or "")
    dh.record("F_lock_description_names_load_profile",
              "load_profile" in from_doc and "does not honor" not in from_doc
              and "not honor" not in " ".join(from_doc.split()),
              {"doc": " ".join(from_doc.split())[:400]})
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
