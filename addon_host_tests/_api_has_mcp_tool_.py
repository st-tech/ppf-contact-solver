# File: addon_host_tests/_api_has_mcp_tool_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every function of the scripting API (the @blender_api methods of
# blender_addon/ops/api) names the MCP tool that does the same job and how the
# two share code, or the reason no tool does it. A tool and the API function
# that do one job must not disagree, and the way to keep them from it is one
# function under both, so the table below says which kind of sharing each
# entry has and the test reads the method's source to find it:
#
#   handler   the method calls the tool's own body (_handler_result(mod.tool)
#             or an operator generated from it)
#   mutation  the method and the tool both call core.mutation
#   twin      the method has its own code and the tool its own: the parity
#             scenario bl_api_mcp_parity or a named one measures the pair
#   read      a read of what the tool reports
#   tool_calls_api  the tool calls the method
#   excluded  no tool, with the reason
#
# A new API function that is in no row, a row whose function is gone, a
# tool that is not one, and a "handler" row whose method does not call that
# tool each fail, so the list cannot go stale and a method cannot quietly grow
# its own copy of a tool's rules.
#
#   python -m pytest addon_host_tests/_api_has_mcp_tool_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "blender_addon" / "ops" / "api"
MCP = ROOT / "blender_addon" / "mcp"

# "Class.method": (kind, tool or None, note)
ROWS = {
    # --- Solver ---
    "_Solver.create_group": ("handler", "create_group", ""),
    "_Solver.get_group": ("read", "get_group", ""),
    "_Solver.get_groups": ("read", "get_active_groups", ""),
    "_Solver.delete_all_groups": ("handler", "delete_all_groups", "operator"),
    "_Solver.clear": ("tool_calls_api", "clear_solver", ""),
    "_Solver.set_force_field_targets": ("handler", "set_force_field_targets", ""),
    "_Solver.get_force_field_targets": ("read", "get_force_field_settings", "script_groups, fields[].groups"),
    "_Solver.get_force_fields": ("read", "get_force_field_settings", "fields"),
    "_Solver.get_force_field_builtins": ("read", "get_force_field_settings", "script_builtins"),
    "_Solver.check_force_field_script": ("twin", "check_force_field_script", "waits for the answer; refuses the same cases"),
    "_Solver.create_curve": ("twin", "create_curve", "the tool calls the builder, which holds the name rule (pass 47)"),
    "_Solver.snap": ("mutation", "snap_to_vertices", ""),
    "_Solver.scan_meshes": ("handler", "scan_meshes", ""),
    "_Solver.merge_by_distance": ("handler", "merge_by_distance", ""),
    "_Solver.remove_loose_vertices": ("handler", "remove_loose_vertices", ""),
    "_Solver.dissolve_degenerate_faces": ("handler", "dissolve_degenerate_faces", ""),
    "_Solver.delete_duplicate_faces": ("handler", "delete_duplicate_faces", ""),
    "_Solver.triangulate_for_solver": ("handler", "triangulate_for_solver", ""),
    "_Solver.recalculate_normals_outside": ("handler", "recalculate_normals_outside", ""),
    "_Solver.symmetric_triangulate": ("handler", "symmetric_triangulate", ""),
    "_Solver.resolve_intersections": ("handler", "resolve_intersections", ""),
    "_Solver.resolve_all_intersections": ("handler", "resolve_all_intersections", ""),
    "_Solver.convert_to_particle_mesh": ("handler", "convert_to_particle_mesh", ""),
    "_Solver.add_merge_pair": ("mutation", "add_merge_pair", ""),
    "_Solver.remove_merge_pair": ("mutation", "remove_merge_pair", ""),
    "_Solver.get_merge_pairs": ("read", "list_merge_pairs", ""),
    "_Solver.clear_merge_pairs": ("mutation", "clear_merge_pairs", ""),
    "_Solver.get_edge_run": ("handler", "get_edge_run", ""),
    "_Solver.check_start_pose": ("handler", "check_start_pose", ""),
    "_Solver.sew_seam": ("handler", "sew_seam", ""),
    "_Solver.flatten_to_pattern": ("handler", "flatten_to_pattern", ""),
    "_Solver.set_merge_pair_properties": ("handler", "set_merge_pair_properties", ""),
    "_Solver.get_seams": ("handler", "list_seams", ""),
    "_Solver.add_stitch_line": ("handler", "add_stitch_line", ""),
    "_Solver.set_stitch_line": ("handler", "set_stitch_line", ""),
    "_Solver.remove_stitch_line": ("handler", "remove_stitch_line", ""),
    "_Solver.get_stitch_lines": ("handler", "list_stitch_lines", ""),
    "_Solver.refine_shells": ("handler", "refine_shells", ""),
    "_Solver.restore_original_meshes": ("handler", "restore_original_meshes", ""),
    "_Solver.add_rest_angle_map": ("handler", "add_rest_angle_map", ""),
    "_Solver.set_rest_angle_map": ("handler", "set_rest_angle_map", ""),
    "_Solver.key_rest_angle_map": ("handler", "key_rest_angle_map", ""),
    "_Solver.remove_rest_angle_map": ("handler", "remove_rest_angle_map", ""),
    "_Solver.get_rest_angle_maps": ("handler", "list_rest_angle_maps", ""),
    "_Solver.remove_seam": ("handler", "remove_seam", ""),
    "_Solver.update_seam": ("handler", "update_seam", ""),
    "_Solver.set_fold_lines": ("handler", "set_fold_lines", ""),
    "_Solver.get_fold_lines": ("handler", "list_fold_lines", ""),
    "_Solver.rebuild_seams": ("handler", "rebuild_seams", ""),
    "_Solver.suggest_seams": ("handler", "suggest_seams", ""),
    "_Solver.bring_pieces_together": ("handler", "bring_pieces_together", ""),
    "_Solver.arrange_on": ("handler", "arrange_on", ""),
    "_Solver.add_finished_view": ("handler", "add_finished_view", ""),
    "_Solver.remove_finished_view": ("handler", "remove_finished_view", ""),
    "_Solver.fasten": ("handler", "fasten", ""),
    "_Solver.unfasten": ("handler", "unfasten", ""),
    "_Solver.get_fastened": ("handler", "list_fastened", ""),
    "_Solver.bar_tack": ("handler", "bar_tack", ""),
    "_Solver.buttonhole": ("handler", "buttonhole", ""),
    "_Solver.topstitch": ("handler", "topstitch", ""),
    "_Solver.turn_edge": ("handler", "turn_edge", ""),
    "_Solver.get_turned_edges": ("handler", "list_turned_edges", ""),
    "_Solver.tack": ("handler", "tack", ""),
    "_Solver.add_fluid_sim": ("handler", "add_fluid_sim", ""),
    "_Solver.set_fluid_sim": ("handler", "set_fluid_sim", ""),
    "_Solver.remove_fluid_sim": ("handler", "remove_fluid_sim", ""),
    "_Solver.get_fluid_sims": ("handler", "list_fluid_sims", ""),
    "_Solver.set_fluid_emitter": ("handler", "set_fluid_emitter", ""),
    "_Solver.add_air_nozzle": ("handler", "add_air_nozzle", ""),
    "_Solver.aim_air_nozzle": ("handler", "aim_air_nozzle", ""),
    "_Solver.resize_air_nozzle": ("handler", "resize_air_nozzle", ""),
    "_Solver.remove_fluid_emitter": ("handler", "remove_fluid_emitter", ""),
    "_Solver.remove_tack": ("handler", "remove_tack", ""),
    "_Solver.start_from_frame": ("handler", "start_from_frame", ""),
    "_Solver.list_started_pieces": ("read", "get_group_objects", "start_frame"),
    "_Solver.back_to_first_start": ("handler", "back_to_first_start", ""),
    "_Solver.hold_edge": ("handler", "hold_edge", ""),
    "_Solver.release_edge": ("handler", "release_edge", ""),
    "_Solver.get_held_edges": ("handler", "list_held_edges", ""),
    "_Solver.get_tacks": ("handler", "list_tacks", ""),
    "_Solver.add_wall": ("mutation", "add_invisible_wall", ""),
    "_Solver.add_sphere": ("mutation", "add_invisible_sphere", ""),
    "_Solver.get_invisible_colliders": ("read", "list_invisible_colliders", ""),
    "_Solver.clear_invisible_colliders": ("mutation", "clear_invisible_colliders", ""),
    "_Solver.recapture_all_deformations": ("handler", "recapture_all_deformations", ""),
    "_Solver.clear_all_deformations": ("handler", "clear_all_deformations", ""),
    "_Solver.is_capture_running": ("read", "get_modal_job_status", ""),
    "_Solver.export_usd": ("handler", "export_usd", ""),
    "_Solver.export_alembic": ("handler", "export_alembic", ""),
    "_Solver.get_unexportable_curves": ("read", "get_fetch_status", "unexportable_curves"),
    # --- Group ---
    "_Group.uuid": ("read", "get_group", ""),
    "_Group.name": ("read", "get_group", ""),
    "_Group.slot": ("read", "get_group", ""),
    "_Group.type": ("read", "get_group", ""),
    "_Group.param": ("twin", "set_group_material_properties", "padlock, keyframe and withdrawn-enum refusals shared; range and greyed-field refusals deliberately not (see api_parity.md)"),
    "_Group.set_overlay_color": ("handler", "set_group_overlay_color", ""),
    "_Group.add": ("handler", "add_objects_to_group", "operator"),
    "_Group.remove": ("handler", "remove_object_from_group", "operator"),
    "_Group.set_velocity": ("handler", "add_velocity_keyframe", ""),
    "_Group.set_hinge": ("handler", "set_pdrd_hinge", ""),
    "_Group.create_pin": ("handler", "add_pin_vertex_group", ""),
    "_Group.get_pins": ("read", "list_pins", ""),
    "_Group.delete": ("handler", "delete_group", "operator"),
    # --- Pin ---
    "_Pin.object_name": ("read", "list_pins", ""),
    "_Pin.vertex_group_name": ("read", "list_pins", ""),
    "_Pin.pull": ("twin", "set_pin_settings", "use_pull and pull_strength; the rigid refusal is one shared function"),
    "_Pin.spin": ("handler", "add_pin_operation", ""),
    "_Pin.scale": ("handler", "add_pin_operation", ""),
    "_Pin.torque": ("handler", "add_pin_operation", ""),
    "_Pin.move_by": ("handler", "add_pin_operation", ""),
    "_Pin.set_animation": ("twin", "set_pin_animation", "both call write_pin_animation"),
    "_Pin.follow_surface": ("handler", "set_pin_settings", "follow_surface"),
    "_Pin.stop_following": ("handler", "set_pin_settings", "follow_surface, empty"),
    "_Pin.unpin": ("twin", "set_pin_settings", "use_pin_duration and pin_duration"),
    "_Pin.delete": ("twin", "remove_pin_vertex_group", "both remove the list entry"),
    # --- Invisible colliders ---
    "_InvisibleWallBuilder.param": ("twin", "set_collider_properties", ""),
    "_InvisibleWallBuilder.time": ("twin", "add_collider_keyframe", "a cursor, no write"),
    "_InvisibleWallBuilder.hold": ("twin", "add_collider_keyframe", "use_hold"),
    "_InvisibleWallBuilder.move_to": ("twin", "add_collider_keyframe", "a position omitted takes the previous keyframe's, not the collider's own: the chain's meaning"),
    "_InvisibleWallBuilder.move_by": ("twin", "add_collider_keyframe", "relative to the previous keyframe: no tool argument"),
    "_InvisibleWallBuilder.delete": ("twin", "remove_invisible_collider", ""),
    "_InvisibleSphereBuilder.param": ("twin", "set_collider_properties", ""),
    "_InvisibleSphereBuilder.invert": ("twin", "set_collider_properties", "invert"),
    "_InvisibleSphereBuilder.hemisphere": ("twin", "set_collider_properties", "hemisphere"),
    "_InvisibleSphereBuilder.time": ("twin", "add_collider_keyframe", "a cursor, no write"),
    "_InvisibleSphereBuilder.hold": ("twin", "add_collider_keyframe", "use_hold"),
    "_InvisibleSphereBuilder.move_to": ("twin", "add_collider_keyframe", "see the wall's"),
    "_InvisibleSphereBuilder.radius": ("twin", "add_collider_keyframe", "see the wall's"),
    "_InvisibleSphereBuilder.transform_to": ("twin", "add_collider_keyframe", "see the wall's"),
    "_InvisibleSphereBuilder.delete": ("twin", "remove_invisible_collider", ""),
    # --- Curve builder ---
    "_CurveBuilder.name": ("read", "create_curve", "curve_name"),
    "_CurveBuilder.add_spline": ("twin", "add_curve_spline", "the tool calls the builder, which refuses the points"),
    "_CurveBuilder.set_material": ("twin", "set_curve_material", "the tool checks the index, then calls the builder"),
    "_CurveBuilder.finalize": ("twin", "finalize_curve", "the tool calls the builder"),
    # --- Dynamic parameters ---
    "_DynParamBuilder.time": ("twin", "add_dynamic_param_keyframe", "a cursor, no write"),
    "_DynParamBuilder.hold": ("handler", "add_dynamic_param_keyframe", ""),
    "_DynParamBuilder.change": ("handler", "add_dynamic_param_keyframe", ""),
    "_DynParamBuilder.clear": ("twin", "remove_dynamic_param", ""),
    "_SceneProxy.dyn": ("twin", "add_dynamic_param", "the builder adds the entry when the first keyframe needs it"),
}

_KINDS = {"handler", "mutation", "twin", "read", "tool_calls_api", "excluded"}


def _tools() -> set[str]:
    found = set()
    paths = sorted((MCP / "handlers").glob("*.py")) + [MCP / "blender_handlers.py"]
    for path in paths:
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef):
                for decorator in node.decorator_list:
                    called = decorator.func if isinstance(decorator, ast.Call) else decorator
                    if getattr(called, "id", "").endswith("_handler"):
                        found.add(node.name)
    return found


def _is_api(decorators) -> bool:
    names = {ast.unparse(d) for d in decorators}
    return "blender_api" in names


def _api_methods() -> dict[str, str]:
    """``{"Class.method": source}`` of every public @blender_api method, with
    the source of the class's private helpers it calls appended."""
    found = {}
    for path in sorted(API.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for cls in ast.parse(text).body:
            if not (isinstance(cls, ast.ClassDef) and _is_api(cls.decorator_list)):
                continue
            private = {
                node.name: ast.get_source_segment(text, node) or ""
                for node in cls.body
                if isinstance(node, ast.FunctionDef) and node.name.startswith("_")
            }
            for node in cls.body:
                if (isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
                        and _is_api(node.decorator_list)):
                    source = ast.get_source_segment(text, node) or ""
                    for helper, helper_source in private.items():
                        if f"self.{helper}(" in source:
                            source += "\n" + helper_source
                    found[f"{cls.name}.{node.name}"] = source
    return found


def test_every_api_function_has_a_row():
    methods = _api_methods()
    assert set(methods) - set(ROWS) == set(), (
        "an API function with no row: name the MCP tool that does its job, "
        f"or the reason none does: {sorted(set(methods) - set(ROWS))}"
    )
    assert set(ROWS) - set(methods) == set(), (
        f"a row for an API function that is gone: {sorted(set(ROWS) - set(methods))}"
    )


def test_rows_name_real_tools_and_reasons():
    tools = _tools()
    for name, (kind, tool, note) in ROWS.items():
        assert kind in _KINDS, name
        if kind == "excluded":
            assert tool is None and note, f"{name}: an exclusion needs its reason"
        else:
            assert tool in tools, f"{name}: {tool!r} is not an MCP tool"


def _calls_attribute(source: str, attr: str) -> bool:
    """Whether *source* spells ``.attr`` in code: a comment or a docstring that
    names the tool does not call it."""
    import io
    import tokenize

    tokens = [
        t for t in tokenize.generate_tokens(io.StringIO(source).readline)
        if t.type not in (tokenize.COMMENT, tokenize.STRING)
    ]
    return any(
        a.string == "." and b.type == tokenize.NAME and b.string == attr
        for a, b in zip(tokens, tokens[1:])
    )


def test_handler_rows_call_the_tools_own_body():
    methods = _api_methods()
    for name, (kind, tool, _note) in ROWS.items():
        if kind == "handler":
            assert _calls_attribute(methods[name], tool), (
                f"{name} is listed as sharing {tool}'s body, and its source "
                "does not call it"
            )
        elif kind == "mutation":
            assert "mutation." in methods[name], (
                f"{name} is listed as sharing core.mutation with {tool}"
            )


def test_pin_and_dyn_methods_do_not_write_what_the_tool_validates():
    """The methods that delegate hold no copy of the tool's checks, and the
    ones that wrote a keyframe or an operation first and refused later are
    gone: a call to ``.add(`` on a keyframe or operation collection belongs to
    the tool."""
    text = (API / "pin.py").read_text(encoding="utf-8")
    assert "operations.add()" not in text
    text = (API / "dynamics.py").read_text(encoding="utf-8")
    assert "keyframes.add()" not in text.split("class _SceneProxy")[0].split(
        "def _add_keyframe")[1]


def test_api_starts_no_timer_and_no_thread():
    """Nothing in the API module starts a timer or a thread that would outlive
    an add-on reload or a file load and write into the next file; the timers
    its docstrings show are the script's own, registered non-persistent."""
    for path in sorted(API.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                called = ast.unparse(node.func)
                assert "timers.register" not in called, f"{path.name}: {called}"
                assert "Thread" not in called, f"{path.name}: {called}"
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
                assert "threading" not in names, f"{path.name} imports threading"
