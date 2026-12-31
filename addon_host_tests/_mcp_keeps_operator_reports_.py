# File: addon_host_tests/_mcp_keeps_operator_reports_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A tool that runs a button's operator drops what the operator reports at
# WARNING or INFO: ``bpy.ops`` hands back a status set only. Each such report
# either reaches the reply (the operator reports it through ``told`` and the
# tool listens with ``hearing``) or is named below with why the reply
# need not carry it. A new report, or a tool running a new operator, fails
# here until it is one or the other.

import ast
import re

from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1] / "blender_addon"
_SKIP = {"debug", "tests", "proofs", "__pycache__", "wheels"}
_SELF_NAMES = {"self", "operator", "op", "reporter"}


def _trees():
    return {
        path.relative_to(ADDON_ROOT).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
        for path in sorted(ADDON_ROOT.rglob("*.py"))
        if not _SKIP & set(path.relative_to(ADDON_ROOT).parts[:-1])
    }


def _name(node):
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", None)


TREES = _trees()
FUNCTIONS: dict = {}
CLASSES: dict = {}
OPERATORS: dict = {}
MODULE_OF: dict = {}
IMPORTED: dict = {}
for _module_name, _tree in TREES.items():
    for _node in ast.walk(_tree):
        if isinstance(_node, ast.FunctionDef):
            FUNCTIONS.setdefault(_node.name, []).append(_node)
            MODULE_OF[id(_node)] = _module_name
        if isinstance(_node, ast.ImportFrom):
            IMPORTED.setdefault(_module_name, set()).update(
                alias.asname or alias.name for alias in _node.names)
        if isinstance(_node, ast.ClassDef):
            CLASSES.setdefault(_node.name, []).append(_node)
            for _line in _node.body:
                if (isinstance(_line, ast.Assign)
                        and isinstance(_line.value, ast.Constant)
                        and any(_name(t) == "bl_idname" for t in _line.targets)):
                    OPERATORS[_line.value.value] = _node


def _methods(cls, found):
    for line in cls.body:
        if isinstance(line, ast.FunctionDef):
            found.setdefault(line.name, line)
    for base in cls.bases:
        for parent in CLASSES.get(_name(base), []):
            _methods(parent, found)
    return found


def _text(node):
    """The literal of a report's message, or its source when it is built."""
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and _name(child.func) == "iface_" and child.args \
                and isinstance(child.args[0], ast.Constant):
            return child.args[0].value
    return ast.unparse(node)


def _called(call, caller):
    """The module functions *call*, made inside *caller*, can name."""
    name = _name(call.func)
    found = FUNCTIONS.get(name, [])
    if not isinstance(call.func, ast.Name):
        receiver = _name(call.func.value)
        if receiver and receiver.lstrip("_")[:1].isupper():
            # ``SomeClass.method(self, ...)``: that class's method only.
            return [_methods(cls, {})[name] for cls in CLASSES.get(receiver, [])
                    if name in _methods(cls, {})]
        return found
    module = MODULE_OF.get(id(caller))
    here = [f for f in found if MODULE_OF[id(f)] == module]
    if here:
        return here
    return found if name in IMPORTED.get(module, ()) else []


def _told(call) -> bool:
    """Whether the report *call* goes through ``told``."""
    receiver = call.func.value
    return isinstance(receiver, ast.Call) and _name(receiver.func) == "told"


def _reports(cls):
    """``(text, told)`` of each report *cls* can make at a level other than
    ERROR."""
    methods = _methods(cls, {})
    # A tool runs its operator with EXEC_DEFAULT, which skips invoke and draw.
    queue = [f for name, f in methods.items() if name not in ("invoke", "draw")]
    seen = {id(node) for node in queue}
    found = set()
    while queue:
        caller = queue.pop()
        for call in ast.walk(caller):
            if not isinstance(call, ast.Call):
                continue
            name = _name(call.func)
            # How a job ended is kept for get_modal_job_status.
            if name == "report_outcome":
                continue
            if name == "report" and isinstance(call.func, ast.Attribute) and len(call.args) >= 2:
                if ast.unparse(call.args[0]) != "{'ERROR'}":
                    found.add((_text(call.args[1]), _told(call)))
                continue
            own = (isinstance(call.func, ast.Attribute)
                   and _name(call.func.value) in ("self", "cls"))
            passed = any(_name(arg) in _SELF_NAMES for arg in call.args)
            targets = [methods[name]] if own and name in methods else (
                _called(call, caller) if passed else [])
            for target in targets:
                if id(target) not in seen:
                    seen.add(id(target))
                    queue.append(target)
    return found


def _operator_uses():
    """``{operator id: [the MCP handler function naming it]}``."""
    uses: dict = {}
    for rel, tree in TREES.items():
        if not rel.startswith("mcp/"):
            continue
        for top in tree.body:
            owner = top if isinstance(top, ast.FunctionDef) else None
            for node in ast.walk(top):
                operator = None
                if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
                        and ast.unparse(node.value.value) == "bpy.ops"):
                    operator = f"{node.value.attr}.{node.attr}"
                if operator in OPERATORS:
                    uses.setdefault(operator, []).append(owner)
                if isinstance(node, ast.Dict):
                    # Tables naming an operator to run (the profile kinds').
                    for key, value in zip(node.keys, node.values):
                        if (isinstance(key, ast.Constant)
                                and str(key.value).endswith("_operator")
                                and isinstance(value, ast.Constant)
                                and value.value in OPERATORS):
                            uses.setdefault(value.value, []).append(owner)
    return uses


def _listens(function) -> bool:
    return any(
        isinstance(node, ast.Call) and _name(node.func) == "hearing"
        for node in ast.walk(function))


# Why a report need not reach the reply, by the start of its text.
_STAGED = "the staged press answers a refusal with the text the operator reports"
_STATUS = "the run goes on after the reply; get_remote_status tells how it ended"
_POLLED = "get_debug_operation_results or get_console_lines tells it"
_OUTCOME = "get_modal_job_status tells it under last_outcomes"
_STATED = "the reply states it in its own fields"
_UNREACHED = "the tool sets or refuses the state this is about before the press"
_TOPOLOGY = "the reply's warnings field carries the same line"
_WIND = "the reply's warnings field carries the same line, from wind_said"
_SAND = "the reply's warnings field carries the same line, from sand_said"
_CONNECTION = "get_connection_info carries it as connection_status.warning"
_PUFF = "the reply's warnings field carries the same line, from inflation_said"
_CANCEL = "the Cancel of a stepped run, which a tool's synchronous press has not"
_CLEANING = {
    "Cleared invalidated": _STATED,
    "Nothing to repair": _STATED,
    "Select one or more": _UNREACHED,
    "message": _CANCEL,
    "{verb} {count}": _STATED,
}
# The tool words the same warning itself and puts it in the reply's `warnings`.
_IN_WARNINGS = "the reply's warnings carry it"

EXEMPT = {
    "flow.save_pictures": {"Saved {count} frames": _STATED, "message": _CANCEL},
    "object.refine_shells": {"Refined": _STATED},
    "object.restore_original_meshes": {"Restored": _STATED},
    "debug.build": {"Build ": _STATUS, "str(exc)": _STAGED},
    "debug.data_receive": {"Data received": _POLLED, "str(exc)": _STAGED},
    "debug.data_send": {"str(exc)": _STAGED},
    "debug.execute_server": {"Python script result": _POLLED, "str(exc)": _STAGED},
    "debug.git_pull_local": {"Local git pull": _POLLED, "str(exc)": _STAGED},
    "debug.render_animation": {"Render Animation:": _STATED},
    "debug.run_uuid_migration": {"result": _STATED},
    "debug.stop_render_animation": {"Stop requested": _STATED},
    "debug.transfer_without_build": {
        "Remote data": _STATED,
        "Transfer completed": _STATUS,
        "str(exc)": _STAGED,
    },
    "object.clear_pin_deformation": {"Cleared captured": _STATED},
    "object.clear_static_deformation": {"Cleared deformation": _STATED},
    "object.copy_material_params": {"Material params copied": _STATED},
    "object.copy_pin_ops": {"Copied": _STATED, "No pin vertex group": _UNREACHED},
    "object.copy_velocity_keyframes": {"Copied": _STATED, "No object selected": _UNREACHED},
    "object.create_group": {"Maximum number of groups": _STATED},
    "object.delete_duplicate_faces": _CLEANING,
    "object.dissolve_degenerate": _CLEANING,
    "object.duplicate_group": {"Maximum number of groups": _STATED},
    "object.merge_by_distance": _CLEANING,
    "object.start_from_frame": {"str(exc)": _OUTCOME, "message": _OUTCOME},
    "object.paste_material_params": {"Material params pasted": _STATED},
    "object.paste_pin_ops": {
        "No pin vertex group": _UNREACHED, "Pin operations pasted": _STATED,
    },
    "object.paste_velocity_keyframes": {
        "No object selected": _UNREACHED, "Pasted": _STATED,
    },
    "object.recalc_normals_outside": _CLEANING,
    "object.refresh_full_pin_state": {"Full pin:": _STATED},
    "object.remove_loose_vertices": _CLEANING,
    "object.rename_pin_vertex_group": {
        "No pin vertex group": _UNREACHED, "Renamed": _STATED,
    },
    "object.scan_mesh_defects": {
        "Scanned": _STATED, "Select one or more": _UNREACHED, "message": _CANCEL,
    },
    "object.tailor_bring_together": {"done['said']": _STATED, "Moved": _STATED, "message": _CANCEL},
    "object.tailor_flatten": {"Laid": _STATED, "message": _CANCEL},
    "object.tailor_arrange": {"summary(done, context.scene)": _STATED, "message": _CANCEL},
    "object.symmetric_triangulate": {
        "Select one or more": _UNREACHED, "Symmetric-triangulated": _STATED,
        "message": _CANCEL,
    },
    "object.triangulate_for_solver": _CLEANING,
    "ppf.tool_steps": {"message": _CANCEL},
    "solver.check_start_pose": {"message": _CANCEL, "start_check.summary": _STATED},
    "solver.delete_remote_data": {
        "Remote data deleted": _STATUS, "str(exc)": _STAGED,
    },
    "solver.export_alembic": {"msg": _STATED, "{count} ": _STATED},
    "solver.export_statistics_csv": {"Exported statistics": _STATED},
    "solver.export_usd": {"msg": _STATED, "{count} ": _STATED},
    "solver.fetch_remote_data": {"msg": _TOPOLOGY, "str(exc)": _STAGED},
    "solver.force_terminate_port": {
        "Force Terminate Process finished": _STATUS,
        "Force Terminate Process: the connection is busy": _STATED,
        "No ppf-cts-server": _STATUS,
        "join(": _STATUS,
        "str(exc)": _STAGED,
    },
    "solver.remove_stale_caches": {
        "No stale caches": _STATED, "Removed stale cache": _STATED,
    },
    "solver.resume": {
        "_wind_said": _WIND, "_sand_said": _SAND, "_inflation_said": _PUFF, "msg": _TOPOLOGY, "str(exc)": _STAGED, "warning": _IN_WARNINGS},
    "solver.resume_from": {
        "_wind_said": _WIND, "_sand_said": _SAND, "_inflation_said": _PUFF, "msg": _TOPOLOGY, "str(exc)": _STAGED, "warning": _IN_WARNINGS},
    "solver.run": {
        "_wind_said": _WIND, "_sand_said": _SAND, "_inflation_said": _PUFF, "msg": _TOPOLOGY, "str(exc)": _STAGED},
    "solver.transfer": {
        "_wind_said": _WIND, "_sand_said": _SAND, "_inflation_said": _PUFF,
        "Build ": _STATUS, "Canceled before": _STATUS,
        "line": _STATED, "str(exc)": _STAGED,
    },
    "solver.update_params": {
        "_wind_said": _WIND, "_sand_said": _SAND, "_inflation_said": _PUFF,
        "Build ": _STATUS, "Canceled before": _STATUS,
        "line": _STATED, "str(exc)": _STAGED,
    },
    "ssh.install_cbor2": {"str(exc)": _STAGED},
    "ssh.install_docker": {"str(exc)": _STAGED},
    "ssh.install_paramiko": {"str(exc)": _STAGED},
    "ssh.run_command": {"warning": _CONNECTION},
    "ssh.start_server": {"str(exc)": _STAGED},
    "ssh.stop_server": {"str(exc)": _STAGED},
    "ssh.triangulate_degenerate_faces": {
        "No degenerate tessellation": _UNREACHED,
        "Triangulated": _STATED,
        "message": _CANCEL,
    },
}


# A staged run stopped before it finished reports so too, through a variable.
# The same text ends its stages (``_end_stages``), which answers the press.
for _reasons in EXEMPT.values():
    if _reasons.get("str(exc)") == _STAGED:
        _reasons["message"] = _STAGED


def _unheard():
    """``{operator id: texts}`` of the reports no reply carries."""
    missing = {}
    for operator, functions in sorted(_operator_uses().items()):
        heard = all(_listens(f) for f in functions if f)
        texts = {text for text, told in _reports(OPERATORS[operator])
                 if not (told and heard)}
        if texts:
            missing[operator] = texts
    return missing


def test_every_report_a_tool_would_drop_is_named():
    problems = []
    for operator, texts in _unheard().items():
        reasons = EXEMPT.get(operator, {})
        for text in sorted(texts):
            if not any(text.startswith(start) for start in reasons):
                problems.append(f"{operator}: {text!r}")
    assert not problems, (
        "These WARNING or INFO reports of an operator a tool runs never reach "
        "the reply. Report it through told(self) and listen with hearing() "
        "in the handler, or name the report in EXEMPT with why the "
        "reply need not carry it:\n" + "\n".join(problems)
    )


def test_every_exemption_names_a_report_that_exists():
    unheard = _unheard()
    stale = [
        f"{operator}: {start!r}"
        for operator, reasons in EXEMPT.items()
        for start in reasons
        if not any(text.startswith(start) for text in unheard.get(operator, ()))
    ]
    assert not stale, "stale EXEMPT entries:\n" + "\n".join(stale)
