# File: scenarios/bl_nodes_coverage.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The node interface reaches everything the add-on can do.
#
# Which property a tool writes is read from the add-on's own declarations
# (mcp.rna_bindings), which bl_mcp_property_coverage holds to be complete, so a
# setting added later is measured the day it is added.
#
#   A. every_tool_is_an_action: each MCP tool but the graph tools can be run by an
#      Action node, each argument an input of it.
#   B. every_setting_has_a_node: each property a tool writes is written by a tool
#      Apply calls, or is named below as an action's, with the reason.
#   C. every_argument_apply_writes_is_an_input: material, scene, connection and
#      each bound argument of those tools is an input of some node.
#   D. exceptions_are_current: every name below is still needed.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_every_tool_is_an_action",
    "B_every_setting_has_a_node",
    "C_every_argument_apply_writes_is_an_input",
    "D_exceptions_are_current",
)

_DRIVER_BODY = r"""
import ast
import inspect

# Written by an action, or by the panel's own viewport switches: not part of
# the setup a graph describes.
ACTION_TOOLS = {
    "resolve_intersections": "a repair of the meshes, run once",
    "resolve_all_intersections": "a repair of the meshes, run once",
    "load_profile": "copies a file's values in, which the graph's own values would then replace",
    "apply_material_preset": "fills values in once; the Material Preset node gives the same values",
    "list_checkpoint_frames": "a record of a run",
    "set_console_max_lines": "the console's length",
    "set_console_log_path": "where the console is saved",
    "execute_server_command": "a command, run once",
    "execute_shell_command": "a command, run once",
    "debug_data_send": "a transfer test, run once",
    "resume_simulation_from": "starts a run",
    "refine_shells": "remakes meshes once; its settings are inputs of its Action node",
    "run_simulation": "starts a run; its settings are inputs of its Action node",
    "set_solver_gpu": "picks one of the GPUs a connected server reports",
    "rename_pin_vertex_group": "Apply pins by the name the graph gives",
    "set_object_tet_settings.clear_overrides": "Apply clears what the graph no longer sets",
}
try:
    bindings = mod("mcp.rna_bindings")
    catalog = mod("nodes.facts").catalog()
    facts = catalog.facts
    graph_tools = set(mod("mcp.handlers.nodes").GRAPH_TOOLS)
    missing, absent = [], []
    for name in _registry:
        if name in graph_tools:
            continue
        if name not in facts.tool_names():
            missing.append(name)
            continue
        inputs = catalog.inputs("action", {"tool": name})
        absent += [name + "." + a for a in facts.tool(name).get("properties", {}) if a not in inputs]
    record("A_every_tool_is_an_action", len(_registry) > 200 and not missing and not absent,
           {"tools": len(_registry), "missing": missing, "arguments": absent[:10]})

    source = ast.parse(inspect.getsource(mod("nodes.apply")))
    applied = {n.value for n in ast.walk(source) if isinstance(n, ast.Constant) and isinstance(n.value, str)
               and n.value in _registry}
    writers = {}
    bound = {}
    for name in bindings.TOOL_PROPERTY_BINDINGS:
        if name not in _registry:
            continue
        struct = bindings.TOOL_PROPERTY_BINDINGS[name][0]
        func = _registry[name]["func"]
        for argument, prop in bindings.tool_bindings(name, getattr(func, "_original_func", func)).items():
            writers.setdefault((struct, prop.identifier), set()).add(name)
            bound.setdefault(name, []).append(argument)
    for key, route in bindings.PROPERTY_ROUTES.items():
        writers.setdefault(key, set()).add(route if route.endswith(".clear_overrides") else route.partition(".")[0])
    # Apply writes the connection as one table, and these lists row by row.
    for prop in facts.connection():
        writers.setdefault(("SSHState", prop), set()).add("set_connection_settings")
    for prop, writer in (("dyn_params", "add_dynamic_param"), ("invisible_colliders", "add_invisible_wall"),
                         ("merge_pairs", "add_merge_pair"), ("fluid_sims", "add_fluid_sim")):
        writers[("State", prop)].add(writer)
    writers[("FluidSimItem", "emitters")].add("set_fluid_emitter")
    used, unreached = set(), []
    for key, names in sorted(writers.items()):
        if key[0].startswith("bpy.types.") or names & applied:
            continue
        named = names & set(ACTION_TOOLS)
        used |= named
        if not named:
            unreached.append([".".join(key), sorted(names)])
    record("B_every_setting_has_a_node", len(applied) > 40 and len(writers) > 100 and not unreached,
           {"applied": len(applied), "properties": len(writers), "unreached": unreached})

    inputs = set()
    for kind in catalog.types.values():
        if kind.id == "action":
            continue
        for props in [{}] + [{p.name: c} for p in kind.props for c in p.choices]:
            inputs |= set(catalog.inputs(kind.id, props))
    # An argument that names what the call is about is what the node is linked to,
    # or a choice stored on the node.
    chosen = {p.name for kind in catalog.types.values() for p in kind.props} | {"object_a", "object_b"}
    # Made by Apply from what an input is linked to, or a viewport switch.
    made = {"type": "the Group node's object type", "use_hold": "a Keyframes node's hold",
            "source_name": "a weight map", "source_type": "a weight map", "target_value": "a weight map",
            "enabled": "a weight map", "show": "the overlay color is shown when the node gives one",
            "velocity": "viewport", "lock_translation": "viewport", "pdrd_hinge": "viewport"}
    no_input = sorted({name + "." + a for name in bound if name in applied for a in bound[name]
                       if a not in inputs and a not in chosen and a not in made})
    for kind in ("SOLID", "SHELL", "ROD", "PDRD", "SAND", "STATIC"):
        have = catalog.inputs("material", {"object_type": kind})
        no_input += [kind + "." + p for p in facts.material(kind) if p not in have]
    connection = set()
    for props in [{}] + [{p.name: c} for p in catalog.get("connection").props for c in p.choices]:
        connection |= set(catalog.inputs("connection", props))
    no_input += ["connection." + p for p in facts.connection() if p not in connection]
    record("C_every_argument_apply_writes_is_an_input", not no_input, {"no_input": no_input})
    record("D_exceptions_are_current", used == set(ACTION_TOOLS), {"unused": sorted(set(ACTION_TOOLS) - used)})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
