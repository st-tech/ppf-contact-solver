# File: nodes/service.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Check and Apply, the one body behind the editor's buttons, the MCP tools
# and the Python API.

from __future__ import annotations

import json
from contextlib import contextmanager

import bpy  # pyright: ignore
import numpy as np

from ..core.availability import linked_scene_reason
from ..core.stepped import BUDGET, drain, lent, sliced
from ..core.uuid_registry import settled
from . import tree as lists
from .apply import Planner, step_through
from .evaluate import evaluate, listed
from .facts import catalog
from .graph import GraphError, shown_node
from .pickers import LIST_NODES
from .tree import cautions, checked, library, mark_applied, read_graph, redraw_status, reports, scene_nodes
from .world import World


def evaluated(tree, scene=None, visit=False):
    """*tree*'s setup. *visit* is for a write the artist asked for, see
    :class:`~.world.World`."""
    try:
        doc = read_graph(tree)
    except GraphError as exc:
        from .evaluate import Setup

        return Setup(errors=[exc.report()])
    world = World(scene, visit)
    setup = evaluate(catalog(), doc, world, library)
    setup.parked = world.parked
    return setup


def _keep_report(tree, errors, warnings=()):
    for held, found in ((reports, errors), (cautions, warnings)):
        rows = held[tree.session_uid] = {}
        for row in found:
            rows.setdefault(shown_node(row["node"]), []).append(row["message"])
    redraw_status()


def holds_setup(scene) -> bool:
    """Whether a graph has written anything to *scene* that it still answers for."""
    record = json.loads(scene_nodes(scene).record)
    return any(record.get(k) for k in ("groups", "scene", "colliders", "merges", "seams", "tacks", "trims", "tailor", "fluid_sims"))


def replaced(tree, scene) -> str:
    """Why applying *tree* takes over what another graph wrote to *scene*, or ""."""
    holder = scene_nodes(scene).tree
    if holder == tree or not holds_setup(scene):
        return ""
    named = f"graph '{holder.name}'" if holder is not None else "a graph that is gone"
    return f"Apply replaces the setup that {named} wrote to this scene"


def _keep_lists(tree, scene) -> dict:
    """Keep what each object-list node gives, for the node to show, and give it."""
    try:
        found = listed(catalog(), read_graph(tree), World(scene), library, LIST_NODES)
    except GraphError:
        lists.listed.pop(tree.session_uid, None)
        return {}
    lists.listed[tree.session_uid] = found
    return found


def check(tree, scene=None, visit=False) -> dict:
    """What Apply would do, with nothing written. *visit* is for the check that
    goes before a write."""
    return drain(check_steps(tree, scene, visit, seconds=None))


def check_steps(tree, scene=None, visit=False, job=None, seconds: "float | None" = BUDGET, span=(0.0, 1.0)):
    """:func:`check` in slices of *seconds* (in one when None). *job*'s progress
    moves within *span*."""
    scene = scene or bpy.context.scene
    setup = evaluated(tree, scene, visit)
    yield from _hand_back(seconds)
    changes: list = []
    errors = list(setup.errors)
    if not errors:
        planner = Planner(setup, json.loads(scene_nodes(scene).record), scene)
        try:
            changes = [s.report() for s in (yield from _reporting(planner, planner.plan_steps(seconds), job, *span))]
        except GraphError as exc:
            planner.errors.append(exc.report())
        errors += planner.errors
    warnings = [*setup.warnings, *([] if errors else _notes(planner) + _wind_notes(setup, scene)
                                  + _inflate_notes(setup, scene))]
    takes_over = replaced(tree, scene) if changes and not errors else ""
    if takes_over:
        warnings.append({"node": "", "socket": "", "message": takes_over})
    _keep_report(tree, errors, warnings)
    found = _keep_lists(tree, scene)
    if not errors and not changes and scene_nodes(scene).tree == tree:
        mark_applied(tree, scene)
    return {
        "graph": tree.name, "valid": not errors, "errors": errors, "warnings": warnings,
        "replaces": takes_over,
        "changes": changes if not errors else [], "groups": _summary(setup), "lists": found,
        "action_count": len(setup.actions),
        "loses": [c["loses"] for c in changes if "loses" in c],
        "connection": _connection_changes(setup, scene) if changes and not errors else [],
        **({"parked": {"frame": setup.parked[0], "object": setup.parked[1]}} if setup.parked else {}),
    }


def _connection_changes(setup, scene) -> list:
    """The connection settings Apply would give another value, as
    ``{"setting", "from", "to"}``."""
    from ..mcp.rna_bindings import canonical_property_value
    from ..models.groups import get_addon_data

    ssh_state = get_addon_data(scene).ssh_state
    rows = []
    for name, value in setup.scene.get("connection", {}).items():
        prop = ssh_state.bl_rna.properties.get(name)
        if prop is None:
            continue
        value = canonical_property_value(prop, value)
        held = getattr(ssh_state, name)
        if held != value:
            rows.append({"setting": name, "from": held, "to": value})
    return rows


def vertex_maps(tree, node_id="", socket="", scene=None, seen=None) -> list:
    """The values each per-vertex input takes, at every vertex of its objects:
    material settings that differ by vertex, at their first frame, and pin
    selections, which are 1 where they pin.

    What is wrong elsewhere in the graph does not hide the maps it leaves
    whole: the errors are raised only when there is no map to give. *seen*, a
    list, receives the evaluated setup."""
    setup = evaluated(tree, scene)
    if seen is not None:
        seen.append(setup)
    rows, world = [], World(scene)
    for group in setup.groups:
        for m in group["maps"]:
            low = group["material"][m["property"]]
            samples = [(at["frame"], {name: low + (m["target"] - low) * w for name, w in at["objects"].items()})
                       for at in m["weights"]]
            rows.append({
                "node": m["node"], "socket": m["socket"], "title": m["title"], "group": group["name"],
                "low": low, "high": m["target"], "frames": len(m["weights"]),
                "values": samples[0][1], "samples": samples})
        for pin in group["pins"]:
            if pin["indices"] is None:
                continue
            values = np.zeros(world.object_info(pin["object"])["vertex_count"])
            values[pin["indices"]] = 1.0
            rows.append({"node": pin["node"], "socket": "selection", "title": "Selection", "group": group["name"],
                         "low": 0.0, "high": 1.0, "frames": 1, "values": {pin["object"]: values},
                         "samples": [(None, {pin["object"]: values})]})
    rows = [r for r in rows if (not node_id or r["node"] == node_id) and (not socket or r["socket"] == socket)]
    if not rows and setup.errors:
        raise _joined(setup.errors)
    return rows


def _summary(setup) -> list:
    return [{
        "name": g["name"], "type": g["type"], "node": g["node"], "objects": [r["name"] for r in g["objects"]],
        "material": g["material"], "keyframed": {k: len(v) for k, v in g["keys"].items()},
        "weight_maps": [m["parameter"] for m in (*g["maps"], *g["painted"])],
        "pins": [{"object": p["object"], "vertex_group": p["vertex_group"],
                  "operations": len(p["operations"])} for p in g["pins"]],
    } for g in setup.groups]


@contextmanager
def _writing():
    """What a slice of an Apply's steps runs within: one copy pass, and the
    tools it calls not refused for the Apply that calls them."""
    with settled(), lent():
        yield


def _hand_back(seconds):
    """Hand the interface a turn, where the caller runs in slices."""
    if seconds is not None:
        yield


def _reporting(planner, steps, job, low=0.0, high=1.0):
    """Run *steps* of *planner*, keeping *job*'s progress between *low* and
    *high* at how far they are."""
    while True:
        try:
            next(steps)
        except StopIteration as stop:
            return stop.value
        if job is not None:
            job.progress = low + (high - low) * getattr(planner, "progress", 0.0)
        yield


def apply(tree, scene=None, on_write=None, visit=True) -> dict:
    """Write *tree*'s setup to the scene, or raise GraphError.

    Everything that can be checked is checked before the first write. A step
    the add-on still refuses stops there: what came before it stays, the
    record says so, and the next Apply goes on from it."""
    return drain(apply_steps(tree, scene, on_write, visit, seconds=None))


def _wind_notes(setup, scene) -> list:
    """A warning where the wind the scene will have cannot push a group."""
    from ..core import wind_reach
    from ..models.groups import get_active_group_by_uuid, get_addon_data, iterate_active_object_groups

    written = json.loads(scene_nodes(scene).record).get("groups", {})
    made = {noted["node"]: uuid for uuid, noted in written.items()}

    def called(group):
        """The name the scene shows the group by, else the graph's."""
        live = get_active_group_by_uuid(scene, made.get(group["node"], "-"))
        return (live.name if live is not None else "") or group["name"] or group["node"]

    groups = [(called(g), "") for g in setup.groups
              if g["type"] in wind_reach.FACELESS_TYPES and g["objects"]]
    groups += [(g.name, g.uuid) for g in wind_reach.faceless_groups(scene) if g.uuid not in written]
    if not groups:
        return []
    state = get_addon_data(scene).state
    part = setup.scene
    # What the graph says of the strength, else what the scene holds of it.
    given = [row["wind_strength"] for row in part.get("dynamic", {}).get("WIND", ()) if "wind_strength" in row]
    given += [value for _, value in part.get("parameter_keys", {}).get("wind_strength", ())]
    if "wind_strength" in part.get("parameters", {}):
        given.append(part["parameters"]["wind_strength"])
    blows = any(value != 0.0 for value in given) if given else wind_reach.scene_blows(scene, state)
    names = [name for name, uuid in groups if blows or wind_reach.fields_reach(scene, state, uuid)]
    if not names:
        return []
    return [{"node": "", "socket": "", "message": wind_reach.WARNING.format(groups=wind_reach.quoted(names))}]


def _inflate_notes(setup, scene) -> list:
    """A warning where inflation cannot puff sewn pieces apart."""
    from ..core import inflate_fronts

    inflated = inflate_fronts.inflated_in_scene(scene)
    for group in setup.groups:
        said = group.get("material") or {}
        for row in group["objects"]:
            was = inflated.get(row["name"], False)
            on = said.get("enable_inflate", was)
            inflated[row["name"]] = (group["type"] == "SHELL" and bool(on)
                                     and said.get("inflate_pressure", 1.0 if was else 0.0) != 0.0)
    pairs = inflate_fronts.graph_pairs(scene, setup.scene.get("seams", []), inflated)
    sewn = {frozenset(pair) for pair in pairs}
    pairs += [pair for pair in inflate_fronts.scene_pairs(scene, inflated) if frozenset(pair) not in sewn]
    if not pairs:
        return []
    return [{"node": "", "socket": "",
             "message": inflate_fronts.WARNING.format(pairs=inflate_fronts.said(pairs))}]


def _notes(planner) -> list:
    return [{"node": "", "socket": "", "message": note} for note in planner.notes]


def _grid_shortfalls(setup, scene) -> list:
    """What the sidebar says of a Fluid Simulator whose Max Cells does not hold
    its cell size. The solve takes larger cells without a word, and an emitter
    smaller than one blows nothing."""
    from ..models.fluid_sims import sim_by_name
    from ..models.groups import get_addon_data
    from ..ui.dynamics import fluid_grid_preview as grids

    found = []
    state = get_addon_data(scene).state
    for row in setup.scene.get("fluid_sims", []):
        sim = sim_by_name(state, row["name"])
        if sim is not None and (why := grids.shortfall(grids.preview(bpy.context, sim))):
            found.append({"node": row["node"], "socket": "max_cells",
                          "message": f"{sim.name}: {why}"})
    return found


def apply_steps(tree, scene=None, on_write=None, visit=True, job=None, seconds: "float | None" = BUDGET,
                span=(0.0, 1.0)):
    """:func:`apply` in slices of *seconds* (in one when None). Closed between
    two of them, it keeps what its steps wrote and records it, as a refused
    step does."""
    scene = scene or bpy.context.scene
    if scene != bpy.context.scene:
        raise GraphError("Apply writes to the active scene only")
    # The button and the tools refuse a linked scene before this; Auto Apply
    # and the Python API come straight here.
    linked = linked_scene_reason(scene)
    if linked:
        raise GraphError(linked)
    # Between a run's steps or passes the tools an Apply calls refuse some of
    # its writes (mesh edits), which would leave it half done. The button,
    # Auto Apply, the tool and the Python API all come through here.
    from .passes import step_refusal

    if refusal := step_refusal():
        raise GraphError(refusal)
    setup = evaluated(tree, scene, visit)
    _keep_lists(tree, scene)
    if setup.errors:
        _keep_report(tree, setup.errors, setup.warnings)
        raise _joined(setup.errors)
    yield from _hand_back(seconds)
    planner = Planner(setup, json.loads(scene_nodes(scene).record), scene)
    low, high = span
    wrote_from = low + 0.3 * (high - low)
    yield from _reporting(planner, planner.plan_steps(seconds), job, low, wrote_from)
    if planner.errors:
        _keep_report(tree, planner.errors, setup.warnings)
        raise _joined(planner.errors)
    warnings = [*setup.warnings, *_notes(planner), *_wind_notes(setup, scene), *_inflate_notes(setup, scene)]
    takes_over = replaced(tree, scene) if planner.steps else ""
    if takes_over:
        warnings.append({"node": "", "socket": "", "message": takes_over})
    _keep_report(tree, (), warnings)
    checked.pop(tree.session_uid, None)
    if planner.steps and on_write is not None:
        on_write()
    store = scene_nodes(scene)
    try:
        # Steps add, remove and rename no object and no vertex group.
        done = yield from _reporting(planner, sliced(step_through(planner), _writing, seconds), job, wrote_from, high)
    except GraphError as exc:
        _keep_report(tree, [exc.report()], setup.warnings)
        raise
    finally:
        # An undo or a file load took the scene the steps wrote.
        if job is None or not job.stale:
            store.record = json.dumps(planner.record, sort_keys=True)
            if store.tree != tree:
                store.tree = tree
    mark_applied(tree, scene)
    if short := _grid_shortfalls(setup, scene):
        warnings += short
        _keep_report(tree, (), warnings)
    return {"graph": tree.name, "changes": done, "change_count": len(done), "warnings": warnings,
            "group_uuids": dict(sorted(
                (g["name"], planner.uuid_of[g["key"]]) for g in setup.groups if g["key"] in planner.uuid_of))}


def _joined(errors) -> GraphError:
    first = GraphError(errors[0]["message"], errors[0]["node"], errors[0]["socket"])
    if len(errors) == 1:
        return first
    return GraphError("; ".join(
        str(GraphError(e["message"], e["node"], e["socket"])) for e in errors[:8])
        + (f"; and {len(errors) - 8} more" if len(errors) > 8 else ""))
