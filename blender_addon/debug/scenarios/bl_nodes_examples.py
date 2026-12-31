# File: scenarios/bl_nodes_examples.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every script in `examples/blender/` set up by a node graph.
#
# Each is populated twice, with the panels and with a node graph, by the function
# the Examples panel and the MCP tool share. `character-anim.py`, which the panel
# does not offer, plays a short OBJ sequence written here.
#
#   <stem>: the graph describes the whole setup and plans no change; what the
#      solver is sent (mesh and parameters) is what the panels' scene sends; and
#      after Clear All, Apply sets the same scene up from the graph alone. A pin's
#      recorded motion is data of the scene, so that last part leaves out that
#      one pin, for the scripts in MOVING_PINS.
#   A. an_edit_of_the_graph_reaches_the_group: friction changed on the node.
#   B. the_panel_offers_it: the Setup choice, passed on by Populate.
#   C. a_failed_graph_leaves_nothing: no scene and no graph are left behind.
#   D. the_backend_stays_with_the_panels: the graph holds neither the connection
#      nor the project name, so Apply keeps what the panels say.
#
# Registered as 4 scenarios (this one and ``bl_nodes_examples_part2`` to
# ``_part4``): the scripts are dealt among them by ``stems_of``, which reads the
# folder, so a new example falls to one of them by itself. A to D run with the
# first.
#
# No server, no solver.

from __future__ import annotations

import os

from . import _nodes_lib as nl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
ON_DEMAND = True

_EDIT_CHECKS = (
    "A_an_edit_of_the_graph_reaches_the_group",
    "B_the_panel_offers_it",
    "C_a_failed_graph_leaves_nothing",
    "D_the_backend_stays_with_the_panels",
)

SHARD = (0, 4)

# Rough seconds each script costs, for an even deal. A script not named here
# costs DEFAULT_COST and is dealt like any other.
_COST = {
    "tailor-shirt": 10, "tailor-jacket": 7, "tailor-vest": 5, "tailor-trousers": 5, "tailor-overalls": 4,
    "tailor-jeans": 4, "tailor-pleated-skirt": 3, "tailor-dress": 3, "tailor-skirt": 2, "weight-maps": 2,
}
DEFAULT_COST = 1
# A to D run in the first share, which is dealt less for it.
_EDIT_COST = 3


def stems_of(shard: tuple[int, int]) -> list[str]:
    """The example scripts of share ``i`` of ``n``: the dearest first, each to
    the share that holds least so far."""
    folder = os.path.join(REPO_ROOT_POSIX, "examples", "blender")
    stems = [f[:-3] for f in os.listdir(folder) if f.endswith(".py")]
    index, count = shard
    bins = [[] for _ in range(count)]
    load = [_EDIT_COST] + [0] * (count - 1)
    for stem in sorted(stems, key=lambda s: (-_COST.get(s, DEFAULT_COST), s)):
        lightest = load.index(min(load))
        bins[lightest].append(stem)
        load[lightest] += _COST.get(stem, DEFAULT_COST)
    return sorted(bins[index])


_DRIVER_BODY = r"""
import dataclasses
import os
import time

import numpy as np

# Smaller than the defaults, inside each script's limits: the same groups,
# pins and motion on fewer vertices.
ARGS = {
    "weight-maps": {"n": 4}, "cards": {"mesh_res": 2, "n_stack": 2, "sphere_subdiv": 1}, "woven": {"n": 32, "scale": 0.25},
    "yarn": {"width": 0.1}, "pdrd_chain": {"n_links": 2},
    "noodle": {"n_grid": 2, "n_segments": 16}, "five-twist": {"n": 16, "n_cylinders": 2},
    "tailor-umbrella": {"n": 12},
    "tailor-apron": {"n": 36}, "tailor-closed-tube": {"n": 4}, "tailor-dress": {"n": 36}, "tailor-jacket": {"n": 16},
    "tailor-jeans": {"n": 22}, "tailor-overalls": {"n": 26}, "tailor-pleated-skirt": {"n": 24, "pleats": 14},
    "tailor-shirt": {"n": 36}, "tailor-side-seam": {"n": 4}, "tailor-skirt": {"n": 12}, "tailor-pencil-skirt": {"n": 18}, "tailor-circle-skirt": {"n": 12}, "tailor-sleeve-cap": {"n": 4},
    "tailor-tote": {"n": 16}, "tailor-bucket-bag": {"n": 16}, "tailor-trousers": {"n": 18}, "tailor-vest": {"n": 18},
}
# The object whose pin takes a motion kept by the scene, which Clear All drops:
# its pin settings alone may differ after the second Apply.
MOVING_PINS = {"tailor-skirt": "Waistband", "tailor-circle-skirt": "Waistband", "character-anim": "RumbaDancer"}
try:
    dh = DriverHelpers(pkg, result)
    examples = mod("ui.examples")
    catalog = mod("core.example_catalog")
    registry = mod("core.uuid_registry")
    folder = os.path.join("<<LOCAL_PATH>>", "examples", "blender")
    entries = {e.key: e for e in catalog.read_catalog(folder)}

    def plain(value, names):
        if isinstance(value, dict):
            return {plain(k, names): plain(v, names) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v, names) for v in value]
        if isinstance(value, str):
            # A pin group is called "<group identifier>:<pin>".
            head, colon, tail = value.partition(":")
            return names.get(head, head) + colon + tail
        return value

    def differs(a, b, path=""):
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return [] if np.array_equal(np.asarray(a), np.asarray(b)) else [path]
        if type(a) is not type(b):
            return [path + ": " + type(a).__name__ + "/" + type(b).__name__]
        if isinstance(a, dict):
            return [d for k in {*a, *b} for d in (differs(a[k], b[k], path + "/" + str(k)) if k in a and k in b
                                                  else [path + "/" + str(k) + " on one side"])]
        if isinstance(a, list):
            if len(a) != len(b):
                return [path + ": length"]
            return [d for i, (x, y) in enumerate(zip(a, b)) for d in differs(x, y, path + "/" + str(i))]
        return [] if a == b else [path + ": %r/%r" % (a, b)]

    def sent():
        names = {g["uuid"]: "group " + g["name"] for g in must("get_active_groups")["groups"]}
        for obj in bpy.context.scene.objects:
            uuid = registry.get_object_uuid(obj)
            if uuid:
                names[uuid] = "object " + obj.name
        return [plain(dh.decode_addon_blob(blob), names) for blob in dh.encode_payload()]

    def wipe():
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)

    # A square that rises, as the sequence character-anim.py reads.
    dance = os.path.join(PROBE_DIR, "dance")
    os.makedirs(dance, exist_ok=True)
    for i in range(4):
        with open(os.path.join(dance, "shell%d.obj" % i), "w") as f:
            f.writelines("v %g %g %g\n" % (x, 0.1 * i, z) for x, z in ((0, 0), (1, 0), (1, 1), (0, 1)))
            f.write("f 1 2 3\nf 1 3 4\n")

    def populated(stem, setup):
        wipe()
        if entries.get(stem) is not None:
            examples.populate_example(bpy.context, entries[stem], ARGS.get(stem, {}), "NEW", setup)
            return
        entry = catalog.Example(**{f.name: () for f in dataclasses.fields(catalog.Example)
                                   if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}
                                | {"key": stem, "title": stem, "path": os.path.join(folder, stem + ".py")})
        bpy.context.window_manager.windows[0].scene = bpy.data.scenes.new(stem)
        module = examples._load_module(entry)
        module.build(obj_dir=dance)
        if setup == "NODES":
            examples.example_graph(stem)

    for stem in <<STEMS>>:
        started = time.monotonic()
        try:
            populated(stem, "PANELS")
            want = sent()
            populated(stem, "NODES")
            graph_name = must("list_node_graphs")["scene_graph"]
            planned = changes(graph_name)
            first = differs(want, sent())
            must("clear_solver")
            emptied = not groups()
            must("apply_node_graph", name=graph_name)
            dropped = "/1/pin_config/object %s on one side" % MOVING_PINS.get(stem)
            other = [d for d in differs(want, sent()) if d != dropped]
            again = other + changes(graph_name) + ([] if emptied else ["not cleared"])
            record(stem, not planned and not first and not again,
                   {"planned": planned[:4], "differs": first[:6], "rebuilt": again[:6],
                    "seconds": round(time.monotonic() - started, 2)})
        except Exception as exc:
            record(stem, False, {"error": str(exc), "trace": traceback.format_exc()[-900:]})

    if <<EDITS>>:
        wipe()
        must("set_scene_parameters", project_name="mine")
        must("set_connection_settings", settings={"username": "someone"})
        reply = must("populate_example", example="noodle", setup="NODES", parameters=ARGS["noodle"])
        name = reply["node_graph"]
        doc = must("get_node_graph", name=name)["graph"]
        material = next(n["id"] for n in doc["nodes"] if n["type"] == "material")
        edit(name, {"op": "set", "id": material, "values": {"friction": 0.77}})
        must("apply_node_graph", name=name)
        uuid = next(iter(groups().values()))["uuid"]
        friction = must("get_group_material_properties", group_uuid=uuid)["properties"]["friction"]
        friction = friction["value"] if isinstance(friction, dict) else friction
        record("A_an_edit_of_the_graph_reaches_the_group", abs(friction - 0.77) < 1e-5, {"friction": friction})

        must("set_scene_parameters", project_name="other")
        must("set_connection_settings", settings={"username": "another"})
        data = dh.groups.get_addon_data(bpy.context.scene)
        must("apply_node_graph", name=name)
        record("D_the_backend_stays_with_the_panels",
               data.state.project_name == "other" and data.ssh_state.username == "another"
               and not any(n["type"] == "connection" for n in doc["nodes"]), {"project": data.state.project_name})

        state = examples.get_state()
        state.example = "pdrd_chain"
        examples.load_params(state)
        state.setup = "NODES"
        wipe()
        pressed = bpy.ops.examples.populate()
        shown = must("list_node_graphs")["scene_graph"]
        record("B_the_panel_offers_it", pressed == {"FINISHED"} and bool(shown) and changes(shown) == [], {"graph": shown})

        scene_graph = mod("nodes.scene_graph")
        inner = scene_graph.graph_from_scene

        def partial(title, **options):
            return inner(title, **options)[0], ["something"]
        scenes, trees = set(bpy.data.scenes.keys()), set(bpy.data.node_groups.keys())
        scene_graph.graph_from_scene = partial
        try:
            reply = tool("populate_example", example="noodle", setup="NODES", parameters=ARGS["noodle"])
        finally:
            scene_graph.graph_from_scene = inner
        record("C_a_failed_graph_leaves_nothing",
               reply.get("status") == "error" and "something" in reply["message"]
               and set(bpy.data.scenes.keys()) == scenes and set(bpy.data.node_groups.keys()) == trees, {"reply": reply})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port),
                     STEMS=repr(stems_of(shard)), EDITS=repr(shard[0] == 0))


def run(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> dict:
    checks = stems_of(shard) + (list(_EDIT_CHECKS) if shard[0] == 0 else [])
    return nl.verdict(ctx, checks, timeout=900.0)
