# File: scenarios/bl_large_edits_read_in_bulk.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Buttons that took a second on 2000 objects, on 160000 vertices or on a
# schedule of a few hundred keys, because they looked every row up by itself.
# Counted, not timed, at two sizes: what is counted does not grow, and the
# answers are those of the plain loop.
#
#   A. repair_dialog_walks_once: the list of what a mesh repair would touch
#      asks for no member by itself, names the group and the pins of every
#      object, and still finds a member whose stored name is out of date.
#   B. bake_queue_walks_once: Bake Animation looks up the members of the groups
#      in a fixed number of walks of the object list.
#   C. schedule_listed_once: listing a dynamic parameter reads its curves a
#      fixed number of times, whatever the number of keys, holds included.
#   D. profile_parsed_once: opening and reloading a material profile that has
#      not changed parses it once; a changed one is parsed anew, and what a
#      caller does to the answer stays its own.
#   E. picked_vertices_are_right: the vertices the pick buttons read, and where
#      they are in the world, are those of a loop over the mesh.
#   F. graph_keys_parsed_once: evaluating a schedule reads the text of its keys
#      once, not once per key.
#   G. graph_keys_are_steps: Apply writes each key of a schedule as a step of
#      its own, and leaves the schedule and the record it left in one call.
#   H. stitch_line_reads_its_own_edges: adding a line turns only the edges
#      about it into keys, and marks its edges and no other.
#   I. refining_clears_in_its_last_step: at every step of Refine Shells where it
#      can be canceled, each shell still has its whole animation and its mesh.
#
# No event loop, server or solver, so it runs headless as well.

from __future__ import annotations

from . import _driver_lib as dl
from . import _fetch_stub_lib as stub_lib
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import json
import os
import traceback

import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    solver = dh.api.solver
    mod = lambda name: __import__(pkg + "." + name, fromlist=["x"])
    uuids = mod("core.uuid_registry")
    cleaning = mod("mesh_ops.cleaning_ops")
    bake = mod("ui.dynamics.bake_ops")
    schedule = mod("core.scene_schedule")
    profile = mod("core.profile")
    pins = mod("ui.dynamics.pin_ops")
    evaluate = mod("nodes.evaluate")
    apply = mod("nodes.apply")
    service = mod("nodes.service")
    lines = mod("mesh_ops.stitch_line_ops")
    tools = mod("mcp.integration").get_integrated_handlers()

    def tool(name, /, **args):
        reply = tools[name](args)
        if reply.get("status") == "error":
            raise RuntimeError(name + ": " + reply["message"])
        return reply

    class Counted:
        # A function of a module, counted while the block runs.
        def __init__(self, owner, name, size=lambda *a, **k: 1):
            self.owner, self.name, self.size, self.n = owner, name, size, 0

        def __enter__(self):
            self.real = getattr(self.owner, self.name)

            def counted(*args, **kwargs):
                self.n += self.size(*args, **kwargs)
                return self.real(*args, **kwargs)
            setattr(self.owner, self.name, counted)
            return self

        def __exit__(self, *exc):
            setattr(self.owner, self.name, self.real)

    class Objects:
        # Stands in for bpy.data.objects in the registry and counts what walks
        # the object list: a loop over it and a lookup by name.
        walks = 0

        def __getattr__(self, name):
            if name in ("get", "items", "values", "keys", "foreach_get"):
                self.walks += 1
            return getattr(bpy.data.objects, name)

        def __iter__(self):
            self.walks += 1
            return iter(bpy.data.objects)

        def __len__(self):
            return len(bpy.data.objects)

    class Data:
        def __init__(self):
            self.objects = Objects()

        def __getattr__(self, name):
            return getattr(bpy.data, name)

    class Bpy:
        def __init__(self):
            self.data = Data()

        def __getattr__(self, name):
            return getattr(bpy, name)

    def walks_of(fn):
        stand_in = Bpy()
        uuids.bpy = stand_in
        try:
            answer = fn()
        finally:
            uuids.bpy = bpy
        return answer, stand_in.data.objects.walks

    dialogs, queues, listed = [], [], []
    for size in (4, 8):
        solver.clear()
        cloth, objs = pinned_cloth_objects(dh, size)
        names = [o.name for o in objs]

        # ----- A -----
        operator = type("Dialog", (), {})()
        for obj in objs:
            obj.select_set(True)
        with Counted(uuids, "resolve_assigned") as asked:
            rows = cleaning._RepairBase._dependents(operator, bpy.context)
        group = dh.groups.get_group_by_uuid(bpy.context.scene, cloth.uuid)
        group.assigned_objects[1].name = "Out of date"
        again = cleaning._RepairBase._dependents(operator, bpy.context)
        dialogs.append({"asked": asked.n, "rows": rows[:3], "stale_name": again == rows,
                        "all": all(sum(row.startswith(n + ": ") for row in rows) >= 1
                                   and any(row.startswith(n + ": 1 pin") for row in rows)
                                   for n in names)})

        # ----- B -----
        found, walks = walks_of(lambda: bake._queue_members(bpy.context.scene, None))
        queues.append({"objects": size, "walks": walks,
                       "right": [obj.name for _g, obj, _u, _n in found] == names})

        # ----- C -----
        solver.clear()
        bpy.context.scene.frame_end = 200
        tool("add_dynamic_param", param_type="GRAVITY")
        for i in range(size):
            tool("add_dynamic_param_keyframe", param_type="GRAVITY", frame=10 + 10 * i,
                 **({"use_hold": True} if i == 2 else {"gravity": [0, 0, -float(i * i)]}))
        state = dh.groups.get_addon_data(bpy.context.scene).state
        with Counted(schedule, "param_curves") as read:
            rows = schedule.keyframes(bpy.context.scene, state, "GRAVITY")
        listed.append({"keys": len(rows), "read": read.n,
                       "holds": [row["frame"] for row in rows if row["use_hold"]]})
    dh.record("A_repair_dialog_walks_once",
              all(row["asked"] == 0 and row["all"] and row["stale_name"] for row in dialogs),
              {"rows": dialogs})
    dh.record("B_bake_queue_walks_once",
              all(row["right"] for row in queues)
              and queues[0]["walks"] == queues[1]["walks"], {"rows": queues})
    dh.record("C_schedule_listed_once",
              listed[0]["read"] == listed[1]["read"]
              and [row["keys"] for row in listed] == [5, 9]
              and all(row["holds"] == [30] for row in listed), {"rows": listed})

    # ----- D -----
    solver.clear()
    cloth = solver.create_group("Cloth", "SHELL")
    group = dh.groups.get_group_by_uuid(bpy.context.scene, cloth.uuid)
    path = os.path.join(os.path.dirname(PROBE_DIR), "material.toml")
    entry = profile.read_material_profile(group)
    profile.save_profile_entry(path, "First", entry)
    profile.save_profile_entry(path, "Second", entry)
    first = profile.load_profiles(path)
    first["First"]["mine"] = 1
    kept = "mine" not in profile.load_profiles(path)["First"]
    toml = profile.tomllib

    class Toml:
        parses = 0

        def __getattr__(self, name):
            return getattr(toml, name)

        def load(self, file):
            Toml.parses += 1
            return toml.load(file)

        def loads(self, text):
            Toml.parses += 1
            return toml.loads(text)

    with open(path, "a", encoding="utf-8") as file:
        file.write("\n# seen for the first time\n")
    profile.tomllib = Toml()
    try:
        opened = bpy.ops.object.open_material_profile("EXEC_DEFAULT", filepath=path, group_index=0)
        reloaded = bpy.ops.object.reload_material_profile("EXEC_DEFAULT", group_index=0)
        unchanged = Toml.parses
        with open(path, "a", encoding="utf-8") as file:
            file.write("\n[Third]\nname = \"x\"\n")
        third = "Third" in profile.load_profiles(path)
        changed = Toml.parses - unchanged
    finally:
        profile.tomllib = toml
    dh.record("D_profile_parsed_once",
              unchanged == 1 and changed == 1 and third and kept
              and opened == reloaded == {"FINISHED"},
              {"parses": unchanged, "after_a_change": changed, "own_copy": kept})

    # ----- E -----
    bpy.ops.mesh.primitive_uv_sphere_add(location=(1.5, -20.25, 0.3), rotation=(0.3, 1.0, 2.0))
    ball = bpy.context.active_object
    ball.scale = (0.3, 2.0, 1.1)
    bpy.context.view_layer.update()
    for vertex in ball.data.vertices:
        vertex.select = vertex.index % 3 == 1
    want = [v for v in ball.data.vertices if v.select]
    got = pins._selected_vertices(ball.data)
    where = pins._world_points(ball, got)
    dh.record("E_picked_vertices_are_right",
              got.tolist() == [v.index for v in want] and len(want) > 50
              and where.tolist() == [list(ball.matrix_world @ v.co) for v in want],
              {"picked": len(want)})

    # ----- F, G -----
    texts, written = [], []
    for size in (4, 8):
        solver.clear()
        for graph in list(bpy.data.node_groups):
            bpy.data.node_groups.remove(graph)
        text = ", ".join(f"{1 + 10 * i}: 0 0 {-float(i * i)}" for i in range(size))
        tool("create_node_graph", name="Keys", graph={"nodes": [
            {"id": "Setup", "type": "output", "props": {}, "values": {}},
            {"id": "Fall", "type": "dynamic_parameter", "props": {"param_type": "GRAVITY"}, "values": {}},
            {"id": "Track", "type": "keyframes", "props": {"kind": "VECTOR"}, "values": {"keys": text}},
        ], "links": [["Track.value", "Fall.gravity"], ["Fall.scene", "Setup.scene"]]})
        tree = bpy.data.node_groups["Keys"]
        readers = [getattr(evaluate, held, None) for held in ("_read_keys", "_read_vector_keys")]
        for reader in readers:
            if reader is not None:
                reader.cache_clear()
        setup = service.evaluated(tree)
        texts.append({"keys": size, "errors": setup.errors, "reads": [
            None if reader is None else reader.cache_info().misses for reader in readers]})

        def write(stepwise):
            solver.clear()
            service.scene_nodes(bpy.context.scene).record = "{}"
            planner = service.Planner(service.evaluated(tree), json.loads(
                service.scene_nodes(bpy.context.scene).record or "{}"), bpy.context.scene)
            planner.plan()
            turns = sum(1 for _ in apply.step_through(planner)) if stepwise else (
                apply.run_steps(planner) and 0)
            state = dh.groups.get_addon_data(bpy.context.scene).state
            return (turns - len(planner.steps),
                    schedule.keyframes(bpy.context.scene, state, "GRAVITY"),
                    json.dumps(planner.record["scene"], sort_keys=True))

        _none, in_one, book = write(False)
        between, by_key, same_book = write(True)
        written.append({"keys": len(by_key), "between": between,
                        "same": in_one == by_key and book == same_book})
    dh.record("F_graph_keys_parsed_once",
              None not in texts[0]["reads"] and texts[0]["reads"] == texts[1]["reads"]
              and not any(row["errors"] for row in texts), {"rows": texts})
    dh.record("G_graph_keys_are_steps",
              [row["keys"] for row in written] == [5, 9]
              and all(row["between"] == row["keys"] - 1 and row["same"] for row in written),
              {"rows": written})

    # ----- H -----
    drawn = []
    for size in (8, 16):
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)
        mesh = bpy.data.meshes.new("Sheet")
        at = lambda i, j: j * size + i
        mesh.from_pydata([(i * 0.1, j * 0.1, 0) for j in range(size) for i in range(size)], [],
                         [(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1))
                          for j in range(size - 1) for i in range(size - 1)])
        obj = bpy.data.objects.new("Sheet", mesh)
        bpy.context.scene.collection.objects.link(obj)
        across = [at(i, 3) for i in range(6)]
        up = [at(2, j) for j in range(6)]
        with Counted(lines.fold_lines, "edge_keys", lambda edges, count: np.size(edges) // 2) as turned:
            lines.add_line(bpy.context.scene, obj, runs=[across], name="Across")
        lines.add_line(bpy.context.scene, obj, runs=[up, across[:2]], name="Up")
        ends, ids = lines.edge_ids(obj)
        by = {}
        for (a, b), line in zip(np.sort(ends, axis=1).tolist(), ids.tolist()):
            by.setdefault(line, set()).add((a, b))
        rows = {item.name: by.get(item.line_id) for item in obj.ppf_stitch_lines}
        edges_of = lambda run: {tuple(sorted(pair)) for pair in zip(run, run[1:])}
        try:
            lines.add_line(bpy.context.scene, obj, runs=[[0, size * size - 1]], name="None")
            refused = ""
        except ValueError as exc:
            refused = str(exc)
        try:
            lines.add_line(bpy.context.scene, obj, runs=[[0, size * size + 5]], name="None")
            outside = ""
        except ValueError as exc:
            outside = str(exc)
        drawn.append({"turned": turned.n, "refused": refused, "outside": outside,
                      "right": rows == {"Across": edges_of(across[1:]),
                                        "Up": edges_of(up) | edges_of(across[:2])}})
    dh.record("H_stitch_line_reads_its_own_edges",
              drawn[0]["turned"] == drawn[1]["turned"]
              and all(row["right"] and "has no edge" in row["refused"]
                      and "has no edge" in row["outside"] for row in drawn), {"rows": drawn})

    # ----- I -----
    solver.clear()
    refine, pc2 = mod("mesh_ops.refine_ops"), mod("core.pc2")
    cloth, objs = pinned_cloth_objects(dh, 2, subdivisions=6)
    for obj in objs:
        rest = np.array([v.co for v in obj.data.vertices], dtype=np.float32)
        frames = []
        for bend in (0.0, 0.05, 0.1):
            frame = rest.copy()
            frame[:, 2] += bend * np.sin(12.0 * rest[:, 0])
            frames.append(frame)
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, frames)
        pc2.setup_mesh_cache_modifier(obj, path, frame_start=1)
    before = [len(obj.data.polygons) for obj in objs]

    def whole():
        return all(os.path.exists(pc2.get_pc2_path(pc2.object_pc2_key_readonly(obj)))
                   and len(obj.modifiers) == 1 and len(obj.data.polygons) == n
                   for obj, n in zip(objs, before))

    kept_whole = [whole() for _ in refine.refine_steps(bpy.context, objs)]
    after = [len(obj.data.polygons) for obj in objs]
    dh.record("I_refining_clears_in_its_last_step",
              len(kept_whole) > 5 and all(kept_whole) and not whole()
              and all(a > b for a, b in zip(after, before)),
              {"steps": len(kept_whole), "whole": sum(kept_whole), "faces": [before, after]})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + stub_lib.FETCH_STUB_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
