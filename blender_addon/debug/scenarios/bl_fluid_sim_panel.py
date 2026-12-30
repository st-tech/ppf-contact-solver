# File: scenarios/bl_fluid_sim_panel.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Fluid Simulator panel, the group's pick of a simulator, and what Transfer
# encodes for both. It starts no solve and connects to no server. The panel's
# draw functions are called with a recording stand-in for Blender's layout.
#
# Subtests:
#   A. the_buttons_work: the panel's four operators add two simulators with
#      names of their own, add the selected closed mesh as an emitter, refuse
#      an open one, and take both out again.
#   B. the_link_survives_a_rename: a group that picked a simulator names it by
#      its new name after a rename, and by its old one once it is removed. A new
#      simulator of that name is picked again.
#   C. the_panel_says_what_is_wrong: the panel names the influenced group; an
#      emitter whose object is deleted or joins a group is marked; a group
#      whose simulator is gone shows it; a Rod group says how many strands it
#      stands for; a Sand group is offered no simulator.
#   D. the_payload_is_exact: every key of the wire, the axes turned from Z up
#      to Y up, the emitter's matrices at every solve frame against Blender's
#      own, its triangles outward (positive volume in the world) for a plain, a
#      mirrored and an inside-out mesh, and its window in seconds.
#   E. refused_by_name: a missing simulator, a Sand group that carries one, an
#      open mesh, faces that disagree, a scale of 0, a shape that changes and a
#      window before the starting frame each stop the encode with a sentence
#      that names the group or the emitter; the playhead is put back.
#   F. a_change_needs_a_new_transfer: the parameter hash changes with a setting,
#      with the group's pick and with the emitter's motion, and is stable
#      otherwise.
#   G. tools_api_nodes_and_profile: the MCP tools and the Python API read back
#      what they wrote and refuse an unknown name and an empty call; a graph
#      from the scene checks clean, writes nothing when applied, makes the
#      simulator again after it is removed and takes it out when the node goes;
#      a scene profile restores the settings and keeps the group's pick.
#   H. show_grid_needs_no_simulation: the preview has three sizes or more and
#      the legend's counts add up to its cells; it follows a setting and an
#      object that moved, and is not built again when nothing changed or only
#      an object outside the simulator moved; the
#      smallest triangle sets the cell within both limits, the panel says which
#      rule decided, and Transfer sends that very size.
#   I. solids_and_rigid_bodies_take_part: a Solid and a Rigid group each show the
#      pick, take it from the Python API and from the MCP tool, keep it through a
#      node graph that is applied after they lost it, and are in the payload.
#   J. the_kept_grid_follows_who_takes_part: the preview is another one after
#      the starting frame changes what blows, an emitter joins a group, and an
#      object is hidden and shown again.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True
# Nothing in it is backend-specific: it starts no solve.
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import os
import traceback
import types

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


class Layout:
    # A recording stand-in for a bpy UILayout. Nothing is drawn.
    def __init__(self):
        self.items = []

    def _sub(self, *args, **kw):
        child = Layout()
        self.items.append(("sub", child, None))
        return child

    box = row = column = split = _sub

    def label(self, text="", icon="NONE", **kw):
        self.items.append(("label", text, icon))

    def prop(self, owner, name, **kw):
        self.items.append(("prop", name, None))

    def prop_search(self, owner, name, data, search, **kw):
        self.items.append(("prop", name, search))

    def operator(self, idname, **kw):
        self.items.append(("operator", idname, None))
        return types.SimpleNamespace()

    def template_list(self, kind, *args, **kw):
        self.items.append(("list", kind, None))

    def separator(self, **kw):
        pass


def flat(layout):
    out = []
    for kind, value, extra in layout.items:
        out.extend(flat(value) if kind == "sub" else [(kind, value, extra)])
    return out


def mod(name):
    return __import__(pkg + "." + name, fromlist=["_"])


def refusal(call):
    try:
        call()
    except (ValueError, RuntimeError) as exc:
        return str(exc)
    return ""


try:
    dh = DriverHelpers(pkg, result)
    solver = dh.api.solver
    model, panel = mod("models.fluid_sims"), mod("ui.dynamics.fluid_sim_panel")
    panels, params = mod("ui.dynamics.panels"), mod("core.encoder.params")
    tools = mod("mcp.decorators").get_handler_registry()
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    dh.save_blend(PROBE_DIR, "fluid_sim_panel.blend")
    root = dh.configure_state(project_name="fluid_sim_panel", frame_count=11)
    state = root.state
    ctx = types.SimpleNamespace(scene=scene, region=None, preferences=bpy.context.preferences)

    def tool(name, /, **arguments):
        return tools[name]["func"](arguments)

    def must(name, /, **arguments):
        answer = tool(name, **arguments)
        if isinstance(answer, dict) and answer.get("status") == "error":
            raise RuntimeError(f"{name}: {answer.get('message')}")
        return answer

    def mesh(name, make=bpy.ops.mesh.primitive_cube_add, **kw):
        make(**kw)
        bpy.context.object.name = name
        return bpy.context.object

    def pick(*objects):
        bpy.ops.object.select_all(action="DESELECT")
        for o in objects:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objects[0]

    def rows(group):
        layout = Layout()
        panels._draw_fluid_sim_pick(layout, state, group)
        return flat(layout)

    def sim_rows():
        layout = Layout()
        panel.draw_sim(layout, bpy.context, model.active_sim(state))
        return flat(layout)

    def said(items):
        # draw_wrapped cuts a sentence over several labels.
        return " ".join(value for kind, value, _ in items if kind == "label")

    def payload():
        bpy.context.view_layer.update()
        return params._build_param_dict(bpy.context)["fluid_sim"]["sims"]

    def volume(entry, matrix):
        p = np.asarray(entry["vert"], float) @ matrix[:, :3].T + matrix[:, 3]
        a, b, c = (p[entry["face"][:, k].astype(int)] for k in range(3))
        return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)

    sheet = mesh("Sheet", bpy.ops.mesh.primitive_grid_add, x_subdivisions=4, y_subdivisions=4)
    cube = mesh("Cube", size=1.0, location=(1.0, 2.0, 3.0))
    open_mesh = mesh("Open", bpy.ops.mesh.primitive_plane_add)
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    group = root.object_group_0

    # ----- A --------------------------------------------------------
    bpy.ops.scene.fluid_sim_add()
    bpy.ops.scene.fluid_sim_add()
    names = [s.name for s in state.fluid_sims]
    pick(cube)
    bpy.ops.scene.fluid_emitter_add()
    added = [model.emitter_name(e) for e in model.active_sim(state).emitters]
    pick(open_mesh)
    why = refusal(bpy.ops.scene.fluid_emitter_add)
    bpy.ops.scene.fluid_emitter_remove()
    left = [len(model.active_sim(state).emitters), len(scene.objects)]
    bpy.ops.scene.fluid_sim_remove()
    left += [len(state.fluid_sims), bpy.ops.scene.fluid_emitter_remove.poll()]
    dh.record("A_the_buttons_work",
              names == ["Fluid", "Fluid 2"] and added == ["Cube"] and "not closed" in why
              and left == [0, 3, 1, False],
              {"names": names, "added": added, "refused": why, "left": left})

    # ----- B --------------------------------------------------------
    cloth.param.fluid_sim = "Fluid"
    state.fluid_sims[0].name = "Air"
    seen = [cloth.param.fluid_sim]
    model.remove_sim(state, 0)
    seen += [cloth.param.fluid_sim, model.picks_missing_sim(group)]
    solver.add_fluid_sim("Air")
    seen += [cloth.param.fluid_sim, model.picks_missing_sim(group)]
    dh.record("B_the_link_survives_a_rename", seen == ["Air", "Air", True, "Air", False], {"seen": seen})

    # ----- C --------------------------------------------------------
    solver.set_fluid_emitter("Air", "Cube", velocity=(1.0, 2.0, 3.0),
                             use_frame_range=True, frame_start=3, frame_end=9)
    fine = sim_rows()
    at_rest = []
    for speed in ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)):
        solver.set_fluid_emitter("Air", "Cube", velocity=speed)
        at_rest.append("It does nothing yet" in said(sim_rows()))
    solver.set_fluid_emitter("Air", "Cube", velocity=(1.0, 2.0, 3.0))
    picker = rows(group)
    ball = mesh("Ball")
    solver.set_fluid_emitter("Air", "Ball")
    static = solver.create_group("Walls", "STATIC")
    static.add("Ball")
    in_group = said(sim_rows())
    must("delete_group", group_uuid=static.uuid)
    bpy.data.objects.remove(ball)
    gone = said(sim_rows())
    model.remove_emitter(state.fluid_sims[0], 1)
    solver.create_group("Rope", "ROD")
    rope = root.object_group_1
    rod = [rows(rope)]
    rope.fluid_sim = "Air"
    rope.rod_density = 0.1
    rod.append(rows(rope))
    rope.strand_diameter = 0.01
    rod.append(said(rows(rope)))
    rope.fluid_sim = ""
    rope.object_type = "SAND"
    sand = rows(rope)
    held = group.fluid_sim_uuid
    group.fluid_sim_uuid = "gone"
    missing = said(rows(group))
    group.fluid_sim_uuid = held
    state.show_fluid_grid_expert = state.show_fluid_pressure = True
    solver.set_fluid_sim("Air", cell_from="TRIANGLE")
    settings = {v for kind, v, _ in fine + sim_rows() if kind == "prop"}
    solver.set_fluid_sim("Air", cell_from="VALUE")
    # The speed is drawn in place of the velocity while the object aims.
    solver.set_fluid_emitter("Air", "Cube", aim="OBJECT")
    settings |= {v for kind, v, _ in sim_rows() if kind == "prop"}
    solver.set_fluid_emitter("Air", "Cube", aim="WORLD")
    dh.record("C_the_panel_says_what_is_wrong",
              "Influences: Cloth" in said(fine) and at_rest == [True, False] and set(model.SETTINGS) <= settings
              and set(model.EMITTER_SETTINGS) <= settings and not any(i == "ERROR" for _, _, i in fine)
              and ("prop", "fluid_sim", "fluid_sims") in picker
              and "in the dynamics group 'Walls'" in in_group and "no longer in the file" in gone
              and ("prop", "fluid_sim", "fluid_sims") in rod[0]
              and not any(v == "strand_diameter" for _, v, _ in rod[0])
              and ("prop", "strand_diameter", None) in rod[1]
              and "15,303 strands of 0.08 mm" in said(rod[1]) and "1 strand of 10 mm" in rod[2]
              and sand == [] and "The fluid simulator 'Air' is gone" in missing,
              {"fine": fine, "at_rest": at_rest, "picker": picker, "in_group": in_group, "gone": gone, "rod": rod, "sand": sand,
               "missing": missing})
    must("delete_group", group_uuid=root.object_group_1.uuid)

    # ----- D --------------------------------------------------------
    solver.set_fluid_sim("Air", cell_size=0.05, max_cells=9000, wind=(1.0, 2.0, 3.0), vorticity=0.5,
                         detail=2.0, surface_cells=5, levels=6, rebuild_every=2,
                         max_iterations=300, residual=1e-6, residual_speed=0.5, sweeps=3,
                         stop_unsolved=True, two_way=False)
    parent = bpy.data.objects.new("Arm", None)
    scene.collection.objects.link(parent)
    cube.parent = parent
    cube.scale = (1.0, 2.0, 0.5)
    parent.keyframe_insert("rotation_euler", frame=1)
    parent.rotation_euler = (0.3, 1.0, 2.0)
    parent.location = (4.0, 0.0, 1.0)
    parent.keyframe_insert("rotation_euler", frame=11)
    scene.frame_set(1)
    sim, = payload()
    entry, = sim["emitters"]
    turn = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    apart = []
    for k in range(11):
        scene.frame_set(1 + k)
        world = np.array(cube.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world)
        apart.append(float(np.abs(entry["transforms"][k] - turn @ world[:3]).max()))
    scene.frame_set(1)
    volumes = [volume(entry, np.asarray(entry["transforms"][0], float))]
    cube.scale.x = -1.0
    entry_m, = payload()[0]["emitters"]
    volumes.append(volume(entry_m, np.asarray(entry_m["transforms"][0], float)))
    cube.scale.x = 1.0
    cube.data.flip_normals()
    entry_i, = payload()[0]["emitters"]
    volumes.append(volume(entry_i, np.asarray(entry_i["transforms"][0], float)))
    cube.data.flip_normals()
    fps = 100.0
    want = {"name": "Air", "max_cells": 9000, "wind": [1.0, 3.0, -2.0], "vorticity": 0.5,
            "detail": 2.0, "surface_cells": 5, "levels": 6, "rebuild_every": 2,
            "max_iterations": 300, "residual": 1e-6, "residual_speed": 0.5, "sweeps": 3,
            "stop_unsolved": True, "two_way": False,
            "objects": [group.assigned_objects[0].uuid], "strand_diameter": {}}
    wrong = {k: sim.get(k) for k, v in want.items() if sim.get(k) != v}
    near = (abs(sim["cell_size"] - 0.05) < 1e-7 and abs(sim["air_density"] - 1.2) < 1e-6
            and abs(entry["start"] - 2 / fps) < 1e-9 and abs(entry["end"] - 8 / fps) < 1e-9
            and abs(entry["dt"] - 1 / fps) < 1e-12 and entry["t0"] == 0.0)
    dh.record("D_the_payload_is_exact",
              not wrong and near and entry["velocity"] == [1.0, 3.0, -2.0] and entry["name"] == "Cube"
              and entry["vert"].shape == (8, 3) and entry["vert"].dtype == np.float32
              and entry["face"].shape == (12, 3) and entry["face"].dtype == np.uint32
              and entry["transforms"].shape == (11, 3, 4) and max(apart) < 1e-5
              and all(abs(v - 1.0) < 1e-4 for v in volumes),
              {"wrong": wrong, "apart": apart, "volumes": volumes,
               "entry": {k: v for k, v in entry.items() if k not in ("vert", "face", "transforms")}})

    # ----- E --------------------------------------------------------
    refused = {}
    scene.frame_set(1)
    held = group.fluid_sim_uuid
    group.fluid_sim_uuid = "gone"
    refused["missing"] = refusal(payload)
    group.fluid_sim_uuid = held
    curve = bpy.data.objects.new("Line", bpy.data.curves.new("Line", "CURVE"))
    curve.data.splines.new("POLY").points.add(3)
    for k, point in enumerate(curve.data.splines[0].points):
        point.co = (0.1 * k, 5.0, 0.0, 1.0)
    scene.collection.objects.link(curve)
    rope = solver.create_group("Rope", "ROD")
    rope.add("Line")
    root.object_group_1.fluid_sim = "Air"
    root.object_group_1.strand_diameter = 0.002
    with_rod, = payload()
    refused["rod_sent"] = (len(with_rod["objects"]) == 2 and with_rod["strand_diameter"] == {
        root.object_group_1.assigned_objects[0].uuid: root.object_group_1.strand_diameter})
    root.object_group_1.object_type = "SAND"
    refused["sand"] = refusal(payload)
    must("delete_group", group_uuid=rope.uuid)
    good = cube.data
    cube.data = open_mesh.data
    refused["open"] = refusal(payload)
    cube.data = good.copy()
    cube.data.polygons[0].flip()
    refused["disagree"] = refusal(payload)
    cube.data = good
    cube.scale.y = 0.0
    refused["scale"] = refusal(payload)
    cube.scale.y = 2.0
    cube.data = good.copy()
    cube.shape_key_add(name="Basis")
    key = cube.shape_key_add(name="Big")
    key.data[0].co.x += 0.5
    for frame, value in ((1, 0.0), (11, 1.0)):
        key.value = value
        key.keyframe_insert("value", frame=frame)
    scene.frame_set(1)
    refused["shape"] = refusal(payload)
    refused["playhead"] = scene.frame_current
    cube.data = good
    state.use_scene_frame_start = False
    state.frame_start = 5
    refused["window"] = refusal(payload)
    state.frame_start = 1
    words = {"missing": ("'Cloth'", "'Air'"), "sand": ("'Rope'", "no surface"),
             "open": ("'Air'", "'Cube'", "not closed"), "disagree": ("'Cube'", "same way"),
             "scale": ("'Cube'", "scale is 0"), "shape": ("'Cube'", "shape changes at frame"),
             "window": ("'Cube'", "starting frame 5")}
    dh.record("E_refused_by_name",
              all(all(w in refused[k] for w in part) for k, part in words.items())
              and refused["rod_sent"] and refused["playhead"] == 1 and refusal(payload) == "", refused)

    # ----- F --------------------------------------------------------
    def hashed():
        bpy.context.view_layer.update()
        return params.encode_param_with_hash(bpy.context)[1]

    first, again = hashed(), hashed()
    solver.set_fluid_sim("Air", vorticity=0.25)
    changed = [hashed()]
    cloth.param.fluid_sim = ""
    changed.append(hashed())
    cloth.param.fluid_sim = "Air"
    cube.location.z += 0.5
    changed.append(hashed())
    dh.record("F_a_change_needs_a_new_transfer",
              first == again and len({first, *changed}) == 4, {"hashes": [first, again, *changed]})

    # ----- G --------------------------------------------------------
    walls = solver.create_group("Walls", "STATIC")
    must("set_group_material_properties", group_uuid=walls.uuid, properties={"fluid_sim": "Air"})
    takes_static = must("get_group_material_properties", group_uuid=walls.uuid)["properties"]["fluid_sim"]["value"]
    must("delete_group", group_uuid=walls.uuid)
    held = must("list_fluid_sims")
    api = solver.get_fluid_sims()
    no = [refusal(lambda: solver.set_fluid_sim("Nope", vorticity=0.1)),
          refusal(lambda: setattr(cloth.param, "fluid_sim", "Nope")),
          tool("set_group_material_properties", group_uuid=cloth.uuid,
               properties={"fluid_sim": "Nope"}).get("message", ""),
          refusal(lambda: solver.set_fluid_sim("Air")), refusal(lambda: solver.add_fluid_sim("Air")),
          tool("set_fluid_emitter", fluid_sim="Air", object_name="Sheet").get("message", "")]
    must("node_graph_from_scene", name="G")
    checked = must("check_node_graph", name="G")
    steps = [checked["valid"], checked["changes"], must("apply_node_graph", name="G")["change_count"]]
    solver.remove_fluid_sim("Air")
    must("apply_node_graph", name="G")
    steps.append(solver.get_fluid_sims() == api)
    graph = must("get_node_graph", name="G")["graph"]
    keep = [n for n in graph["nodes"] if n["type"] not in ("fluid_sim", "fluid_emitter")]
    for n in keep:
        n.get("values", {}).pop("fluid_sim", None)
    ids = {n["id"] for n in keep}
    must("set_node_graph", name="G", graph={
        "nodes": keep, "links": [k for k in graph["links"] if all(e.rsplit(".", 1)[0] in ids for e in k)]})
    must("apply_node_graph", name="G")
    steps += [len(solver.get_fluid_sims()), cloth.param.fluid_sim]
    must("detach_node_graph")

    solver.add_fluid_sim("Air", cell_size=0.05, vorticity=0.25)
    cloth.param.fluid_sim = "Air"
    path = os.path.join(PROBE_DIR, "fluid.toml")
    must("save_profile", kind="SCENE", name="A", path=path)
    solver.set_fluid_sim("Air", vorticity=0.7)
    solver.add_fluid_sim("Extra")
    must("load_profile", kind="SCENE", name="A", path=path)
    loaded = [[s["name"], s["vorticity"]] for s in solver.get_fluid_sims()]
    kept = [cloth.param.fluid_sim, model.picks_missing_sim(group)]
    solver.clear()
    dh.record("G_tools_api_nodes_and_profile",
              takes_static == "Air" and held["fluid_sims"] == api and held["groups_without_sim"] == [] and api[0]["vorticity"] == 0.25
              and all(no) and steps == [True, [], 0, True, 0, ""]
              and loaded == [["Air", 0.25]] and kept == ["Air", False] and len(state.fluid_sims) == 0,
              {"list": held, "refusals": no, "steps": steps, "checked": checked, "loaded": loaded,
               "kept": kept, "takes_static": takes_static})

    # ----- H --------------------------------------------------------
    grids = __import__(pkg + ".ui.dynamics.fluid_grid_preview", fromlist=["preview"])
    encoder = __import__(pkg + ".core.fluid_sim", fromlist=["cell_choice"])
    solver.add_fluid_sim("Air", cell_size=0.05)
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    cloth.param.fluid_sim = "Air"
    sim = state.fluid_sims[0]
    state.fluid_grid_show = True

    def now():
        bpy.context.view_layer.update()
        return grids.preview(bpy.context, sim)

    first = now()
    counts = [s["cells"] for s in must("get_fluid_grid", name="Air")["sizes"]]
    drawn = __import__(pkg + ".core.fluid_view", fromlist=["draw_grid"]).draw_grid(
        first.grid, first.box, 1, 0.5)
    facts = {"kept": now() is first, "cells": first.grid.cells, "counts": counts,
             "drawn": [int(c) for _, _, c in drawn.sizes]}
    # An object the simulator never sees, moved: the same triangles.
    bystander = bpy.data.objects.new("Bystander", None)
    bpy.context.scene.collection.objects.link(bystander)
    now()
    bystander.location.x = 3.0
    facts["kept"] = facts["kept"] and now() is first
    sim.surface_cells = 12
    facts["margin"] = now().grid.cells
    sim.surface_cells = 4
    bpy.data.objects["Sheet"].location.x += 0.4
    facts["moved"] = [float(v) for v in now().box[0] - first.box[0]]
    rules = {}
    sim.cell_from = "TRIANGLE"
    for rule, per_edge, smallest, most in (
            ("TRIANGLE", 1.0, 1e-4, 100_000_000), ("SMALLEST_CELL", 1.0, 0.9, 4_000_000),
            ("MAX_CELLS", 16.0, 1e-4, 1_500_000)):
        sim.cells_per_edge, sim.smallest_cell, sim.max_cells = per_edge, smallest, most
        found = now().choice
        rules[rule] = [found.rule, found.cell, found.grid.cells, encoder.describe_choice(found)]
    shown = rules["MAX_CELLS"][3] in said(sim_rows())
    sent = payload()[0]["cell_size"]
    dh.record("H_show_grid_needs_no_simulation",
              facts["kept"] and len(counts) >= 3 and sum(counts) == facts["cells"] == sum(facts["drawn"])
              and facts["margin"] > facts["cells"] and max(map(abs, facts["moved"])) > 0.35
              and all(k == v[0] for k, v in rules.items()) and rules["SMALLEST_CELL"][1] >= 0.9 - 1e-6
              and rules["MAX_CELLS"][2] <= 0.33 * 1_500_000 and shown
              and abs(sent - rules["MAX_CELLS"][1]) < 1e-9,
              {"facts": facts, "rules": rules, "shown": shown, "sent": sent})

    # ----- J --------------------------------------------------------
    # The kept preview against one worked out from nothing, after each change
    # of who takes part that moves no object.
    sim.cell_from, sim.max_cells = "VALUE", 4_000_000
    late = mesh("Late", size=1.0, location=(6.0, 0.0, 0.0))
    pick(late)
    bpy.ops.scene.fluid_emitter_add()
    state.use_scene_frame_start = False
    state.frame_start = 1
    row = next(e for e in sim.emitters if model.emitter_name(e) == "Late")
    row.use_frame_range, row.frame_start, row.frame_end = True, 5, 9
    stale = {}

    def follows(label):
        kept = now()
        grids._forget()
        fresh = now()
        stale[label] = [float(kept.box[1][0]), float(fresh.box[1][0])]

    now()
    state.frame_start = 5
    follows("starting_frame")
    other = solver.create_group("Other", "SHELL")
    now()
    other.add("Late")
    follows("emitter_joins_a_group")
    far = mesh("Far", size=1.0, location=(9.0, 0.0, 0.0))
    cloth.add("Far")
    now()
    far.hide_viewport = True
    follows("hidden")
    far.hide_viewport = False
    follows("shown_again")
    dh.record("J_the_kept_grid_follows_who_takes_part",
              len(stale) == 4 and all(abs(a - b) < 1e-6 for a, b in stale.values()), stale)
    state.fluid_grid_show = False
    solver.clear()

    # ----- I --------------------------------------------------------
    solver.add_fluid_sim("Air", cell_size=0.05)
    seen = {}
    for kind, how in (("SOLID", "api"), ("PDRD", "tool")):
        body = mesh("Body " + kind, bpy.ops.mesh.primitive_ico_sphere_add, radius=0.3)
        made = solver.create_group("Group " + kind, kind)
        made.add(body.name)
        own = next(g for g in (root.object_group_0, root.object_group_1) if g.uuid == made.uuid)

        def choose(value):
            if how == "api":
                made.param.fluid_sim = value
            else:
                must("set_group_material_properties", group_uuid=made.uuid, properties={"fluid_sim": value})

        shown = ("prop", "fluid_sim", "fluid_sims") in rows(own)
        choose("Air")
        must("node_graph_from_scene", name="S " + kind)
        choose("")
        lost = payload()[0]["objects"]
        must("apply_node_graph", name="S " + kind)
        back = must("get_group_material_properties", group_uuid=made.uuid)["properties"]["fluid_sim"]["value"]
        must("detach_node_graph")
        seen[kind] = [shown, own.assigned_objects[0].uuid in lost, back,
                      own.assigned_objects[0].uuid in payload()[0]["objects"]]
    dh.record("I_solids_and_rigid_bodies_take_part",
              all(v == [True, False, "Air", True] for v in seen.values()) and len(seen) == 2
              and "Influences: Group SOLID, Group PDRD" in said(sim_rows()), {"seen": seen,
              "said": said(sim_rows())})
    solver.clear()

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
