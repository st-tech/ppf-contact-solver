# File: scenarios/bl_edit_lookups_once.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Editing operators over many objects and pins look each thing up once. Asked
# per object, a lookup walks the object list, the groups or the pins again, and
# the operator grows with the square of the scene.
#
# Each check counts calls and compares the answer, so it holds at this small
# size where the time it saves does not show.
#
#   A. add_pin_looks_up_from_one_walk: Add of a pin finds the pinned object of
#      a large group from one walk of the file, and adds that pin.
#   B. add_map_looks_up_from_one_walk: Add Material Map does too.
#   C. rigid_resolve_reads_pins_once: collecting the bodies of Resolve
#      Intersections resolves each pin once, and holds the pinned ones.
#   D. shell_resolve_looks_up_from_one_walk: so does collecting the shells of
#      Resolve All, with the pinned vertices held.
#   E. refused_emitters_read_groups_once: Add Selected as Emitters over the
#      members of a group reads the groups once, refuses each by name and adds
#      the one object that is in no group.
#   F. holds_read_groups_once: the lines along held edges read the groups once,
#      and not at all when nothing is held,
#      with the answer the same as object by object.
#
#   G. thread_reads_the_pattern_once_a_stage: laying thread along a stitch line
#      reads the piece once to place it, once to draw it and once to fasten it,
#      and looks up only the triangles along the line.
#   H. selecting_a_line_or_seam_looks_at_its_own_edges: Select Stitch Line and
#      Select Seam ask only the edges beside the ones to select, and select those.
#   I. copying_operations_redraws_nothing: Copy of a pin's operations leaves the
#      overlay as built, and Paste, which changes the pin, has it built again.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, importlib, sys, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def mod(name):
    return importlib.import_module(pkg + "." + name)


class counting:
    # Calls of owner.attr made from the file *site*, or from anywhere.
    def __init__(self, owner, attr, site=""):
        self.owner, self.attr, self.site = owner, attr, site
        self.calls = 0

    def __enter__(self):
        self.real = getattr(self.owner, self.attr)

        def wrapper(*args, **kwargs):
            if sys._getframe(1).f_code.co_filename.endswith(self.site):
                self.calls += 1
            return self.real(*args, **kwargs)

        setattr(self.owner, self.attr, wrapper)
        return self

    def __exit__(self, *exc):
        setattr(self.owner, self.attr, self.real)
        return False


class lookups:
    # Objects found by name, each a walk of the object list.
    def __enter__(self):
        self.real, self.calls = reg._cache, 0
        outer = self

        class Counted(dict):
            def get(self, *args):
                outer.calls += sys._getframe(1).f_code.co_name == "get_object_by_uuid"
                return dict.get(self, *args)

        reg._cache = Counted(self.real)
        return self

    def __exit__(self, *exc):
        reg._cache = self.real
        return False


try:
    groups = mod("models.groups")
    reg = mod("core.uuid_registry")
    ctx = bpy.context
    N = 12

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)

    def cube(name, x):
        verts = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6),
                 (0, 2, 6, 4), (1, 5, 7, 3)]
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        me.update()
        ob = bpy.data.objects.new(name, me)
        ob.location.x = x
        ctx.scene.collection.objects.link(ob)
        return ob

    def select(objs):
        ctx.view_layer.update()
        for o in ctx.view_layer.objects:
            o.select_set(o in objs)
        ctx.view_layer.objects.active = objs[0]

    def make_group(kind, objs):
        bpy.ops.object.create_group()
        root = groups.get_addon_data(ctx.scene)
        i = next(i for i in range(32)
                 if getattr(root, "object_group_%d" % i).active
                 and getattr(root, "object_group_%d" % i).uuid
                 == root.state.current_group_uuid)
        group = getattr(root, "object_group_%d" % i)
        group.object_type = kind
        select(objs)
        bpy.ops.object.add_objects_to_group("EXEC_DEFAULT", group_index=i)
        return group, i

    def pin(group, obj, name):
        obj.vertex_groups.new(name=name).add([0, 1, 2], 1.0, "REPLACE")
        item = group.pin_vertex_groups.add()
        item.name = groups.encode_vertex_group_identifier(obj.name, name)
        item.object_uuid = reg.get_object_uuid(obj)
        item.vg_hash = str(reg.compute_vg_hash(obj, name))
        return item

    solids = [cube("solid%02d" % i, 3 * i) for i in range(N)]
    solid, solid_index = make_group("SOLID", solids)
    for obj in solids[:-1]:
        pin(solid, obj, "P")
    shells = [cube("shell%02d" % i, 3 * i) for i in range(N)]
    for obj in shells:
        obj.location.y = 9
    shell, shell_index = make_group("SHELL", shells)
    for obj in shells:
        pin(shell, obj, "P")

    # A
    last = shells[-1]
    last.vertex_groups.new(name="Q").add([4, 5], 1.0, "REPLACE")
    shell.pin_vertex_group_items = "[%s][Q]" % last.name
    with lookups() as found:
        status = bpy.ops.object.add_pin_vertex_group(group_index=shell_index)
    added = shell.pin_vertex_groups[-1]
    record("A_add_pin_looks_up_from_one_walk",
           found.calls < N and status == {"FINISHED"}
           and len(shell.pin_vertex_groups) == N + 1
           and added.name == "[%s][Q]" % last.name
           and added.object_uuid == reg.get_object_uuid(last),
           {"lookups": found.calls, "pin": added.name})

    # B
    with lookups() as found:
        status = bpy.ops.object.ppf_add_material_map(slot=shell_index)
    record("B_add_map_looks_up_from_one_walk",
           found.calls < N and status == {"FINISHED"}
           and len(shell.material_maps) == 1
           and shell.material_maps[0].source_type != "ATTRIBUTE",
           {"lookups": found.calls})

    # C: the one lookup left per body is that of its contact length.
    rigid = mod("mesh_ops.intersection_ops")
    with counting(rigid, "resolve_pin") as resolved, lookups() as found:
        bodies, _objects, held, skipped = rigid.collect_bodies(
            ctx, selected_only=False, clearance=1.0)
    record("C_rigid_resolve_reads_pins_once",
           resolved.calls <= N and found.calls <= N and not skipped
           and held == {o.name: rigid.HELD_PINNED for o in solids[:-1]}
           and [b.movable for b in bodies] == [False] * (N - 1) + [True],
           {"pins_resolved": resolved.calls, "lookups": found.calls,
            "held": sorted(held)})

    # D: the basis, the matrices and the read itself each from a walk of the
    # file; the one lookup left per object is that of its contact length.
    deform = mod("mesh_ops.shell_intersection_ops")
    with lookups() as found:
        read = deform.collect_scene(ctx, selected_only=False, clearance=1.0)
    record("D_shell_resolve_looks_up_from_one_walk",
           found.calls <= 2 * N
           and read.pinned == {o.name_full: 3 for o in shells[:-1]} | {last.name_full: 5}
           and sorted(s.name for s in read.surfaces) == sorted(o.name for o in shells + solids),
           {"lookups": found.calls, "pinned": read.pinned})

    # E
    free = cube("free", -9)
    fluid = mod("models.fluid_sims")
    sim = fluid.add_sim(groups.get_addon_data(ctx.scene).state) or \
        groups.get_addon_data(ctx.scene).state.fluid_sims[0]
    select(shells + [free])
    said = ""
    with counting(groups, "iterate_active_object_groups", "fluid_sims.py") as walks:
        try:
            bpy.ops.scene.fluid_emitter_add()
        except RuntimeError as error:
            said = str(error)
    record("E_refused_emitters_read_groups_once",
           walks.calls == 1 and [e.name for e in sim.emitters] == ["free"]
           and all("'%s' cannot be an emitter" % o.name in said for o in shells)
           and said.count("it is in the dynamics group") == N,
           {"walks": walks.calls, "said": said[:300]})

    # F
    hold = mod("mesh_ops.hold_ops")
    drawn = mod("ui.dynamics.overlay_geometry.pins")
    depsgraph = ctx.evaluated_depsgraph_get()
    with counting(hold, "iterate_active_object_groups") as idle:
        batches = drawn._build_hold_batches(ctx.scene, depsgraph, 0)
    shell.pin_vertex_groups[2].follow_name = solids[0].name
    shell.pin_vertex_groups[N].follow_name = solids[0].name
    solid.pin_vertex_groups[1].follow_name = solids[0].name
    with counting(hold, "iterate_active_object_groups") as walks:
        drawn._build_hold_batches(ctx.scene, depsgraph, 0)
    pieces = shells + solids[:3] + [free]
    each = [hold.slots(ctx.scene, obj) for obj in pieces]
    slots = hold.slots_of_all(ctx.scene, pieces) if hasattr(hold, "slots_of_all") else each
    record("F_holds_read_groups_once",
           idle.calls == 0 and batches == [] and walks.calls == 1 and slots == each
           and [i for i, own in enumerate(slots) if own] == [2, N - 1]
           and slots[N - 1] == {last.vertex_groups["Q"].index},
           {"idle": idle.calls, "walks": walks.calls, "slots": [sorted(s) for s in slots]})

    # G
    n = 20
    verts = [(i / (n - 1), j / (n - 1), 0.0) for j in range(n) for i in range(n)]
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)
             for j in range(n - 1) for i in range(n - 1)]
    me = bpy.data.meshes.new("cloth")
    me.from_pydata(verts, [], faces)
    cloth = bpy.data.objects.new("cloth", me)
    ctx.scene.collection.objects.link(cloth)
    select([cloth])
    lines, stitch, fasten = mod("mesh_ops.stitch_line_ops"), mod("mesh_ops.stitch_ops"), mod("mesh_ops.fasten_ops")
    row = list(range(n * 10, n * 11))
    lines.add_line(ctx.scene, cloth, runs=[row], name="Row")
    edges_looked_at = [0]

    def least(*args):
        edges_looked_at[0] += 1
        return min(*args)

    stitch.min = least
    try:
        with counting(fasten, "_triangles") as reads:
            laid = stitch.topstitch(ctx.scene, cloth, line="Row")
    finally:
        del stitch.min
    record("G_thread_reads_the_pattern_once_a_stage",
           reads.calls <= 3 and edges_looked_at[0] <= 12 * n
           and laid["stitches"] > 100 and laid["off_cloth"] == 0,
           {"reads": reads.calls, "edges": edges_looked_at[0], "laid": laid})

    # H
    seams = mod("mesh_ops.seam_ops")
    asked = {}
    for owner, name, real in ((seams, "frozenset", frozenset), (lines, "sorted", sorted)):
        asked[name] = 0

        def counted(value, name=name, real=real):
            asked[name] += 1
            return real(value)

        setattr(owner, name, counted)
    try:
        seams._select_chain(cloth, row)
        chain = [tuple(sorted(e.vertices)) for e in me.edges if e.select]
        for v in me.vertices:
            v.select = True
        bpy.ops.object.stitch_line_select(index=0)
        bpy.ops.object.mode_set(mode="OBJECT")
        line = [tuple(sorted(e.vertices)) for e in me.edges if e.select]
    finally:
        del seams.frozenset, lines.sorted
    wanted = [(a, a + 1) for a in row[:-1]]
    record("H_selecting_a_line_or_seam_looks_at_its_own_edges",
           sorted(chain) == wanted and sorted(line) == wanted
           and max(asked.values()) <= 8 * n,
           {"asked": asked, "chain": len(chain), "line": len(line)})

    # I
    state = groups.get_addon_data(ctx.scene).state
    shell.pin_vertex_groups_index = 0
    for _ in range(3):
        op = shell.pin_vertex_groups[0].operations.add()
        op.op_type = "SPIN"
    versions = [state.overlay_version]
    bpy.ops.object.copy_pin_ops(group_index=shell_index)
    versions.append(state.overlay_version)
    shell.pin_vertex_groups_index = 1
    bpy.ops.object.paste_pin_ops(group_index=shell_index)
    versions.append(state.overlay_version)
    record("I_copying_operations_redraws_nothing",
           versions[0] == versions[1] < versions[2]
           and [o.op_type for o in shell.pin_vertex_groups[1].operations] == ["SPIN"] * 3,
           {"versions": versions})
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
