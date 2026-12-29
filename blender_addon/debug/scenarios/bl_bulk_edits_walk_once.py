# File: scenarios/bl_bulk_edits_walk_once.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Operators and object-level bookkeeping walk the scene once, not once per
# object, pin, vertex group or pair of points.
#
# Each check counts calls, so it holds at this small size where the time it
# saves does not show.
#
#   A. first_update_syncs_names_once: the depsgraph handler syncs the stored
#      names of every updated object in one walk (a file just opened updates
#      each object for the first time), and the names still follow a rename.
#   B. settle_warms_lookup_cache: the settle pass records every UUID's owner,
#      a new UUID is recorded when made, and asking again walks no object list.
#   C. add_objects_reads_other_groups_once: Add Selected Objects reads the
#      other groups' members once, and still refuses an object of another one.
#   D. scan_resolves_members_once: a scan of many objects resolves each group
#      entry once, with the same pin exemptions and dependents, and the MCP
#      dependents read does the same.
#   E. save_lists_temp_folder_once: the save-post migration lists the temp
#      folder once for every object, and still moves the pin captures.
#   F. vertex_groups_walk_once: the pinned-vertex and rename scans read the
#      vertices once, with the same answers as a walk per group.
#   G. surface_defects_bulk_read: the surface check builds no BMesh and counts
#      boundary, non-manifold, folded and flipped edges as before.
#   H. rod_snap_compares_near_pairs: the closest point between two rods is
#      found without comparing every point with every segment in Python.
#   I. mcp_bulk_calls_search_names_once: add_objects_to_group and scan_meshes
#      given many names walk the object list a fixed number of times instead
#      of searching it once per name, and answer as before.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, sys, tempfile, traceback, importlib
import numpy
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def mod(name):
    return importlib.import_module(pkg + "." + name)


class counting:
    def __init__(self, owner, attr, when=None):
        self.owner, self.attr, self.when = owner, attr, when
        self.calls = 0

    def __enter__(self):
        self.real = getattr(self.owner, self.attr)

        def wrapper(*args, **kwargs):
            if self.when is None or self.when(*args):
                self.calls += 1
            return self.real(*args, **kwargs)

        setattr(self.owner, self.attr, wrapper)
        return self

    def __exit__(self, *exc):
        setattr(self.owner, self.attr, self.real)
        return False


try:
    groups = mod("models.groups")
    reg = mod("core.uuid_registry")
    clean = mod("mesh_ops.cleaning_ops")
    snap = mod("mesh_ops.snap_ops")
    utils = mod("core.utils")
    pc2 = mod("core.pc2")
    encoder_mesh = mod("core.encoder.mesh")
    ctx = bpy.context

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)

    def mesh_object(name, verts, faces, edges=()):
        me = bpy.data.meshes.new(name + "Mesh")
        me.from_pydata(verts, list(edges), faces)
        me.update()
        ob = bpy.data.objects.new(name, me)
        ctx.scene.collection.objects.link(ob)
        return ob

    def quad(name, x, extra=()):
        verts = [(x, 0, 0), (x + 1, 0, 0), (x + 1, 1, 0), (x, 1, 0)]
        return mesh_object(name, verts + list(extra), [(0, 1, 2, 3)])

    def select(objs):
        ctx.view_layer.update()
        for o in ctx.view_layer.objects:
            o.select_set(False)
        for o in objs:
            o.select_set(True)
        if objs:
            ctx.view_layer.objects.active = objs[0]

    def make_group():
        bpy.ops.object.create_group()
        root = groups.get_addon_data(ctx.scene)
        for i in range(32):
            group = getattr(root, "object_group_%d" % i)
            if group.active and group.uuid == root.state.current_group_uuid:
                group.object_type = "SHELL"
                return group, i

    N = 12
    objs = [quad("bulk%d" % i, 2 * i) for i in range(N)]
    other = quad("other", -4)
    first, first_index = make_group()
    second, second_index = make_group()

    # C
    select([other])
    bpy.ops.object.add_objects_to_group(group_index=second_index)
    group_class = type(first)
    with counting(group_class, "ensure_uuid") as ensured:
        select(objs + [other])
        bpy.ops.object.add_objects_to_group(group_index=first_index)
    member_names = sorted(a.name for a in first.assigned_objects)
    record("C_add_objects_reads_other_groups_once",
           ensured.calls <= 4 and member_names == sorted(o.name for o in objs),
           {"ensure_uuid_calls": ensured.calls, "members": member_names})

    # A
    ctx.view_layer.update()
    reg._prev_names.clear()
    handler_walks = lambda scene: (
        sys._getframe(2).f_code.co_filename.endswith("uuid_registry.py"))
    with counting(groups, "iterate_active_object_groups", handler_walks) as walks:
        for o in objs:
            o.location.z += 0.5
        ctx.view_layer.update()
    objs[3].name = "bulk_renamed"
    ctx.view_layer.update()
    names = [a.name for a in first.assigned_objects]
    record("A_first_update_syncs_names_once",
           walks.calls <= 2 and "bulk_renamed" in names and "bulk3" not in names,
           {"walks": walks.calls, "names": names})

    # B
    reg._cache.clear()
    reg.settle_shared_uuids()
    every = [o for o in bpy.data.objects if reg.get_object_uuid(o)]
    missing = [o.name for o in every
               if reg._cache.get(reg.get_object_uuid(o)) != o.name]
    fresh = quad("fresh", -8)
    fresh_uid = reg.get_or_create_object_uuid(fresh)
    lookups = []

    class Objects:
        def get(self, *args):
            lookups.append("get")
            return bpy.data.objects.get(*args)

        def __iter__(self):
            lookups.append("iter")
            return iter(bpy.data.objects)

    class Data:
        objects = Objects()

    class Bpy:
        data = Data()
        types, app, context = bpy.types, bpy.app, bpy.context

    real_bpy = reg.bpy
    reg.bpy = Bpy
    try:
        uids = [reg.get_or_create_object_uuid(o) for o in every + [fresh]]
    finally:
        reg.bpy = real_bpy
    record("B_settle_warms_lookup_cache",
           not missing and reg._cache.get(fresh_uid) == "fresh"
           and uids == [reg.get_object_uuid(o) for o in every + [fresh]]
           and not lookups,
           {"missing": missing, "lookups": len(lookups)})

    # D: two objects carry a stray vertex, one of them held by a pin.
    bpy.data.objects.remove(fresh)
    stray = [quad("stray_pinned", 100, [(102, 2, 0)]),
             quad("stray_free", 104, [(106, 2, 0)])]
    select(stray)
    bpy.ops.object.add_objects_to_group(group_index=first_index)
    hold = stray[0].vertex_groups.new(name="hold")
    hold.add([4], 1.0, "REPLACE")
    first.pin_vertex_group_items = "[stray_pinned][hold]"
    bpy.ops.object.add_pin_vertex_group(group_index=first_index)
    scanned = objs + [other] + stray
    entries = len(first.assigned_objects) + len(second.assigned_objects)
    select(scanned)
    with counting(reg, "resolve_assigned") as resolved:
        bpy.ops.object.scan_mesh_defects()
    reports = {o.name: clean.get_scan_report(o.name) for o in scanned}
    isolated = {n: reports[n]["defects"]["isolated_verts"]["count"]
                for n in ("stray_pinned", "stray_free")}
    dependents = reports["stray_pinned"]["dependents"]
    mcp_clean = mod("mcp.handlers.mesh_cleaning")
    with counting(reg, "resolve_assigned") as mcp_resolved:
        mcp_dependents = mcp_clean._dependents(scanned)
    record("D_scan_resolves_members_once",
           resolved.calls <= entries and mcp_resolved.calls <= entries
           and isolated == {"stray_pinned": 0, "stray_free": 1}
           and len(dependents) == 1 and "1" in dependents[0]
           and mcp_dependents["stray_pinned"] == dependents
           and all(mcp_dependents[o.name] == [] for o in objs),
           {"resolves": resolved.calls, "mcp_resolves": mcp_resolved.calls,
            "entries": entries, "isolated": isolated,
            "dependents": dependents})

    # F
    body = stray[0]
    for k in range(5):
        g = body.vertex_groups.new(name="vg%d" % k)
        g.add([k % 5, (k + 2) % 5], 1.0, "REPLACE")
        first.pin_vertex_group_items = "[stray_pinned][vg%d]" % k
        bpy.ops.object.add_pin_vertex_group(group_index=first_index)
    want_pinned = set()
    for g in body.vertex_groups:
        want_pinned.update(utils.get_vertices_in_group(body, g))
    want_hashes = [(g.name, reg._hash_indices(reg._get_vg_indices(body, g.name)))
                   for g in body.vertex_groups]
    with counting(utils, "get_vertices_in_group") as per_pin:
        pinned = encoder_mesh._group_pinned_vertex_indices(first, body)
    with counting(reg, "_get_vg_indices") as per_group:
        hashes = list(reg._iter_vg_candidates(body))
    record("F_vertex_groups_walk_once",
           pinned == want_pinned and hashes == want_hashes
           and per_pin.calls == 0 and per_group.calls == 0,
           {"pinned": sorted(pinned), "per_pin_walks": per_pin.calls,
            "per_group_walks": per_group.calls})

    # G: an open strip, a pair wound against each other, an edge with three
    # faces and a face that folds onto one of its own edges.
    pts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1)]
    shapes = {
        "consistent": [(0, 1, 2), (2, 1, 3)],
        "flipped": [(0, 1, 2), (1, 2, 3)],
        "three": [(0, 1, 2), (1, 0, 3), (0, 1, 4)],
        "folded": [(0, 1, 2, 1)],
    }
    wanted = {
        "consistent": (4, 0, 0), "flipped": (4, 0, 1),
        "three": (6, 1, 0),
    }
    counts, built = {}, 0
    cleaning_bmesh = clean.bmesh
    for label, faces in shapes.items():
        probe = mesh_object("surface_" + label, pts, faces)
        with counting(cleaning_bmesh, "new") as bm_new:
            found = clean.find_surface_defects(probe.data)
        built += bm_new.calls
        counts[label] = (found["boundary"], found["non_manifold"],
                         found["bad_winding"])
    record("G_surface_defects_bulk_read",
           built == 0 and all(counts[k] == v for k, v in wanted.items())
           and counts["folded"][1] >= 1 and counts["folded"][2] == 0,
           {"counts": counts, "bmesh_new": built})

    # H
    def rod(name, z, count):
        return mesh_object(
            name, [(i / count, 0.0, z) for i in range(count)], [],
            [(i, i + 1) for i in range(count - 1)])

    low, high = rod("rod_low", 0.0, 120), rod("rod_high", 0.05, 120)
    select([low, high])
    third, third_index = make_group()
    third.object_type = "ROD"
    bpy.ops.object.add_objects_to_group(group_index=third_index)
    state = ctx.scene.zozo_contact_solver.state
    state.snap_object_a = reg.get_object_uuid(low)
    state.snap_object_b = reg.get_object_uuid(high)
    with counting(snap, "_closest_point_on_segment") as measured:
        status = bpy.ops.object.snap_to_vertices()
    record("H_rod_snap_compares_near_pairs",
           status == {"FINISHED"} and measured.calls < 8 * 120
           and 0.0 < low.location.z < 0.05,
           {"measured_pairs": measured.calls, "z": low.location.z})

    # I
    class Seen:
        searches = 0
        walks = 0

    class Objects:
        def get(self, *args):
            Seen.searches += 1
            return bpy.data.objects.get(*args)

        def __getitem__(self, key):
            Seen.searches += 1
            return bpy.data.objects[key]

        def __iter__(self):
            Seen.walks += 1
            return iter(bpy.data.objects)

        def __len__(self):
            return len(bpy.data.objects)

    class Data:
        objects = Objects()

        def __getattr__(self, name):
            return getattr(bpy.data, name)

    class Bpy:
        data = Data()

        def __getattr__(self, name):
            return getattr(bpy, name)

    handlers = mod("mcp.integration").get_integrated_handlers()
    patched = [mod("mcp.handlers.group"), mcp_clean, clean, reg, utils]
    made = handlers["create_group"]({"name": "bulk", "type": "SHELL"})
    group_uuid = made["group_uuid"]

    def add_and_scan(count, x):
        fresh = [quad("many%d_%d" % (count, i), x + 2 * i) for i in range(count)]
        names = [o.name for o in fresh]
        ctx.view_layer.update()
        reg.settle_shared_uuids()
        real = [m.bpy for m in patched]
        for m in patched:
            m.bpy = Bpy()
        try:
            seen = []
            for tool, args in (
                ("add_objects_to_group",
                 {"group_uuid": group_uuid,
                  "object_names": names + names[:2] + ["other"]}),
                ("scan_meshes", {"object_names": names}),
            ):
                Seen.searches = Seen.walks = 0
                reply = handlers[tool](args)
                seen.append((Seen.searches, Seen.walks, reply))
        finally:
            for m, was in zip(patched, real):
                m.bpy = was
        return names, seen

    few_names, few = add_and_scan(8, 200)
    many_names, many = add_and_scan(32, 300)
    added, scanned_reply = many[0][2], many[1][2]
    record("I_mcp_bulk_calls_search_names_once",
           all(b[0] <= a[0] + 1 and b[1] <= a[1] + 1 for a, b in zip(few, many))
           and [o["name"] for o in added.get("added_objects", [])] == many_names
           and len(added.get("warnings", [])) == 3
           and len(scanned_reply.get("reports", [])) == 32,
           {"few": [s[:2] for s in few], "many": [s[:2] for s in many],
            "warnings": added.get("warnings"), "status": added.get("status"),
            "message": added.get("message"),
            "scan": scanned_reply.get("message")})

    # E
    saved_temp = tempfile.tempdir
    work = tempfile.mkdtemp()
    tempfile.tempdir = os.path.join(work, "tmp")
    temp_data = os.path.realpath(os.path.join(tempfile.tempdir, "data"))
    os.makedirs(temp_data)
    try:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(work, "bulk.blend"))
        uid = reg.get_object_uuid(body)
        name = uid + "__hold__pindeform.pc2"
        pc2.write_pc2(os.path.join(temp_data, name), [numpy.zeros((1, 3))],
                      start=1.0)
        stranger = os.path.join(temp_data, "none__hold__pindeform.pc2")
        with open(stranger, "wb"):
            pass
        listed = lambda *args: bool(args) and os.path.realpath(args[0]) == temp_data
        with counting(os, "listdir", listed) as listings:
            pc2.migrate_pc2_on_save()
        moved = os.path.isfile(os.path.join(pc2.get_pc2_dir(), name))
        # Twice: the pin captures and the statistics, each once for the file.
        record("E_save_lists_temp_folder_once",
               listings.calls <= 2 and moved and os.path.isfile(stranger),
               {"listings": listings.calls, "moved": moved})
    finally:
        tempfile.tempdir = saved_temp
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
