# File: scenarios/bl_script_calls_grow_linearly.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A script that edits each object of a large scene, and Scene > Full Copy, did
# work for every pair of objects: 800 calls of remove_merge_pair took 36 s, and
# a Full Copy of 4000 objects froze Blender for 7 s, half of it in the add-on.
#
# Counted, not timed, with 4 and with 8 objects (or keys):
#
#   A. full_copy_reads_its_map_once: handing the copied scene's records to the
#      copies goes through the map of UUIDs a fixed number of times, not once
#      per record.
#   B. full_copy_records_are_right: each record of the copy names the copied
#      object, a text that holds several UUIDs has each replaced, and a key
#      that is no UUID is replaced as well.
#   C. shared_uuids_need_no_walk: until the copies are told apart, looking each
#      object up by UUID inside one object_index block walks the file once, and
#      each answer is the one the lookup gives outside the block.
#   D. remove_merge_pair_walks_once: one call walks the object list a fixed
#      number of times, whatever the number of pairs.
#   E. pin_step_reads_its_own_pin: adding a step to a pin brings the pins of
#      its own object up to date, not those of every object; a pin whose vertex
#      group was renamed is still found by its new name.
#   F. collider_key_finds_its_row_once: a keyframe of an invisible collider
#      looks its row up once.
#   G. create_pin_searches_once: creating a pin reads the pins once, looking for
#      one that is already there under an old name, and reads no row of the
#      members, whatever their number.
#   H. create_pin_answers: a pin or a member whose stored name is out of date is
#      still recognised, and an object outside the group is refused.
#   I. keys_read_in_one_go: the record that puts a schedule's keys back is read
#      in bulk, no key by itself, and brings back every setting of each key.
#   J. overlay_colors_read_in_one_go: no object's color is read by itself.
#   K. overlay_colors_are_right: members take their group's color, an excluded
#      one and hidden overlay colors give white, and an object in no group and
#      an EMPTY keep the color set by hand.
#
# No event loop, server or solver, so it runs headless as well.

from __future__ import annotations

from . import _driver_lib as dl
from . import _fetch_stub_lib as stub_lib
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    solver = dh.api.solver
    uuids = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
    collider = __import__(pkg + ".ops.api.collider", fromlist=["x"])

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

    class CountedMap(dict):
        passes = 0

        def __iter__(self):
            CountedMap.passes += 1
            return super().__iter__()

        def items(self):
            CountedMap.passes += 1
            return super().items()

    passes, right, lookups, same, removals, steps, keyed = [], [], [], [], [], [], []
    replaced = []
    window = bpy.context.window_manager.windows[0]
    first = window.scene
    for size in (4, 8):
        solver.clear()
        cloth, objs = pinned_cloth_objects(dh, size)
        names = [o.name for o in objs]
        uids = [uuids.get_object_uuid(o) for o in objs]

        # ----- D -----
        for a, b in zip(names, names[1:]):
            solver.add_merge_pair(a, b)
        _, n = walks_of(lambda: solver.remove_merge_pair(names[0], names[1]))
        left = [(p.object_a, p.object_b)
                for p in dh.groups.get_addon_data(first).state.merge_pairs]
        removals.append({"objects": size, "walks": n,
                         "left": left == list(zip(names[1:], names[2:]))})

        # ----- E -----
        real_resolve, asked = uuids.resolve_pin, []

        def resolve(pin_item):
            asked.append(pin_item.object_uuid)
            return real_resolve(pin_item)

        pins = cloth.get_pins()
        uuids.resolve_pin = resolve
        try:
            pins[1].move_by(delta=(0, 0, 1), frame_start=1, frame_end=5)
        finally:
            uuids.resolve_pin = real_resolve
        objs[2].vertex_groups["AllPin"].name = "Renamed"
        tools = __import__(pkg + ".mcp.integration",
                           fromlist=["x"]).get_integrated_handlers()
        reply = tools["add_pin_operation"]({
            "group_uuid": cloth.uuid, "op_type": "MOVE_BY",
            "vertex_group_identifier": names[2] + "::Renamed"})
        group = dh.groups.get_group_by_uuid(first, cloth.uuid)
        steps.append({"objects": size, "resolved": len(asked),
                      "renamed": reply.get("status"), "reply": str(reply)[:200],
                      "ops": [len(p.operations) for p in group.pin_vertex_groups]})

        # ----- F -----
        real_index, rows = collider._collider_index, []

        def index_of(key):
            rows.append(key)
            return real_index(key)

        wall = solver.add_wall((0, 0, 0), (0, 0, 1)).time(10)
        ball = solver.add_sphere((0, 0, 0), 1.0).time(10)
        collider._collider_index = index_of
        try:
            wall._add_keyframe(position=(0, 0, 1))
            at_wall = len(rows)
            ball._add_keyframe(position=(0, 0, 1), radius=2.0)
            keyed.append([at_wall, len(rows) - at_wall])
        finally:
            collider._collider_index = real_index

        # ----- A, B, C -----
        state = dh.groups.get_addon_data(first).state
        state.mesh_hash_json = "x" + uids[0] + "," + uids[1] + "old-key" + uids[0]
        with bpy.context.temp_override(window=window):
            bpy.ops.scene.new(type="FULL_COPY")
        copy = window.scene

        def look_up():
            with uuids.object_index():
                return [uuids.get_object_by_uuid(uid).name for uid in uids]

        inside, n = walks_of(look_up)
        lookups.append(n)
        same.append(inside == [uuids.get_object_by_uuid(uid).name for uid in uids])

        real_rewrite, seen = uuids._rewrite_uids, []

        def rewrite(pg, mapping, *rest):
            mapping = CountedMap(mapping)
            mapping["old-key"] = ("new-key", "")
            CountedMap.passes = 0
            changed = set()
            real_rewrite(pg, mapping, changed, *rest[1:])
            seen.append((CountedMap.passes, "old-key" in changed))
            rest[0].update(changed - {"old-key"})

        uuids._rewrite_uids = rewrite
        try:
            uuids.settle_shared_uuids()
        finally:
            uuids._rewrite_uids = real_rewrite
        passes.append(sum(n for n, _ in seen))
        replaced.append(any(odd for _, odd in seen))
        twins = {o.name.rsplit(".", 1)[0]: o for o in copy.objects}
        new = [uuids.get_object_uuid(twins[name]) for name in names]
        data = dh.groups.get_addon_data(copy)
        members = next(iter(dh.groups.iterate_active_object_groups(copy)))
        right.append({
            "members": [(a.uuid, a.name) for a in members.assigned_objects]
            == [(uid, twins[name].name) for uid, name in zip(new, names)],
            "pins": [p.object_uuid for p in members.pin_vertex_groups] == new,
            "pairs": [(p.object_a_uuid, p.object_b_uuid) for p in data.state.merge_pairs]
            == list(zip(new[1:], new[2:])),
            "text": data.state.mesh_hash_json
            == "x" + new[0] + "," + new[1] + "new-key" + new[0],
            "original": [a.uuid for a in group.assigned_objects] == uids
            and not set(new) & set(uids),
        })
        window.scene = first
        for obj in list(copy.objects):
            bpy.data.objects.remove(obj)
        bpy.data.scenes.remove(copy)

    # ----- G, H -----
    tool = __import__(pkg + ".mcp.handlers.group", fromlist=["x"])
    mutation = __import__(pkg + ".core.mutation", fromlist=["x"])

    class Rows:
        # A collection of a group that counts the rows a loop reads.
        def __init__(self, rows):
            self.rows, self.read = rows, 0

        def __getattr__(self, name):
            return getattr(self.rows, name)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]

        def __iter__(self):
            for row in self.rows:
                self.read += 1
                yield row

    class Group:
        def __init__(self, group):
            vars(self).update(group=group, pin_vertex_groups=Rows(group.pin_vertex_groups),
                              assigned_objects=Rows(group.assigned_objects))

        def __getattr__(self, name):
            return getattr(self.group, name)

        def __setattr__(self, name, value):
            setattr(self.group, name, value)

    def said(fn):
        try:
            fn()
            return "done"
        except ValueError as exc:
            return str(exc)

    created, answers = [], []
    for size in (4, 8):
        solver.clear()
        cloth, objs = pinned_cloth_objects(dh, size)
        last, uid = objs[-1], uuids.get_object_uuid(objs[-1])
        last.vertex_groups.new(name="More").add([0], 1.0, "REPLACE")
        group = dh.groups.get_group_by_uuid(first, cloth.uuid)
        counted = Group(group)
        real_active = tool.get_active_group_by_uuid_helper
        real_group = dh.groups.get_group_by_uuid
        tool.get_active_group_by_uuid_helper = lambda uuid: counted
        dh.groups.get_group_by_uuid = lambda scene, uuid: counted
        try:
            cloth.create_pin(last.name, "More")
        finally:
            tool.get_active_group_by_uuid_helper = real_active
            dh.groups.get_group_by_uuid = real_group
        created.append({"pins": size, "pin_rows": counted.pin_vertex_groups.read,
                        "member_rows": counted.assigned_objects.read,
                        "made": len(group.pin_vertex_groups) - size})

        group.pin_vertex_groups[1].name = "[Old name][AllPin]"
        group.assigned_objects[1].name = "Old name"
        stale = said(lambda: cloth.create_pin(objs[1].name, "AllPin"))
        kept = len(group.pin_vertex_groups)
        mutation.create_pin(cloth.uuid, objs[1].name, "AllPin")
        kept_too = len(group.pin_vertex_groups)
        objs[1].vertex_groups.new(name="More").add([0], 1.0, "REPLACE")
        more = said(lambda: cloth.create_pin(objs[1].name, "More"))
        made = group.pin_vertex_groups[len(group.pin_vertex_groups) - 1]
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2)
        outside = bpy.context.active_object
        outside.name = "Outside"
        outside.vertex_groups.new(name="AllPin")
        answers.append({
            "stale": stale, "kept": [kept, kept_too], "more": more,
            "made": [made.name, made.object_uuid == uuids.get_object_uuid(objs[1])],
            "no_uuid": said(lambda: cloth.create_pin("Outside", "AllPin")),
            "with_uuid": [bool(uuids.get_or_create_object_uuid(outside)),
                          said(lambda: cloth.create_pin("Outside", "AllPin"))],
            "in_the_end": len(group.pin_vertex_groups)})
        answers[-1]["ok"] = (
            stale == "Nothing was added: '%s::AllPin' is already a pin of group %s"
            % (objs[1].name, cloth.uuid)
            and kept == kept_too == size + 1 and more == "done"
            and answers[-1]["made"] == ["[%s][More]" % objs[1].name, True]
            and "'Outside' is not in this group" in answers[-1]["no_uuid"]
            and "'Outside' is not in this group" in answers[-1]["with_uuid"][1]
            and answers[-1]["in_the_end"] == size + 2)

    # ----- I -----
    keys = __import__(pkg + ".mcp.handlers.material_keyframes", fromlist=["x"])
    dyn = __import__(pkg + ".mcp.handlers.dyn_params", fromlist=["x"])
    listed = []
    for size in (4, 8):
        solver.clear()
        ramp = solver.param.dyn("gravity")
        for i in range(size - 1):
            ramp = ramp.time(10 + 10 * i).change((0.0, 0.0, -float(i)))
        curve = next(iter(dyn._curves_by_index(first, "gravity_3d").values()))
        single = [0]

        class Points:
            # The points of the curve, which count what is read one by one.

            def __init__(self, points):
                self.points = points

            def __len__(self):
                return len(self.points)

            def __getitem__(self, at):
                single[0] += 1
                return self.points[at]

            def __iter__(self):
                single[0] += len(self.points)
                return iter(self.points)

            def __getattr__(self, name):
                return getattr(self.points, name)

        class Curve:
            keyframe_points = Points(curve.keyframe_points)

        def point_by_point():
            rows = []
            for p in curve.keyframe_points:
                row = {}
                for prop in p.bl_rna.properties:
                    if not prop.is_readonly and prop.identifier not in ("rna_type", "co_ui"):
                        value = getattr(p, prop.identifier)
                        row[prop.identifier] = (
                            tuple(value) if prop.type == "FLOAT" and prop.array_length else value)
                rows.append(row)
            return rows

        # Settings no two keys share, so that one read from its neighbor shows.
        for at, p in enumerate(curve.keyframe_points):
            p.handle_left_type = p.handle_right_type = ("FREE", "ALIGNED", "VECTOR", "AUTO")[at % 4]
            p.interpolation = ("LINEAR", "BEZIER", "SINE")[at % 3]
            p.easing = ("EASE_IN", "EASE_OUT")[at % 2]
        curve.update()
        want = point_by_point()
        held = keys._saved_points(Curve)
        reads = single[0]
        names = {name for name, _kind, _width in keys._point_settings()}
        curve.keyframe_points[1].co[1] += 5.0
        curve.keyframe_points[2].interpolation = "CONSTANT"
        curve.keyframe_points.remove(curve.keyframe_points[0])
        changed = point_by_point() != want
        keys._restore_points(curve, held)
        listed.append({"keys": len(want), "single": reads, "changed": changed,
                       "settings": sorted(names),
                       "right": names == set(want[0]) and point_by_point() == want})

    # ----- J, K -----
    overlay = __import__(pkg + ".ui.dynamics.overlay", fromlist=["x"])
    colors = []

    class Seen:
        def __init__(self, obj):
            vars(self)["obj"] = obj

        def __getattr__(self, name):
            if name == "color":
                colors.append(self.obj.name)
            return getattr(self.obj, name)

        def __setattr__(self, name, value):
            setattr(self.obj, name, value)

    class SeenObjects:
        def __iter__(self):
            return map(Seen, bpy.data.objects)

        def values(self):
            return list(self)

        def __len__(self):
            return len(bpy.data.objects)

        def __getattr__(self, name):
            return getattr(bpy.data.objects, name)

    def paint():
        stand_in = Bpy()
        stand_in.data.objects = SeenObjects()
        colors.clear()
        overlay.bpy = stand_in
        try:
            overlay.apply_object_overlays()
        finally:
            overlay.bpy = bpy
        return len(colors)

    def shade(obj):
        return [round(c, 3) for c in obj.color]

    painted, shades = [], []
    HAND, TINT, WHITE = [0.1, 0.2, 0.3, 1.0], [0.75, 0.5, 0.25, 1.0], [1.0] * 4
    for size in (4, 8):
        solver.clear()
        cloth, objs = pinned_cloth_objects(dh, size)
        group = dh.groups.get_group_by_uuid(first, cloth.uuid)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2)
        alone = bpy.context.active_object
        uuids.get_or_create_object_uuid(alone)
        empties = [bpy.data.objects.new("Empty%d" % i, None) for i in range(2)]
        for obj in empties:
            first.collection.objects.link(obj)
            uuids.get_or_create_object_uuid(obj)
        row = group.assigned_objects.add()
        row.name, row.uuid = empties[0].name, uuids.get_object_uuid(empties[0])
        group.show_overlay_color = True
        group.color = TINT
        group.assigned_objects[1].included = False
        kept = [alone] + empties
        for obj in objs + kept:
            obj.color = HAND
        reads = [paint()]
        shown = [shade(o) for o in objs]
        others = [shade(o) for o in kept]
        reads.append(paint())
        state = dh.groups.get_addon_data(first).state
        state.hide_overlay_colors = True
        for obj in objs:
            obj.color = HAND
        reads.append(paint())
        hidden = [shade(o) for o in objs]
        others += [shade(o) for o in kept]
        state.hide_overlay_colors = False
        painted.append({"members": size, "reads": reads})
        shades.append({"shown": shown, "hidden": hidden, "others": others,
                       "ok": shown == [WHITE if i == 1 else TINT for i in range(size)]
                       and hidden == [WHITE] * size and others == [HAND] * 6})

    dh.record("G_create_pin_searches_once",
              all(row["pin_rows"] == row["pins"] and row["member_rows"] == 0
                  and row["made"] == 1 for row in created), {"rows": created})
    dh.record("H_create_pin_answers", all(row["ok"] for row in answers),
              {"rows": answers})
    dh.record("I_keys_read_in_one_go",
              all(row["single"] == 0 and row["changed"] and row["right"] for row in listed)
              and [row["keys"] for row in listed] == [4, 8], {"rows": listed})
    dh.record("J_overlay_colors_read_in_one_go",
              all(not any(row["reads"]) for row in painted), {"rows": painted})
    dh.record("K_overlay_colors_are_right", all(row["ok"] for row in shades),
              {"rows": shades})
    dh.record("A_full_copy_reads_its_map_once",
              passes[0] == passes[1] <= 5, {"passes": passes})
    dh.record("B_full_copy_records_are_right",
              all(all(row.values()) for row in right)
              and all(replaced), {"rows": right, "odd_key": replaced})
    dh.record("C_shared_uuids_need_no_walk",
              lookups[0] == lookups[1] == 1 and all(same),
              {"walks": lookups, "same": same})
    dh.record("D_remove_merge_pair_walks_once",
              removals[0]["walks"] == removals[1]["walks"]
              and all(row["left"] for row in removals), {"rows": removals})
    dh.record("E_pin_step_reads_its_own_pin",
              all(row["resolved"] == 1 and row["renamed"] == "success"
                  and row["ops"][:3] == [0, 1, 1] for row in steps), {"rows": steps})
    dh.record("F_collider_key_finds_its_row_once",
              all(row == [1, 1] for row in keyed), {"lookups": keyed})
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
