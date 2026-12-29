# File: scenarios/bl_mcp_undo.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Undo and redo over what MCP tools change, against Blender's own history.
#
# Whether a call left a step is read from the history itself: a marker is
# written and pushed, the call is made, and one undo is taken. The marker
# survives that undo only when the call pushed a step of its own.
#
#   A. a_tool_edit_is_one_undo_step: after a user edit, create_group; undo
#      takes back the group and keeps the edit, redo brings the group back.
#   B. each_call_is_its_own_step: assign, type and pin, then undo one call at
#      a time and redo them.
#   C. reads_and_refusals_push_nothing: refused calls and resources/read.
#   D. every_reads_tool_leaves_the_file: every tool classed READS runs and the
#      file reads the same before and after. A new one with a required
#      argument this scenario has no sample for fails.
#   E. the_classes_match_the_panel: a NO_STEP tool's panel operator declares
#      no UNDO, a JOB tool's declares it, and the generated operators declare
#      it exactly for the classes that push.
#      Also E_panel_writers_declare_undo, for the panel operators themselves.
#   F. scripts: a script that wrote before raising leaves a step, one that
#      does not parse leaves none, and one that undoes leaves redo working.
#   G. curves: add_curve_spline leaves no step, finalize_curve one,
#      create_curve one when it removes an object, and an undo drops the
#      pending builder with a refusal that says so.
#   H. connection_fields: a connect that changes the fields is undoable.
#   I. fields_then_buttons: the other tools that write a panel field and press
#      a button leave a step for the field, and none when it did not change.
#   J. failed_calls_that_wrote: a populate whose build raises, a Resolve All
#      Intersections that stops after the rigid pass, a profile load whose values read
#      back otherwise, and a degenerate-face repair that wrote and cleared
#      none each report the error and leave the step that takes their writes
#      back. A Bake Single Frame meeting an entry with no object is refused
#      and writes nothing.
#   K. an_unfinished_interaction: while the user is dragging a transform, a
#      tool that edits is refused and writes nothing; reads still answer, and
#      a modal operator that is no interaction refuses nothing. So are the
#      tools that leave no step but read or change the scene: Clear Local
#      Animation, which works before the drag, keeps the frame, the cache
#      modifier and its file during it, and the stop tools still answer.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS runners block loopback HTTP to Blender's in-process MCP server, so the
# rig does not select this scenario there.
PLATFORMS = ("linux", "win32")

# Its subject is the undo history, which a background Blender does not keep (the
# add-on records no step there), so it is left out where Blender runs without an
# event loop (PPF_BLENDER_HEADLESS=1, the Windows CI leg).
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def module(name):
    return __import__(pkg + "." + name, fromlist=["_"])


def in_window():
    return bpy.context.temp_override(window=bpy.context.window_manager.windows[0])


def push(message="user"):
    with in_window():
        bpy.ops.ed.undo_push(message=message)


def undo():
    # At the bottom of the history there is nothing to take back, which the
    # check reading the result then reports.
    with in_window():
        if bpy.ops.ed.undo.poll():
            bpy.ops.ed.undo()


def redo():
    with in_window():
        if bpy.ops.ed.redo.poll():
            bpy.ops.ed.redo()


def scene():
    return bpy.context.window_manager.windows[0].scene


def groups():
    return list(module("models.groups").iterate_active_object_groups(scene()))


def plain(value, depth=0):
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, bpy.types.ID):
        return "ID:" + value.name
    if isinstance(value, bpy.types.bpy_struct) and hasattr(value, "bl_rna"):
        if depth > 6:
            return "..."
        out = {}
        for prop in value.bl_rna.properties:
            name = prop.identifier
            if name == "rna_type":
                continue
            try:
                out[name] = plain(getattr(value, name), depth + 1)
            except (AttributeError, TypeError, ValueError):
                out[name] = "unreadable"
        return out
    try:
        return [plain(item, depth + 1) for item in value]
    except TypeError:
        return type(value).__name__


def keys_of(owner):
    return {k: str(owner[k]) for k in owner.keys() if k != "rig_marker"}


def fingerprint():
    # Everything of this file an add-on tool could write.
    groups_mod = module("models.groups")
    out = {}
    for sc in bpy.data.scenes:
        out["scene:" + sc.name] = {
            "addon": plain(groups_mod.get_addon_data(sc)),
            "frames": (sc.frame_start, sc.frame_end, sc.frame_current),
            "gravity": plain(sc.gravity),
            "render": (sc.render.filepath, sc.render.resolution_x,
                       sc.render.resolution_y, sc.render.resolution_percentage,
                       sc.render.use_file_extension,
                       sc.render.image_settings.file_format),
            "keys": keys_of(sc),
        }
    for ob in bpy.data.objects:
        out["object:" + ob.name] = {
            "type": ob.type, "mode": ob.mode, "select": ob.select_get(),
            "matrix": plain(ob.matrix_basis), "color": plain(ob.color),
            "modifiers": [(m.name, m.type) for m in ob.modifiers],
            "groups": [g.name for g in ob.vertex_groups],
            "keys": keys_of(ob),
        }
    for mesh in bpy.data.meshes:
        out["mesh:" + mesh.name] = {
            "co": [plain(v.co) for v in mesh.vertices],
            "faces": [list(p.vertices) for p in mesh.polygons],
            "select": [v.select for v in mesh.vertices],
            "weights": [[(g.group, round(g.weight, 6)) for g in v.groups]
                        for v in mesh.vertices],
            "keys": keys_of(mesh),
        }
    for name in ("materials", "curves", "texts", "collections", "actions"):
        out[name] = sorted(item.name for item in getattr(bpy.data, name))
    return json.dumps(out, sort_keys=True, default=str)


def differing(a, b, path=""):
    # The first few places two fingerprints disagree.
    if isinstance(a, str) and not path:
        a, b = json.loads(a), json.loads(b)
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            if a.get(key) != b.get(key):
                out += differing(a.get(key), b.get(key), path + "/" + key)
        return out[:3]
    return [(path, str(a)[:60], str(b)[:60])]


try:
    undo_steps = module("mcp.undo_steps")
    port, _ = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    counter = {"id": 100, "marker": 0}

    def call(tool, /, **args):
        counter["id"] += 1
        envelope, _ = mcp_call(pkg, url, "tools/call",
                               {"name": tool, "arguments": args},
                               request_id=counter["id"], timeout=60.0)
        payload = mcp_tool_payload(envelope)
        return payload if payload else envelope

    def pushed(action):
        # (whether *action* left an undo step, what it returned)
        counter["marker"] += 1
        mark = counter["marker"]
        scene()["rig_marker"] = mark
        push()
        reply = action()
        undo()
        left = scene().get("rig_marker") == mark
        redo()
        return left, reply

    def cube():
        return bpy.data.objects["Cube"]

    push("base")

    # ----- A -----------------------------------------------------------
    cube().location.x = 1.0
    push()
    made = call("create_group")
    uuid = made.get("group_uuid")
    count = len(groups())
    undo()
    after_undo = (len(groups()), round(cube().location.x, 3))
    redo()
    after_redo = [g.uuid for g in groups()]
    mcp_check(result, "A_a_tool_edit_is_one_undo_step",
              count == 1 and after_undo == (0, 1.0) and after_redo == [uuid],
              {"made": made, "undo": after_undo, "redo": after_redo})

    # ----- B -----------------------------------------------------------
    def state():
        found = groups()
        if not found:
            return None
        g = found[0]
        return (g.object_type, [a.name for a in g.assigned_objects],
                len(g.pin_vertex_groups))

    seen = [state()]
    replies = [call("add_objects_to_group", group_uuid=uuid, object_names=["Cube"])]
    seen.append(state())
    replies.append(call("set_group_type", group_uuid=uuid, type="SHELL"))
    seen.append(state())
    replies.append(call("create_vertex_group", object_name="Cube", name="hold",
                        indices=[0, 1]))
    replies.append(call("add_pin_vertex_group", group_uuid=uuid,
                        vertex_group_identifier="[Cube][hold]"))
    seen.append(state())
    back = []
    undo()                      # the pin
    undo()                      # the vertex group
    back.append((state(), len(cube().vertex_groups)))
    undo()                      # the type
    back.append(state())
    undo()                      # the assignment
    back.append(state())
    for _ in range(4):
        redo()
    mcp_check(result, "B_each_call_is_its_own_step",
              back == [(seen[2], 0), seen[1], seen[0]] and state() == seen[3]
              and len(cube().vertex_groups) == 1,
              {"seen": seen, "back": back, "forward": state(), "replies": replies})

    # ----- C -----------------------------------------------------------
    refused = {}
    for label, action in (
        ("unknown_argument", lambda: call("create_group", bogus=1)),
        ("unknown_group", lambda: call("delete_group", group_uuid="nope")),
        ("bad_value", lambda: call("set_group_type", group_uuid=uuid, type="BAD")),
        ("missing_argument", lambda: call("rename_group", group_uuid=uuid)),
    ):
        left, reply = pushed(action)
        refused[label] = (left, reply.get("status"))
    left_read, reply = pushed(lambda: mcp_call(
        pkg, url, "resources/read", {"uri": "blender://scene/current"},
        request_id=9000, timeout=30.0)[0])
    left_edit, _ = pushed(lambda: call("rename_group", group_uuid=uuid, name="Kept"))
    mcp_check(result, "C_reads_and_refusals_push_nothing",
              all(v == (False, "error") for v in refused.values())
              and not left_read and "result" in reply and left_edit,
              {"refused": refused, "resource_read": left_read, "edit": left_edit})

    # ----- D -----------------------------------------------------------
    folder = tempfile.mkdtemp()
    samples = {
        "group_uuid": uuid, "object_name": "Cube", "object_names": ["Cube"],
        "vertex_group_identifier": "[Cube][hold]", "filepath":
        os.path.join(folder, "shot.png"), "kind": "MATERIAL",
        "channels": ["x"], "channel": "x", "value": "x", "job_id": "none",
        "param_type": "GRAVITY", "index": 0, "frame": 1,
        "name": "Sampled", "type": "material",
    }
    call("create_node_graph", name="Sampled")
    schemas = {s["name"]: s["inputSchema"]
               for s in module("mcp.integration").get_integrated_tools_list()}
    unsampled, writers, answered, pushers = [], {}, 0, []
    for name in sorted(undo_steps.READS):
        needed = schemas[name].get("required", [])
        missing = [p for p in needed if p not in samples]
        if missing:
            unsampled.append((name, missing))
            continue
        box = {}

        def read(n=name, p=needed):
            # Around the call itself: the probe's own undo is not the tool's.
            box["before"] = fingerprint()
            reply = call(n, **{k: samples[k] for k in p})
            box["after"] = fingerprint()
            return reply

        left, reply = pushed(read)
        before, after = box["before"], box["after"]
        answered += reply.get("status") == "success"
        if before != after:
            writers[name] = differing(before, after)
        if left:
            pushers.append(name)
    mcp_check(result, "D_every_reads_tool_leaves_the_file",
              not unsampled and not writers and not pushers
              and answered >= len(undo_steps.READS) // 2,
              {"unsampled": unsampled, "writers": writers, "pushed": pushers,
               "answered": answered, "tools": len(undo_steps.READS)})

    # ----- E -----------------------------------------------------------
    def declares_undo(idname):
        area, name = idname.split(".")
        cls = bpy.types.Operator.bl_rna_get_subclass_py(
            getattr(getattr(bpy.ops, area), name).idname())
        return None if cls is None else "UNDO" in getattr(cls, "bl_options", set())

    wrong = {}
    for tool, idname in undo_steps.NO_STEP.items():
        if idname and declares_undo(idname) is not False:
            wrong[tool] = (idname, declares_undo(idname))
    for tool, idname in undo_steps.JOB.items():
        if declares_undo(idname) is not True:
            wrong[tool] = (idname, declares_undo(idname))
    for tool in module("mcp.integration").get_integrated_handlers():
        expected = undo_steps.operator_pushes_undo(tool)
        if declares_undo("zozo_contact_solver." + tool) is not expected:
            wrong["zozo_contact_solver." + tool] = expected
    mcp_check(result, "E_the_classes_match_the_panel", not wrong, {"wrong": wrong})

    # The panel operators that write settings into the file and declared no
    # UNDO, so Ctrl+Z skipped over what they did.
    writers = (
        "object.paste_material_params", "object.paste_pin_ops",
        "object.reload_material_profile", "object.reload_pin_profile",
        "object.open_material_profile", "object.clear_material_profile",
        "object.open_pin_profile", "object.clear_pin_profile",
        "scene.reload_scene_profile", "scene.open_scene_profile",
        "scene.clear_scene_profile", "ssh.reload_profile", "ssh.open_profile",
        "ssh.clear_profile", "debug.run_uuid_migration",
        "solver.recapture_all_deformations",
    )
    silent = [idname for idname in writers if declares_undo(idname) is not True]
    mcp_check(result, "E_panel_writers_declare_undo", not silent, {"silent": silent})

    # ----- F -----------------------------------------------------------
    def script(code):
        return call("run_python_script", code=code)

    wrote, reply = pushed(lambda: script(
        "bpy.data.objects.new('half', None)\nraise RuntimeError('rig')"))
    unparsed, bad = pushed(lambda: script("def ("))
    cube().location.x = 5.0
    push()
    reply_undo = script(
        "w = bpy.context.window_manager.windows[0]\n"
        "with bpy.context.temp_override(window=w):\n"
        "    bpy.ops.ed.undo()")
    undone = round(cube().location.x, 3)
    redo()
    redone = round(cube().location.x, 3)
    mcp_check(result, "F_scripts",
              wrote and reply.get("status") == "error" and not unparsed
              and bad.get("status") == "error" and reply_undo.get("status") == "success"
              and (undone, redone) == (1.0, 5.0),
              {"raised": (wrote, reply), "unparsed": (unparsed, bad),
               "script_undo": (reply_undo, undone, redone)})

    # ----- G -----------------------------------------------------------
    points = [[0, 0, 0], [1, 0, 0]]
    cube().location.x = 7.0
    push()
    call("create_curve", name="Rod")
    call("add_curve_spline", name="Rod", points=points)
    cube().location.x = 8.0     # not pushed: a step by either call would hold it
    call("finalize_curve", name="Rod")
    made_rod = "Rod" in bpy.data.objects
    undo()
    gone = ("Rod" in bpy.data.objects, round(cube().location.x, 3))
    redo()
    back_rod = "Rod" in bpy.data.objects
    removing, _ = pushed(lambda: call("create_curve", name="Rod"))
    removed = "Rod" not in bpy.data.objects
    undo()
    restored = "Rod" in bpy.data.objects
    plain_new, _ = pushed(lambda: call("create_curve", name="Other"))
    # The probe above undid and redid, which discards the pending builder.
    discarded = call("add_curve_spline", name="Other", points=points)
    call("create_curve", name="Third")
    spline_left, _ = pushed(lambda: call("add_curve_spline", name="Third",
                                         points=points))
    stale = call("finalize_curve", name="Third")
    mcp_check(result, "G_curves",
              made_rod and gone == (False, 7.0) and back_rod and removing
              and removed and restored and not plain_new and not spline_left
              and "discarded" in discarded.get("message", "")
              and "discarded" in stale.get("message", ""),
              {"made": made_rod, "undo": gone, "redo": back_rod,
               "removing": (removing, removed, restored), "new": plain_new,
               "spline": spline_left, "discarded": discarded, "stale": stale})

    # ----- H -----------------------------------------------------------
    def fields():
        props = module("models.groups").get_addon_data(scene()).ssh_state
        return (props.linux_native_path, props.docker_port)

    before = fields()
    left, reply = pushed(lambda: call("connect_linux_native", path=folder, port=9555))
    written = fields()
    undo()
    reverted = fields()
    # The same classing with nothing changed: a connect leaves no step.
    unchanged, _ = pushed(lambda: undo_steps.run_recorded(
        "connect_linux_native", lambda args: {"status": "success"}, {}))
    mcp_check(result, "H_connection_fields",
              left and written == (folder, 9555) and reverted == before
              and not unchanged,
              {"pushed": left, "before": before, "written": written,
               "after_undo": reverted, "unchanged": unchanged, "reply": reply})
    # ----- I -----------------------------------------------------------
    def writing(area, name, value):
        def handler(args):
            setattr(getattr(module("models.groups").get_addon_data(scene()), area),
                    name, value)
            return {"status": "success"}
        return handler

    left = {}
    for tool, area, name, value in (
        ("execute_shell_command", "state", "shell_command", "rig-cmd"),
        ("execute_server_command", "state", "server_script", "rig.sh"),
        ("debug_data_send", "state", "data_size", 7),
        ("start_remote_server", "ssh_state", "docker_port", 9666),
    ):
        changed, _ = pushed(lambda: undo_steps.run_recorded(
            tool, writing(area, name, value), {}))
        same, _ = pushed(lambda: undo_steps.run_recorded(
            tool, writing(area, name, value), {}))
        left[tool] = (changed, same)
    mcp_check(result, "I_fields_then_buttons",
              all(v == (True, False) for v in left.values()), left)

    # ----- J -----------------------------------------------------------
    outcomes = {}
    examples = module("ui.examples")
    load = examples._load_module

    class Half:
        @staticmethod
        def build(**kwargs):
            bpy.data.objects.new("half_built", None)
            raise RuntimeError("rig build")

    key = call("list_examples")["examples"][0]["key"]
    examples._load_module = lambda example: Half
    try:
        pushed_step, reply = pushed(lambda: call(
            "populate_example", example=key, target="CURRENT"))
    finally:
        examples._load_module = load
    written = "half_built" in bpy.data.objects
    undo()
    outcomes["populate"] = (pushed_step, reply.get("status"), written,
                            "half_built" in bpy.data.objects)

    call("delete_all_groups")
    script("import bpy\n"
           "for name, x in (('SolidA', 10.0), ('SolidB', 10.7)):\n"
           "    me = bpy.data.meshes.new(name)\n"
           "    import bmesh\n"
           "    bm = bmesh.new()\n"
           "    bmesh.ops.create_cube(bm, size=1.0)\n"
           "    bm.to_mesh(me)\n"
           "    bm.free()\n"
           "    ob = bpy.data.objects.new(name, me)\n"
           "    ob.location = (x, 0.0, 0.0)\n"
           "    bpy.context.scene.collection.objects.link(ob)\n")
    solids = call("create_group")["group_uuid"]
    call("add_objects_to_group", group_uuid=solids, object_names=["SolidA", "SolidB"])

    def where():
        return tuple(round(bpy.data.objects[n].location.x, 3) for n in ("SolidA", "SolidB"))

    shells = module("mesh_ops.shell_intersection_ops")
    collect = shells.collect_scene_steps

    def unreadable(*args, **kwargs):
        raise ValueError("rig: the shells cannot be read")

    start = where()
    shells.collect_scene_steps = unreadable
    try:
        pushed_step, reply = pushed(lambda: call("resolve_all_intersections"))
    finally:
        shells.collect_scene_steps = collect
    moved = where()
    undo()
    outcomes["resolve"] = (pushed_step, reply.get("status"), moved != start,
                           where() != start)

    call("delete_all_groups")
    for name in ("SolidA", "SolidB"):
        bpy.data.objects[name].modifiers.new("ContactSolverCache", "MESH_CACHE")
    push()
    cloth = call("create_group")["group_uuid"]
    call("set_group_type", group_uuid=cloth, type="SHELL")
    call("add_objects_to_group", group_uuid=cloth, object_names=["SolidA", "SolidB"])
    bpy.data.objects.remove(bpy.data.objects["SolidB"])
    push()

    def listed():
        return sum(len(g.assigned_objects) for g in groups())

    # A listed object that cannot be resolved refuses the whole bake before
    # any other is touched, so there is nothing to take back.
    pushed_step, reply = pushed(lambda: call("bake_all_single_frame"))
    bake = (reply.get("status"), listed())
    profile = os.path.join(folder, "material.toml")
    saved = call("save_profile", kind="MATERIAL", name="rig", group_uuid=cloth,
                 path=profile)
    call("set_group_material_properties", group_uuid=cloth,
         properties={"friction": 0.9})
    presets = module("mcp.handlers.presets")
    matches = presets._matches
    presets._matches = lambda current, value: False

    def friction():
        return round(groups()[0].friction, 3)

    try:
        pushed_step, reply = pushed(lambda: call(
            "load_profile", kind="MATERIAL", name="rig", group_uuid=cloth,
            path=profile))
    finally:
        presets._matches = matches
    loaded = friction()
    undo()
    outcomes["profile"] = (pushed_step, reply.get("status"),
                           saved.get("status") == "success" and loaded != 0.9,
                           friction() != 0.9)
    call("delete_all_groups")
    script("import bpy\n"
           "me = bpy.data.meshes.new('Sliver')\n"
           "me.from_pydata([(0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 1, 0)], [],\n"
           "               [(0, 1, 2, 3)])\n"
           "ob = bpy.data.objects.new('Sliver', me)\n"
           "bpy.context.scene.collection.objects.link(ob)\n")
    cloth = call("create_group")["group_uuid"]
    call("set_group_type", group_uuid=cloth, type="SHELL")
    call("add_objects_to_group", group_uuid=cloth, object_names=["Sliver"])
    cleanup = module("ui.geometry_cleanup_ops")
    repair = cleanup.triangulate_degenerate_faces

    def futile(obj, found=None, staged=None):
        # A repair that writes and leaves the face as flagged as it was.
        obj.data.vertices[3].co.y = 2.0
        return 1, 0

    def apex():
        return round(bpy.data.meshes["Sliver"].vertices[3].co.y, 3)

    cleanup.triangulate_degenerate_faces = futile
    try:
        pushed_step, reply = pushed(lambda: call("triangulate_degenerate_faces"))
    finally:
        cleanup.triangulate_degenerate_faces = repair
    written = apex() == 2.0 and "left all" in reply.get("message", "")
    undo()
    outcomes["triangulate"] = (pushed_step, reply.get("status"), written,
                               apex() != 1.0)
    mcp_check(result, "J_failed_calls_that_wrote",
              all(v == (True, "error", True, False) for v in outcomes.values()),
              outcomes)
    mcp_check(result, "J_refused_bake_writes_nothing", bake == ("error", 2), bake)

    # ----- K -----------------------------------------------------------
    class RIG_OT_job(bpy.types.Operator):
        bl_idname = "wm.rig_job"
        bl_label = "Rig job"

        def execute(self, context):
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}

        def modal(self, context, event):
            return {"PASS_THROUGH"}

    bpy.utils.register_class(RIG_OT_job)

    import numpy as np
    pc2 = module("core.pc2")

    def cached_cube():
        # A solver cache on an assigned object, which is what Clear Local
        # Animation removes.
        rest = np.array([v.co for v in cube().data.vertices], dtype=np.float32)
        path = pc2.get_pc2_path(pc2.object_pc2_key(cube()))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, [rest, rest + 1.0], start=1.0)
        pc2.setup_mesh_cache_modifier(cube(), path, frame_start=1.0)
        scene().frame_set(7)
        return path

    def cache_state(path):
        return (scene().frame_current,
                pc2.MODIFIER_NAME in cube().modifiers, os.path.exists(path))

    # The marker tests above can leave the cube in no group, so give it one.
    held_group = call("create_group")["group_uuid"]
    call("set_group_type", group_uuid=held_group, type="SHELL")
    assigned = call("add_objects_to_group", group_uuid=held_group,
                    object_names=["Cube"])
    path = cached_cube()
    cleared = (call("clear_local_animation").get("status"), cache_state(path))
    path = cached_cube()
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(rg for rg in area.regions if rg.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.wm.rig_job()
    beside_job = call("create_group").get("status")
    cube().select_set(True)
    # Under --background an interactive operator cannot be invoked (there is
    # no event loop to start it in), so a stand-in modal operator of the
    # transform module that holds the undo option takes the user's drag.
    if bpy.app.background:
        class RIG_OT_drag(bpy.types.Operator):
            bl_idname = "transform.rig_drag"
            bl_label = "Rig drag"
            bl_options = {"UNDO"}

            def execute(self, context):
                context.window_manager.modal_handler_add(self)
                return {"RUNNING_MODAL"}

            def modal(self, context, event):
                return {"PASS_THROUGH"}

        bpy.utils.register_class(RIG_OT_drag)
        drag_idname, drag_label = "transform.rig_drag", "TRANSFORM_OT_rig_drag"
        with bpy.context.temp_override(window=window, area=area, region=region):
            bpy.ops.transform.rig_drag()
    else:
        drag_idname, drag_label = "transform.translate", "TRANSFORM_OT_translate"
        with bpy.context.temp_override(window=window, area=area, region=region):
            bpy.ops.transform.translate("INVOKE_DEFAULT")
    running = [op.bl_idname for op in window.modal_operators]
    count = len(groups())
    refused = {}
    for tool, args in (
        ("create_group", {}),
        ("run_python_script", {"code": "bpy.data.objects.new('mid', None)"}),
        ("connect_linux_native", {"path": folder, "port": 9777}),
        ("create_curve", {"name": "Mid"}),
        ("bake_all_animation", {}),
    ):
        reply = call(tool, **args)
        refused[tool] = (reply.get("status"),
                         drag_idname in reply.get("message", ""))
    waiting = {}
    for tool in sorted(module("mcp.undo_steps").NO_STEP_WAITS):
        # Refused before the arguments are read, so none are needed.
        waiting[tool] = "in the middle of" in call(tool).get("message", "")
    kept = cache_state(path)
    read = call("get_active_groups").get("status")
    stop = call("abort_bake").get("message", "")
    ended = call("terminate_simulation").get("message", "")
    mcp_check(result, "K_no_step_tools_wait_too",
              assigned.get("status") == "success"
              and cleared == ("success", (1, False, False))
              and all(waiting.values()) and kept == (7, True, True)
              and "in the middle of" not in ended,
              {"assigned": assigned, "cleared": cleared, "waiting": waiting,
               "kept": kept, "terminate": ended})
    mcp_check(result, "K_an_unfinished_interaction",
              beside_job == "success" and drag_label in running
              and all(v == ("error", True) for v in refused.values())
              and len(groups()) == count and "mid" not in bpy.data.objects
              and read == "success" and "in the middle of" not in stop,
              {"beside_job": beside_job, "running": running, "refused": refused,
               "read": read, "abort": stop})
    module("mcp.mcp_server").stop_mcp_server()
except BaseException as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
