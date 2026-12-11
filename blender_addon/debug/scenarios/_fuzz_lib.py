# File: scenarios/_fuzz_lib.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Driver source (exec'd inside Blender, with ``pkg`` and ``result``) of the MCP
# contract fuzzer. It builds calls for EVERY tool of tools/list from its input
# schema alone (each argument just past its bounds, outside its enum, of the
# wrong JSON type or length, an extra property, a missing required) and runs
# them against a fixture of several groups, pins, colliders, merge pairs and
# two scenes, comparing a full snapshot (add-on state of every scene, object
# data, vertex groups, animation, datablock names, files, selection, mode)
# before and after each call:
#   REFUSED_WROTE      an error reply that changed the snapshot
#   READ_CHANGED       a readOnlyHint tool that changed the snapshot
#   RAISED             the handler wrapper itself raised
#   REPLY_NOT_JSON     a reply the transport cannot write as JSON (NaN,
#                      infinity, a type JSON has no form for): the client is
#                      then told of an internal error for a call that ran
#   ZERO_DIRECTION_STORED  an accepted call that left a zero-length direction
#                      or axis with a magnitude (core.direction_pairs), which
#                      Transfer refuses
#   JOB_REFUSAL_UNSTATED  the base call, made while one scene job runs (a
#                      bake, Render Animation, an encode, a Resolve run, a
#                      static or a pin capture, a frame being applied, each
#                      stood in for by its flag),
#                      is refused naming that job, and the tool's description
#                      never mentions that kind of job
# and, outside the trimmed mode, ACCEPTED_OUTSIDE, REFUSED_INSIDE, OK_NOOP and
# BASE_REFUSED for a human to triage. ``bl_mcp_refusal_snapshot`` runs the
# trimmed mode; the full mode is run by hand (see FUZZ_CFG below).
#
# The caller prepends ``FUZZ_CFG = {"tools": [...] | None, "out": path | None,
# "trim": bool, "dir": scratch dir}``.

FUZZ_LIB = r'''

import hashlib, json, math, os, shutil, sys, time, traceback

import bpy

# FUZZ_CFG is prepended by the caller: {"tools": [...] | None, "out": path | None,
# "trim": bool, "dir": scratch dir}.
CFG = dict(FUZZ_CFG)  # noqa: F821
OUT = CFG.get("out")
TRIM = bool(CFG.get("trim"))
FUZZDIR = CFG["dir"]
FINDINGS = []

dec = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
sm = __import__(pkg + ".mcp.tool_schemas", fromlist=["get_tools_list"])
grp = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
_pairs = __import__(pkg + ".core.direction_pairs", fromlist=["scene_refusals"])


def zero_directions():
    """The sites of the current scene holding a zero-length direction with a
    magnitude, which Transfer refuses and no accepted call may add."""
    try:
        return _pairs.scene_refusals(bpy.context.scene)
    except Exception as e:
        return ["audit raised " + type(e).__name__ + ": " + str(e)]
REG = dec.get_handler_registry()
TOOLS = {t["name"]: t for t in sm.get_tools_list()}

NEVER = {
    "run_python_script", "execute_shell_command", "execute_server_command",
    "delete_log_file", "force_terminate_server", "kill_other_solvers",
    "install_cbor2", "install_docker", "install_paramiko", "git_pull_local",
    "git_pull_remote", "delete_jupyter_notebook", "delete_remote_data",
    "debug_data_send", "run_simulation", "export_alembic", "export_usd",
    "export_jupyter_notebook", "export_statistics_csv", "capture_viewport_image",
    "show_console", "connect_ssh", "connect_docker", "connect_linux_native",
    "connect_mac_native", "connect_win_native", "connect", "start_remote_server",
    "compile_project", "build_remote_scene", "debug_transfer_without_build",
    "transfer_data", "resume_simulation", "resume_simulation_from",
    "fetch_animation", "update_params", "save_and_quit_simulation",
    "render_animation", "debug_data_receive",
}


# ---------------------------------------------------------------- snapshot
def _scalar(v):
    if v.__class__ is float:
        if v != v:
            return "nan"
        return round(v, 7)
    return v


# The properties of each RNA struct, read once: (identifier, type, is an
# array). Reading them through bl_rna on every snapshot was most of its cost.
_RNA_PROPS = {}


def _rna_props(obj):
    rna = obj.bl_rna
    key = rna.identifier
    props = _RNA_PROPS.get(key)
    if props is None:
        props = []
        for p in rna.properties:
            if p.identifier == "rna_type":
                continue
            t = p.type
            arr = bool(getattr(p, "is_array", False) or t == "FLOAT" and getattr(p, "array_length", 0))
            props.append((p.identifier, t, arr))
        _RNA_PROPS[key] = props
    return props


def rna_dump(obj, depth=0, budget=None):
    if obj is None:
        return None
    if depth > 7:
        return "<depth>"
    out = {}
    try:
        props = _rna_props(obj)
    except Exception:
        return str(obj)
    for k, t, arr in props:
        try:
            v = getattr(obj, k)
        except Exception:
            continue
        if t in ("BOOLEAN", "INT", "FLOAT", "STRING", "ENUM"):
            if arr:
                try:
                    v = [(_scalar(x) if not hasattr(x, "__len__") else [_scalar(y) for y in x]) for x in v]
                except Exception:
                    v = str(v)
            elif isinstance(v, set):
                v = sorted(v)
            else:
                v = _scalar(v)
            out[k] = v
        elif t == "POINTER":
            if v is None:
                out[k] = None
            elif isinstance(v, bpy.types.ID):
                out[k] = "ID:" + v.name
            else:
                out[k] = rna_dump(v, depth + 1)
        elif t == "COLLECTION":
            items = []
            for i, it in enumerate(v):
                if i >= 300:
                    items.append("<more>")
                    break
                if isinstance(it, bpy.types.ID):
                    items.append("ID:" + it.name)
                else:
                    items.append(rna_dump(it, depth + 1))
            out[k] = items
    return out


def action_curves(act):
    # Every curve of a layered action (Blender 5 has no Action.fcurves),
    # with its keys: a material or scene setting's keys live on the scene's
    # action, and a refused call that keyed one changed nothing else.
    out = []
    for layer in act.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for f in bag.fcurves:
                    out.append((f.data_path, f.array_index,
                                [(_scalar(k.co[0]), _scalar(k.co[1])) for k in f.keyframe_points]))
    return out


def obj_dump(o):
    d = {"name": o.name, "type": o.type, "mode": o.mode, "hide": [o.hide_viewport, o.hide_render],
         "loc": [_scalar(x) for x in o.location], "rot": [_scalar(x) for x in o.rotation_euler],
         "scale": [_scalar(x) for x in o.scale],
         "parent": o.parent.name if o.parent else None,
         "mods": [(m.name, m.type) for m in o.modifiers],
         "vgs": [(g.name, g.index, g.lock_weight) for g in o.vertex_groups],
         "keys": sorted(o.keys()),
         "props": {k: str(o[k]) for k in o.keys()},
         "color": [_scalar(x) for x in o.color]}
    if o.animation_data:
        a = o.animation_data
        d["anim"] = [(a.action.name if a.action else None)] + (
            action_curves(a.action) if a.action else [])
    if o.type == "MESH":
        me = o.data
        if o.mode == "EDIT":
            o.update_from_editmode()
        co = [tuple(_scalar(c) for c in v.co) for v in me.vertices]
        d["mesh"] = {"name": me.name, "v": hashlib.md5(repr(co).encode()).hexdigest(), "nv": len(co),
                     "e": hashlib.md5(repr([tuple(e.vertices) for e in me.edges]).encode()).hexdigest(),
                     "p": hashlib.md5(repr([tuple(p.vertices) for p in me.polygons]).encode()).hexdigest(),
                     "attrs": sorted(a.name for a in me.attributes),
                     "w": hashlib.md5(repr([[(g.group, _scalar(g.weight)) for g in v.groups] for v in me.vertices]).encode()).hexdigest(),
                     "sk": [k.name for k in me.shape_keys.key_blocks] if me.shape_keys else None,
                     "ids": sorted(me.keys())}
    elif o.type == "CURVE":
        d["curve"] = hashlib.md5(repr([[tuple(_scalar(c) for c in p.co) for p in s.points] +
                                       [tuple(_scalar(c) for c in p.co) for p in s.bezier_points] for s in o.data.splines]).encode()).hexdigest()
    elif o.type == "CURVES":
        cv = o.data
        n = len(cv.points)
        pos = [0.0] * (3 * n)
        if n:
            cv.attributes["position"].data.foreach_get("vector", pos)
        d["hair"] = {"name": cv.name, "ncurves": len(cv.curves), "npoints": n,
                     "pos": hashlib.md5(repr([_scalar(x) for x in pos]).encode()).hexdigest(),
                     "attrs": sorted((a.name, a.domain, a.data_type) for a in cv.attributes),
                     "vals": hashlib.md5(repr(sorted(
                         (a.name, [_scalar(x.value) for x in a.data] if a.data_type in ("FLOAT", "INT") else 0)
                         for a in cv.attributes if a.data_type in ("FLOAT", "INT") and a.domain in ("POINT", "CURVE"))).encode()).hexdigest(),
                     "ids": sorted(cv.keys())}
    return d


def files_dump():
    res = {}
    for root, _, names in os.walk(FUZZDIR):
        for name in names:
            path = os.path.join(root, name)
            if os.path.isfile(path):
                res[os.path.relpath(path, FUZZDIR).replace(os.sep, "/")] = [os.path.getsize(path), int(os.path.getmtime(path))]
    return res


def snapshot():
    # What earlier calls wrote to the console is still queued: the console's
    # timer flushes it, and the flush creates its text block. That is the
    # queue draining, not the call under test, so drain it before each look.
    try:
        __import__(pkg + ".models.console", fromlist=["console"]).console.process_messages()
    except Exception:
        pass
    s = {"scenes": {}, "objects": {}, "data": {}}
    for sc in bpy.data.scenes:
        try:
            a = rna_dump(grp.get_addon_data(sc))
        except Exception as e:
            a = "ERR " + str(e)
        s["scenes"][sc.name] = {"addon": a, "frame": [sc.frame_start, sc.frame_end, sc.frame_current],
                                "fps": sc.render.fps, "objs": sorted(o.name for o in sc.objects),
                                "unit": [sc.unit_settings.system, _scalar(sc.unit_settings.scale_length)],
                                "keys": sorted(sc.keys())}
    for o in bpy.data.objects:
        s["objects"][o.name] = obj_dump(o)
    for attr in ("meshes", "objects", "materials", "texts", "images", "scenes", "collections", "actions",
                 "node_groups", "curves", "cameras", "lights", "worlds", "shape_keys", "libraries"):
        s["data"][attr] = sorted(x.name for x in getattr(bpy.data, attr))
    try:
        vl = bpy.context.view_layer
        s["sel"] = sorted(o.name for o in bpy.context.scene.objects if o.select_get(view_layer=vl))
        s["active"] = vl.objects.active.name if vl.objects.active else None
        s["ctx_mode"] = bpy.context.mode
        s["scene"] = bpy.context.scene.name
    except Exception as e:
        s["sel"] = "ERR " + str(e)
    s["files"] = files_dump()
    s["anim"] = {act.name: action_curves(act) for act in bpy.data.actions}
    text = json.dumps(s, default=str)
    snap = Snap(json.loads(text))
    snap.text = text
    return snap


class Snap(dict):
    """A snapshot, with the JSON text it was read back from: two snapshots
    whose texts are equal hold the same values of the same types, so
    :func:`changes` needs no walk for them (most calls change nothing)."""
    text = None


def changes(before, after, lim=6):
    """:func:`diff`, skipped when the two texts are the same."""
    if getattr(before, "text", None) is not None and before.text == after.text:
        return []
    return diff(before, after, lim=lim)


_NAMES_MOD = __import__(pkg + ".core.display_names", fromlist=["x"])
_NAME_RULE = _NAMES_MOD.name_text_refusal
# Text fields the panel lets be blank and refuses when used (the project
# name, emptied or spaced out while typing, is refused by Transfer, Run and
# Connect): only the character rule applies to them.
_BLANK_ALLOWED = {"project_name": _NAMES_MOD.unshowable_character_refusal}
# A name no panel field could hold: a line break and a bidirectional control.
UNREADABLE_NAME = "Bad\nName\u202e"
# A mesh of the fixture that no call of the fixture names, so it has no
# identifier; given to every argument naming an object.
FRESH_NAME = "Fresh"
_OBJECT_ARGS = ("object_name", "object_a", "object_b", "reference_object_name",
                "source")


def unreadable_names(snap):
    """The names in a snapshot that core.display_names refuses: every string
    under a key ending in "name", every object, datablock and scene object
    name. A call that stores one has named something the panel cannot show."""
    found = set()

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                key = str(k)
                rule = _BLANK_ALLOWED.get(key)
                bad = (rule("n", v) if rule is not None
                       else _NAME_RULE("n", v, allow_empty=True)) if isinstance(v, str) else ""
                if isinstance(v, str) and key.endswith("name") and bad:
                    found.add(path + "/" + key + "=" + repr(v))
                walk(v, path + "/" + key)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, path + "/" + str(i))

    walk(snap, "")
    for key in snap.get("objects", {}):
        if _NAME_RULE("n", key):
            found.add("/objects=" + repr(key))
    for attr, names in snap.get("data", {}).items():
        for name in names:
            if isinstance(name, str) and _NAME_RULE("n", name):
                found.add("/data/" + attr + "=" + repr(name))
    return found


def diff(a, b, path="", out=None, lim=6):
    out = [] if out is None else out
    if len(out) >= lim:
        return out
    if type(a) != type(b):
        out.append(f"{path}: {str(a)[:60]} -> {str(b)[:60]}")
    elif isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"{path}/{k}: added")
            elif k not in b:
                out.append(f"{path}/{k}: removed")
            else:
                diff(a[k], b[k], f"{path}/{k}", out, lim)
            if len(out) >= lim:
                break
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: len {len(a)} -> {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff(x, y, f"{path}[{i}]", out, lim)
                if len(out) >= lim:
                    break
    elif a != b:
        out.append(f"{path}: {str(a)[:60]} -> {str(b)[:60]}")
    return out


# Fields an addition moves without removing anything the user held: the
# overlay's version counter and painted colors, and the pointers to the current
# row (``..._index``, ``current_group_uuid``) a new row takes.
_POINTERS = ("/overlay_version", "/color", "_index", "/current_group_uuid")


def rewrites(a, b, path="", out=None, lim=8):
    """What ``b`` removes or rewrites of ``a``: the paths where a value of
    ``a`` is gone or differs. A key or an element only ``b`` holds is an
    addition and is not listed, nor is the take-up of a free group slot (a
    slot that was not active) or a move of one of the row pointers above. A
    list is read as a sequence the call may insert into, at the top as an Add
    button does: each element of ``a`` must be found, with at most additions,
    in ``b`` in the same order."""
    out = [] if out is None else out
    if len(out) >= lim:
        return out
    if any(t in path for t in _POINTERS):
        return out
    if type(a) != type(b):
        out.append(f"{path}: {str(a)[:60]} -> {str(b)[:60]}")
    elif isinstance(a, dict):
        if a.get("active") is False and "uuid" in a:
            return out
        for k in a:
            if k not in b:
                out.append(f"{path}/{k}: removed")
            else:
                rewrites(a[k], b[k], f"{path}/{k}", out, lim)
    elif isinstance(a, list):
        at = 0
        for i, x in enumerate(a):
            while at < len(b) and rewrites(x, b[at], path, [], 1):
                at += 1
            if at == len(b):
                out.append(f"{path}[{i}]: removed or rewritten")
                break
            at += 1
    elif a != b:
        out.append(f"{path}: {str(a)[:60]} -> {str(b)[:60]}")
    return out


# ---------------------------------------------------------------- fixture
CTX = {}
_FRESH = False  # the open file is a pristine fixture no tool has touched


FIXFAIL = []
_UNDO_STEPS = __import__(pkg + ".mcp.undo_steps", fromlist=["x"])


def reply_shape_faults(reply):
    """What a reply says about itself that is not so: a flag that is not a
    bool, a ``warnings`` that is not a list of lines, an ``unavailable_reason``
    beside a clickable operator or without text. These are the fields tools
    gained to state what the panel states."""
    faults = []

    def walk(node, path):
        if isinstance(node, dict):
            for key in ("capture_available", "frames_arriving", "missing", "clickable"):
                if key in node and not isinstance(node[key], bool):
                    faults.append(f"{path}.{key} is {node[key]!r}, not a bool")
            if "warnings" in node:
                w = node["warnings"]
                if not isinstance(w, list) or not all(isinstance(x, str) and x for x in w):
                    faults.append(f"{path}.warnings is {str(w)[:60]!r}, not a list of lines")
            if "unavailable_reason" in node:
                r = node["unavailable_reason"]
                if not isinstance(r, str) or not r:
                    faults.append(f"{path}.unavailable_reason is {r!r}")
                if node.get("clickable") is not False:
                    faults.append(f"{path} gives a reason with clickable {node.get('clickable')!r}")
            for k, v in node.items():
                walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node[:400]):
                walk(v, f"{path}[{i}]")

    walk(reply, "reply")
    return faults[:3]


def _non_english(value, path=""):
    """The strings of a reply that hold Japanese, Chinese or Korean text."""
    found = []
    if isinstance(value, str):
        # The fuzzer's own unicode probe is echoed back by name; it is the
        # caller's text, not the add-on's.
        value = value.replace("\u65e5\u672c\u8a9e", "")
        if any("\u3040" <= c <= "\u30ff" or "\u3400" <= c <= "\u9fff"
               or "\uac00" <= c <= "\ud7af" or "\uff00" <= c <= "\uffef"
               for c in value):
            found.append((path, value[:120]))
    elif isinstance(value, dict):
        for k, v in value.items():
            found += _non_english(v, path + "." + str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            found += _non_english(v, path + "[%d]" % i)
    return found


def T(tool, **kw):
    try:
        r = REG[tool]["func"](kw)
    except Exception as e:
        r = {"status": "RAISED", "message": type(e).__name__ + ": " + str(e)}
    if r.get("status") != "success":
        FIXFAIL.append((tool, str(kw)[:150], str(r)[:200]))
    return r


def mesh_obj(name, verts, edges, faces, scene=None, loc=(0, 0, 0)):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, edges, faces)
    o = bpy.data.objects.new(name, me)
    o.location = loc
    (scene or bpy.context.scene).collection.objects.link(o)
    return o


def grid_geom(n, z=0.0):
    v = [(i * 0.25, j * 0.25, z) for j in range(n + 1) for i in range(n + 1)]
    f = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
         for j in range(n) for i in range(n)]
    return v, f


def reset_file():
    bpy.ops.wm.read_homefile(use_empty=True)


def build_fixture():
    if os.path.isdir(FUZZDIR):
        shutil.rmtree(FUZZDIR)
    os.makedirs(FUZZDIR)
    sc = bpy.context.scene
    v, f = grid_geom(4)
    cloth = mesh_obj("Cloth", v, [], f)
    cloth2 = mesh_obj("Cloth2", v, [], f, loc=(0, 0, 0.0))
    cloth2.location = (1.0, 0, 0)
    solid = mesh_obj("Solid", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [],
                     [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)], loc=(0, 0, 2))
    rod = mesh_obj("Rod", [(0, 0, 0), (0.2, 0, 0), (0.4, 0, 0), (0.6, 0, 0)], [(0, 1), (1, 2), (2, 3)], [], loc=(0, 0, 3))
    sand = mesh_obj("Sand", [(x, y, z) for x in (0, .5) for y in (0, .5) for z in (0, .5)], [],
                    [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], loc=(0, 0, 4))
    T("convert_to_particle_mesh", object_name="Sand", grain_radius=0.1)
    fv, ff = grid_geom(2, 0.0)
    floor = mesh_obj("Floor", fv, [], ff, loc=(0, 0, -1))
    for ob in (cloth, cloth2, solid, rod, sand, floor):
        pass
    CTX.clear()
    for key, typ, objs in (("shell", "SHELL", ["Cloth"]), ("shell2", "SHELL", ["Cloth2"]),
                           ("solid", "SOLID", ["Solid"]), ("rod", "ROD", ["Rod"]),
                           ("sand", "SAND", ["Sand"]), ("static", "STATIC", ["Floor"])):
        r = T("create_group", name=key, type=typ)
        CTX[key] = r.get("group_uuid")
        if CTX[key]:
            T("add_objects_to_group", group_uuid=CTX[key], object_names=objs)
    # pins on the shell group
    T("create_vertex_group", object_name="Cloth", name="pinA", indices=[0, 1, 2], weight=1.0)
    T("create_vertex_group", object_name="Cloth", name="pinB", indices=[22, 23, 24], weight=0.5)
    T("add_pin_vertex_group", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinA")
    T("add_pin_vertex_group", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinB")
    T("add_pin_operation", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinA", op_type="MOVE_BY",
      frame_start=2, frame_end=10, delta=[0, 0, 0.5])
    T("add_pin_operation", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinA", op_type="SPIN",
      frame_start=11, frame_end=20, spin_axis=[0, 0, 1], spin_angular_velocity=30.0)
    T("add_pin_keyframe", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinB")
    T("create_vertex_group", object_name="Cloth2", name="pinC", indices=[0], weight=1.0)
    T("add_pin_vertex_group", group_uuid=CTX["shell2"], vertex_group_identifier="Cloth2::pinC")
    T("add_static_op", group_uuid=CTX["static"], object_name="Floor", op_type="MOVE_BY",
      frame_start=2, frame_end=6, delta=[0, 0, 0.1])
    T("add_velocity_keyframe", group_uuid=CTX["solid"], object_name="Solid", frame=1,
      direction=[1, 0, 0], speed=1.0)
    T("set_use_collision_windows", group_uuid=CTX["solid"], enable=True)
    T("add_collision_window", group_uuid=CTX["solid"], object_name="Solid", frame_start=2, frame_end=9)
    T("add_invisible_wall", position=[0, 0, -2], normal=[0, 0, 1])
    T("add_invisible_sphere", position=[0, 0, 5], radius=0.5)
    T("add_merge_pair", object_a="Cloth", object_b="Cloth2")
    T("add_dynamic_param", param_type="WIND")
    T("add_material_map", group_uuid=CTX["shell"], parameter="friction", source_type="VERTEX_GROUP",
      source_name="pinA", target_value=0.5)
    T("set_save_checkpoint_frames", frames=[3, 6]) if "set_save_checkpoint_frames" in REG else None
    pd = mesh_obj("Pd", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [],
                  [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)], loc=(12, 0, 0))
    CTX["pdrd"] = T("create_group", name="pdrd", type="PDRD").get("group_uuid")
    T("add_objects_to_group", group_uuid=CTX["pdrd"], object_names=["Pd"])
    T("create_curve", name="CurveB")
    T("add_curve_spline", name="CurveB", points=[[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    # A ROD curve object, finalized, in its own ROD group (CurveB stays a pending builder).
    T("create_curve", name="RodCurve", bevel_depth=0.01)
    T("add_curve_spline", name="RodCurve", points=[[0, 0, 6], [0.3, 0, 6], [0.6, 0, 6], [0.9, 0, 6]])
    T("finalize_curve", name="RodCurve")
    CTX["rodc"] = T("create_group", name="rodc", type="ROD").get("group_uuid")
    T("add_objects_to_group", group_uuid=CTX["rodc"], object_names=["RodCurve"])
    # A Hair Curves object in a ROD group, with a weighted pin.
    hc = bpy.data.hair_curves.new("HairData")
    hc.add_curves([4, 4, 4])
    hpos = [(0.05 * i + 2.0, 0.0, 7.0 + 0.1 * c) for c in range(3) for i in range(4)]
    hc.attributes["position"].data.foreach_set("vector", [x for p in hpos for x in p])
    hair = bpy.data.objects.new("Hair", hc)
    bpy.context.scene.collection.objects.link(hair)
    CTX["hair"] = T("create_group", name="hair", type="ROD").get("group_uuid")
    T("add_objects_to_group", group_uuid=CTX["hair"], object_names=["Hair"])
    T("add_pin_vertex_group", group_uuid=CTX["hair"], vertex_group_identifier="Hair::Roots")
    T("add_pin_vertex_group", group_uuid=CTX["hair"], vertex_group_identifier="Hair::wp", indices=[5, 6], weights=[0.5, 1.0])
    T("add_pin_vertex_group", group_uuid=CTX["rodc"], vertex_group_identifier="RodCurve::cp", indices=[0, 1])
    T("create_vertex_group", object_name="Rod", name="rp", indices=[0, 1], weight=1.0)
    T("add_pin_vertex_group", group_uuid=CTX["rod"], vertex_group_identifier="Rod::rp")
    mesh_obj("Extra", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)], loc=(5, 0, 0))
    mesh_obj("CubeX", [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], [],
             [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], loc=(8, 0, 0))
    T("create_vertex_group", object_name="Cloth", name="pinD", indices=[10, 11], weight=1.0)
    T("create_vertex_group", object_name="Solid", name="sp", indices=[0, 1, 2], weight=1.0)
    T("add_pin_vertex_group", group_uuid=CTX["solid"], vertex_group_identifier="Solid::sp")
    T("add_static_op", group_uuid=CTX["static"], object_name="Floor", op_type="SPIN",
      frame_start=7, frame_end=9, spin_axis=[0, 0, 1], spin_angular_velocity=10.0)
    T("add_dynamic_param_keyframe", param_type="WIND", frame=5, wind_strength=1.0, wind_direction=[0, 1, 0])
    T("add_collider_keyframe", index=0, frame=5, position=[0, 0, -1])
    T("add_material_map_sample", group_uuid=CTX["shell"], index=0, frame=5, source_name="pinA")
    T("copy_material_parameters", group_uuid=CTX["shell"])
    T("copy_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinA")
    T("copy_velocity_keyframes", group_uuid=CTX["solid"], object_name="Solid")
    T("set_group_material_keyframe", group_uuid=CTX["shell"], property_name="bend", frame=5, value=1.0)
    T("set_scene_keyframe", setting="air_density", frame=5, value=0.005)
    T("save_profile", kind="SCENE", name="p1", path=os.path.join(FUZZDIR, "scene.json"))
    # second scene with its own group
    s2 = bpy.data.scenes.new("Scene2")
    c3 = mesh_obj("Cloth3", v, [], f, scene=s2)
    win = bpy.context.window
    if win is not None:
        win.scene = s2
        T("create_group", name="s2g", type="SHELL")
        CTX["s2"] = T("get_active_groups").get("groups", [{}])[0].get("uuid")
        win.scene = sc
    bpy.context.view_layer.objects.active = cloth
    for o in bpy.context.scene.objects:
        o.select_set(o is cloth)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(FUZZDIR, "proj.blend"))
    # Made after the save, which gives every object an identifier: this one
    # has none, and every group refuses it (a face twice), so a refused call
    # that names it is seen stamping it (FRESH_NAME).
    mesh_obj(FRESH_NAME, [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
             [(0, 1, 2, 3), (0, 1, 2, 3)], loc=(10, 0, 0))
    if bpy.data.objects[FRESH_NAME].keys():
        FIXFAIL.append(("fixture", "", FRESH_NAME + " has an identifier"))
    CTX["sc"] = sc.name
    if CFG.get("other_scene") and bpy.context.window is not None:
        # The calls run in a scene that holds none of the fixture's groups.
        bpy.context.window.scene = bpy.data.scenes["Scene2"]


# ---------------------------------------------------------------- arguments
NAME_VALUE = {
    "group_uuid": lambda: CTX["shell"],
    "object_name": lambda: "Cloth",
    "object_names": lambda: ["Cloth"],
    "vertex_group_identifier": lambda: "Cloth::pinA",
    "object_a": lambda: "Cloth",
    "object_b": lambda: "Cloth2",
    "index": lambda: 0,
    "frame": lambda: 5,
    "frame_start": lambda: 3,
    "frame_end": lambda: 8,
}

# per tool overrides of the base value of an argument
OVERRIDE = {
    "set_velocity_keyframe": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid", "frame": lambda: 1},
    "add_velocity_keyframe": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid", "frame": lambda: 4},
    "remove_velocity_keyframe": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid"},
    "list_velocity_keyframes": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid"},
    "clear_velocity_keyframes": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid"},
    "copy_velocity_keyframes": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid"},
    "paste_velocity_keyframes": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid"},
    "add_collision_window": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid"},
    "set_collision_window": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid"},
    "remove_collision_window": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid"},
    "list_collision_windows": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid"},
    "clear_collision_windows": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid"},
    "set_use_collision_windows": {"group_uuid": lambda: CTX["solid"]},
    "add_static_op": {"group_uuid": lambda: CTX["static"], "object_name": lambda: "Floor"},
    "remove_static_op": {"group_uuid": lambda: CTX["static"], "object_name": lambda: "Floor"},
    "set_static_op": {"group_uuid": lambda: CTX["static"], "object_name": lambda: "Floor"},
    "move_static_op": {"group_uuid": lambda: CTX["static"], "object_name": lambda: "Floor"},
    "list_static_ops": {"group_uuid": lambda: CTX["static"], "object_name": lambda: "Floor"},
    "clear_static_ops": {"group_uuid": lambda: CTX["static"], "object_name": lambda: "Floor"},
    "set_object_locks": {"group_uuid": lambda: CTX["solid"], "object_name": lambda: "Solid"},
    "remove_object_from_group": {},
    "add_objects_to_group": {"group_uuid": lambda: CTX["shell2"], "object_names": lambda: ["Cloth3x"]},
    "set_group_type": {"group_uuid": lambda: CTX["shell2"]},
    "create_vertex_group": {"name": lambda: "newvg", "indices": lambda: [0, 1]},
    "add_pin_vertex_group": {"vertex_group_identifier": lambda: "Cloth::pinB"},
}


def schema_base(prop, name):
    if "enum" in prop and prop["enum"]:
        return prop["enum"][0]
    if "anyOf" in prop:
        return schema_base(prop["anyOf"][0], name)
    t = prop.get("type")
    if t == "integer":
        lo = prop.get("minimum")
        return int(lo) if lo is not None else 1
    if t == "number":
        lo = prop.get("minimum")
        hi = prop.get("maximum")
        v = 1.0 if lo is None else max(lo, 0.5 if (hi is None or hi >= 0.5) else lo)
        if hi is not None and v > hi:
            v = hi
        return v
    if t == "boolean":
        return True
    if t == "string":
        return "v"
    if t == "array":
        n = prop.get("minItems", 3 if "position" in name else 0) or 0
        it = prop.get("items", {})
        return [schema_base(it, name) for _ in range(max(n, 1) if it else n)] if n else []
    if t == "object":
        return {}
    return 1


def _p(*a):
    return lambda: os.path.join(FUZZDIR, *a)


RECIPE = {
    "add_invisible_wall": lambda: {"position": [0, 0, -2], "normal": [0, 0, 1]},
    "add_invisible_sphere": lambda: {"position": [0, 0, 5], "radius": 0.5},
    "add_curve_spline": lambda: {"name": "CurveB", "points": [[0, 0, 0], [1, 1, 0]]},
    "set_curve_material": lambda: {"name": "CurveB", "spline_index": 0, "material_name": "M1", "create_if_missing": True},
    "finalize_curve": lambda: {"name": "CurveB"},
    "set_pdrd_hinge": lambda: {"group_uuid": CTX["pdrd"], "object_name": "Pd"},
    "set_bend_reference": lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "reference_object_name": "Cloth2"},
    "add_objects_to_group": lambda: {"group_uuid": CTX["shell2"], "object_names": ["Extra"]},
    "set_intersection_allowance_objects": lambda: {"group_uuid": CTX["shell"], "allowance": "self", "object_names": ["Cloth"]},
    "add_pin_vertex_group": lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD"},
    "move_pin_vertex_group": lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "direction": "DOWN"},
    "set_group_material_properties": lambda: {"group_uuid": CTX["shell"], "properties": {"friction": 0.3}},
    "set_group_material_locks": lambda: {"group_uuid": CTX["shell"], "locks": {"friction": True}},
    "set_merge_pair_properties": lambda: {"object_a": "Cloth", "object_b": "Cloth2", "stitch_stiffness": 0.5},
    "set_visualization_settings": lambda: {"hide_pins": True},
    "refresh_full_pin_state": lambda: {"group_uuid": CTX["solid"], "vertex_group_identifier": "Solid::sp"},
    "set_pin_operation": lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "index": 0, "spin_angular_velocity": 10.0},
    "move_pin_operation": lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "index": 0, "new_index": 1},
    "add_pin_keyframe": lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinB"},
    "set_static_op": lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "index": 0, "frame_end": 9},
    "move_static_op": lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "index": 0, "new_index": 1},
    "remove_velocity_keyframe": lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "frame": 1},
    "set_collision_window": lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "index": 0, "frame_end": 7},
    "set_pin_animation": lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "positions": [[[0.0, 0.0, 0.0]] * 25] * 2},
    "remove_dynamic_param": lambda: {"param_type": "WIND"},
    "add_dynamic_param_keyframe": lambda: {"param_type": "WIND", "frame": 7, "wind_direction": [1.0, 0.0, 0.0], "wind_strength": 2.0},
    "remove_dynamic_param_keyframe": lambda: {"param_type": "WIND", "frame": 5},
    "remove_collider_keyframe": lambda: {"index": 0, "frame": 5},
    "add_collider_keyframe": lambda: {"index": 0, "frame": 7, "position": [0, 0, -1.5]},
    "merge_by_distance": lambda: {"object_names": ["Cloth"], "acknowledge": True},
    "remove_loose_vertices": lambda: {"object_names": ["Cloth"], "acknowledge": True},
    "dissolve_degenerate_faces": lambda: {"object_names": ["Cloth"], "acknowledge": True},
    "set_material_map": lambda: {"group_uuid": CTX["shell"], "index": 0, "target_value": 0.7},
    "remove_material_map_sample": lambda: {"group_uuid": CTX["shell"], "index": 0, "frame": 5},
    "apply_material_preset": lambda: {"group_uuid": CTX["shell"], "preset_name": "Silk"},
    "list_profiles": lambda: {"kind": "SCENE", "path": os.path.join(FUZZDIR, "scene.json")},
    "save_profile": lambda: {"kind": "SCENE", "name": "p1", "path": os.path.join(FUZZDIR, "scene.json")},
    "load_profile": lambda: {"kind": "SCENE", "name": "p1", "path": os.path.join(FUZZDIR, "scene.json")},
    "set_force_field_targets": lambda: {"source": "SCRIPT"},
    "populate_example": lambda: {"example": "noodle"},
    "set_group_material_keyframe": lambda: {"group_uuid": CTX["shell"], "property_name": "bend", "frame": 7, "value": 2.0},
    "remove_group_material_keyframe": lambda: {"group_uuid": CTX["shell"], "property_name": "bend", "frame": 5},
    "set_scene_keyframe": lambda: {"setting": "air_density", "frame": 7, "value": 0.002},
    "remove_scene_keyframe": lambda: {"setting": "air_density", "frame": 5},
    "set_viewport_preview": lambda: {"group_uuid": CTX["solid"], "velocity": True},
    "set_console_log_path": lambda: {"log_file_path": os.path.join(FUZZDIR, "c.log")},
    "convert_to_particle_mesh": lambda: {"object_name": "CubeX", "grain_radius": 0.1},
    "select_pin_vertices": lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA"},
}

PREP = {
    "set_bend_reference": lambda: T("set_group_material_properties", group_uuid=CTX["shell"],
                                    properties={"bend_rest_angle_source": "FROM_REFERENCE"}),
    "select_pin_vertices": lambda: _enter_edit("Cloth"),
    "set_intersection_allowance_objects": lambda: T("set_group_material_properties", group_uuid=CTX["shell"], properties={"allow_self_intersection": True}),
}


def _enter_edit(name):
    o = bpy.data.objects[name]
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT")


# Profiles re-aim every base call at another group type: the group, object and
# pin the recipes name (the shell's) are swapped for the profile's.
PROFILES = {
    "hair": ("hair", "Hair", "Hair::Roots"),
    "rodcurve": ("rodc", "RodCurve", "RodCurve::cp"),
    "rodmesh": ("rod", "Rod", "Rod::rp"),
    "sand": ("sand", "Sand", "Sand::none"),
    "pdrd": ("pdrd", "Pd", "Pd::none"),
}


def _prof(v):
    prof = CFG.get("profile")
    if not prof:
        return v
    gkey, obj, pin = PROFILES[prof]
    if isinstance(v, list):
        return [_prof(x) for x in v]
    if isinstance(v, str):
        for k in ("shell", "shell2", "solid", "static"):
            if CTX.get(k) and v == CTX[k]:
                return CTX[gkey]
        if v in ("Cloth", "Solid", "Floor", "Cloth2"):
            return obj
        if v.startswith("Cloth::") or v.startswith("Solid::"):
            return pin
    return v


def base_args(tool):
    return {k: _prof(v) for k, v in _base_args(tool).items()}


def _base_args(tool):
    if tool in RECIPE:
        return RECIPE[tool]()
    sch = TOOLS[tool]["inputSchema"]
    ov = OVERRIDE.get(tool, {})
    args = {}
    for k, p in sch.get("properties", {}).items():
        req = k in sch.get("required", [])
        if k in ov:
            args[k] = ov[k]()
        elif req:
            args[k] = NAME_VALUE[k]() if k in NAME_VALUE else schema_base(p, k)
    return args


def prop_base(tool, k, p):
    return _prof(_prop_base(tool, k, p))


def _prop_base(tool, k, p):
    if tool in RECIPE:
        rv = RECIPE[tool]()
        if k in rv:
            return rv[k]
    ov = OVERRIDE.get(tool, {})
    if k in ov:
        return ov[k]()
    if k in NAME_VALUE:
        return NAME_VALUE[k]()
    return schema_base(p, k)


NAN = float("nan")
INF = float("inf")


def mutations(p, base):
    """(label, value, in_schema) for one property schema."""
    ms = []
    t = p.get("type")
    if "anyOf" in p:
        for i, sub in enumerate(p["anyOf"]):
            for lab, v, ok in mutations(sub, base):
                ms.append((f"any{i}:{lab}", v, None if ok else None))
        return [(l, v, None) for l, v, _ in ms] + [("anyOf:str-junk", "zz", False), ("anyOf:neg", -1, False)]
    if "enum" in p:
        for m in p["enum"]:
            ms.append((f"enum:{m}", m, True))
        e0 = p["enum"][0]
        if isinstance(e0, str):
            ms += [("enum:lower", e0.lower(), None), ("enum:space", " " + e0 + " ", None),
                   ("enum:junk", "NOT_A_MEMBER", False), ("enum:empty", "", False),
                   ("enum:long", "A" * 100000, False)]
    if t in ("integer", "number"):
        lo, hi = p.get("minimum"), p.get("maximum")
        step = 1 if t == "integer" else 1e-6
        if lo is not None:
            ms += [("min", lo, True), ("below-min", lo - step if t == "number" else lo - 1, False),
                   ("below-min-big", lo - 1e6, False)]
        if hi is not None:
            ms += [("max", hi, True), ("above-max", hi + step if t == "number" else hi + 1, False),
                   ("above-max-big", hi + 1e6, False)]
        ms += [("zero", 0, lo is None or lo <= 0), ("neg-one", -1, lo is None or lo <= -1),
               ("negzero", -0.0, lo is None or lo <= 0), ("nan", NAN, False), ("inf", INF, False),
               ("-inf", -INF, False), ("nan-str", "NaN", False), ("inf-str", "Infinity", False),
               ("huge-int", 2 ** 63, None if t == "number" else False), ("huge-float", 1e308, None),
               ("float-for-int", 1.5, t == "number"), ("str-num", "1", False), ("bool", True, False),
               ("list", [1], False), ("dict", {"a": 1}, False), ("null", None, None)]
        if t == "integer" and isinstance(base, int) and not isinstance(base, bool):
            # The same number as a JSON float ("3.0"): a client that writes
            # numbers that way sends every integer so (WHOLE_FLOAT_REFUSED).
            ms.append(("whole-float", float(base), True))
    elif t == "string":
        ms += [("empty", "", None), ("long", "x" * 100000, None), ("unicode", "é日本語🙂‮", None),
               ("nul", "a\x00b", None), ("path", "../../etc/passwd", None), ("space", "  ", None),
               ("num", 1, False), ("bool", True, False), ("list", ["a"], False), ("dict", {"a": 1}, False),
               ("null", None, None), ("nan", NAN, False)]
    elif t == "boolean":
        ms += [("true", True, True), ("false", False, True), ("zero", 0, False), ("one", 1, False),
               ("str-true", "true", False), ("str-false", "false", False), ("str-empty", "", False),
               ("null", None, None), ("list", [], False)]
    elif t == "array":
        lo, hi = p.get("minItems"), p.get("maxItems")
        it = p.get("items", {})
        ib = schema_base(it, "x") if it else 0
        ms += [("empty", [], lo in (None, 0)), ("not-list", "abc", False), ("dict", {"a": 1}, False),
               ("num", 1, False), ("null", None, None), ("nested", [[ib]], False),
               ("dupes", [ib, ib, ib], lo in (None, 0, 1, 2, 3) and hi in (None, 3, 4, 5)),
               ("long", [ib] * 10000, hi is None), ("with-null", [None], False),
               ("with-nan", [NAN] if it.get("type") == "number" else [NAN], False),
               ("with-inf", [INF] * (hi or 3), False)]
        if lo is not None:
            ms.append(("short", [ib] * max(lo - 1, 0), lo - 1 == 0 or False))
        if hi is not None:
            ms.append(("long+1", [ib] * (hi + 1), False))
            ms.append(("full", [ib] * hi, True))
        if it.get("type") == "string":
            ms += [("dupe-names", ["Cloth", "Cloth"], None), ("empty-name", [""], None),
                   ("num-elem", [1], False), ("unicode-name", ["日本語"], None)]
        if it.get("type") in ("integer", "number"):
            # A list's bound sits on its items; each element at it and past it.
            if it.get("minimum") is not None:
                ms += [("elem-min", [it["minimum"]], True), ("elem-below-min", [it["minimum"] - 1], False)]
            if it.get("maximum") is not None:
                ms += [("elem-max", [it["maximum"]], True), ("elem-above-max", [it["maximum"] + 1], False)]
        if it.get("type") == "integer" and isinstance(ib, int) and not isinstance(ib, bool):
            ms.append(("whole-float-elem", [float(ib)], True))
        if it.get("type") == "integer":
            ms += [("neg-elem", [-1], None), ("big-elem", [2 ** 40], None), ("dupe-idx", [0, 0, 1], None),
                   ("float-elem", [0.5], False), ("str-elem", ["0"], False)]
        if it.get("type") == "number":
            ms += [("negzero-elem", [-0.0] * (lo or 3), True), ("big-elem", [1e30] * (lo or 3), None),
                   ("str-elem", ["1"] * (lo or 3), False)]
    elif t == "object":
        ms += [("empty", {}, True), ("not-dict", [], False), ("null", None, None), ("str", "x", False),
               ("nested-junk", {"zz": {"y": 1}}, None)]
    else:
        ms += [("str", "zz", None), ("null", None, None)]
    return ms


def in_schema(v, p):
    """Is v admitted by schema p (None means null for an optional)?"""
    if v is None:
        return True
    if "anyOf" in p:
        return any(in_schema(v, s) for s in p["anyOf"])
    t = p.get("type")
    if "enum" in p and v not in p["enum"]:
        return False
    if t == "integer":
        if isinstance(v, bool) or not isinstance(v, int):
            if isinstance(v, float) and v == int(v) and not math.isinf(v):
                pass
            else:
                return False
    elif t == "number":
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
            return False
    elif t == "string":
        if not isinstance(v, str):
            return False
    elif t == "boolean":
        if not isinstance(v, bool):
            return False
    elif t == "array":
        if not isinstance(v, list):
            return False
        if "minItems" in p and len(v) < p["minItems"]:
            return False
        if "maxItems" in p and len(v) > p["maxItems"]:
            return False
        return all(in_schema(x, p.get("items", {})) if x is not None else False for x in v)
    elif t == "object":
        if not isinstance(v, dict):
            return False
    if t in ("integer", "number") and isinstance(v, (int, float)):
        if "minimum" in p and v < p["minimum"]:
            return False
        if "maximum" in p and v > p["maximum"]:
            return False
    return True


# ---------------------------------------------------------------- run
def jd(x):
    return json.loads(json.dumps(x, default=lambda o: repr(o)[:80]))


# A call slower than this is a finding (5 s unless named). populate_example
# builds a whole example scene: "base" took 4.2 s headless on Linux and 6.4 s
# on a Windows g4dn.2xlarge, so 5 s flagged the example, not a hang.
SLOW_SECONDS = {"populate_example": 20.0}


def record(sink, kind, tool, label, args, reply, extra=None):
    FINDINGS.append((kind, tool, label))
    if sink is not None:
        text = json.dumps({
            "kind": kind, "tool": tool, "label": label,
            "args": jd(args) if len(json.dumps(jd(args))) < 400 else "<big>",
            "reply": jd(reply) if len(json.dumps(jd(reply))) < 500 else str(reply)[:500],
            "extra": extra}, default=str)
        sink.write(text + "\n")
        sink.flush()


_PREFER = ("below-min", "above-max", "enum:junk", "short", "long+1", "not-list", "nan", "dict", "list", "str-num")


def _is_frame_arg(label):
    """True for a case that varies an argument naming a frame."""
    return "frame" in label.split(":", 1)[0].split(".", 1)[0]


def _whole(v):
    """*v* with every whole float turned into the integer it names."""
    if isinstance(v, float) and math.isfinite(v) and v == int(v):
        return int(v)
    if isinstance(v, list):
        return [_whole(x) for x in v]
    if isinstance(v, dict):
        return {k: _whole(x) for k, x in v.items()}
    return v


def whole_twin(label, args):
    """The call of a whole-float case with that one argument sent as an
    integer, or None for a case that is not one."""
    if "whole" not in label.rsplit(":", 1)[-1]:
        return None
    key = label.split(":", 1)[0]
    twin = dict(args)
    if key in twin:
        twin[key] = _whole(twin[key])
        return twin
    outer, _, inner = key.partition(".")
    if outer in twin and isinstance(twin[outer], dict) and inner in twin[outer]:
        twin[outer] = dict(twin[outer])
        twin[outer][inner] = _whole(twin[outer][inner])
        return twin
    return None


def trim_cases(cases, ro):
    """A deterministic few: the base call, and up to two schema-excluded
    values per argument, preferring a bound, a non-member, a wrong length."""
    out = [c for c in cases if c[0] == "base"]
    if ro:
        return out
    per = {}
    for lab, args, ok in cases:
        if lab == "base":
            continue
        if lab.startswith(("missing:", "null:")) or lab in ("extra", "empty-args"):
            out.append((lab, args, ok))
        elif lab.endswith(":negzero-elem") and len(args.get(lab.split(":", 1)[0]) or []) == 3:
            # A zero vector beside the call's magnitudes: accepted only where
            # nothing pairs it with one (ZERO_DIRECTION_STORED).
            out.append((lab, args, ok))
        elif lab.endswith((":whole-float", ":whole-float-elem")):
            out.append((lab, args, ok))
        elif _is_frame_arg(lab) and lab.endswith(
                (":max", ":above-max", ":huge-int", ":elem-max", ":elem-above-max")):
            # A frame argument just at, and just past, the timeline's last.
            out.append((lab, args, ok))
        elif lab.endswith((":unreadable", ":fresh")):
            # A name no panel field could hold: refused, or stored
            # (UNREADABLE_NAME_STORED).
            out.append((lab, args, ok))
        elif ok is False and not lab.endswith(("long", "huge-int", "huge-float", "unicode", "nul")):
            per.setdefault(lab.split(":", 1)[0], []).append((lab, args, ok))
    for arg, lst in per.items():
        lst.sort(key=lambda c: min([i for i, p in enumerate(_PREFER) if c[0].endswith(":" + p)] or [99]))
        out.extend(lst[:2])
    return out


# Each scene job, stood in for by its own flag, with the word a tool's
# description must use when the job refuses the tool (JOB_REFUSAL_UNSTATED).
_sdo = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["x"])
_pco = __import__(pkg + ".ui.dynamics.pin_capture_ops", fromlist=["x"])
_bko = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])
_dbg = __import__(pkg + ".ui.debug_ops", fromlist=["x"])
_enc = __import__(pkg + ".core.encode_progress", fromlist=["x"])
_iso = __import__(pkg + ".mesh_ops.intersection_ops", fromlist=["x"])
_com = __import__(pkg + ".core.client", fromlist=["x"]).communicator
JOBS = (
    ("bake", "bake", lambda on: _bko._bake_job.__setitem__("active", on)),
    ("render", "render animation", lambda on: _dbg._render_anim_state.__setitem__("running", on)),
    ("encode", "encod", lambda on: _enc.begin(1, "fuzz") if on else _enc.end()),
    ("resolve", "resolve", lambda on: _iso.set_busy({"kind": "fuzz"} if on else None)),
    ("static_capture", "captur", lambda on: _sdo._capture_job.__setitem__("active", on)),
    ("pin_capture", "captur", lambda on: _pco._capture_job.__setitem__("active", on)),
    # A frame part way through being applied, which a fetch or a running
    # simulation brings.
    ("fetch", "fetch", lambda on: _com.set_applying(on)),
)
# What a refusal for a running job says (core of every job sentence).
_JOB_WORDS = ("in progress", "being encoded", "stepping the frame", "already running",
              "fetching or applying")


def job_pass(tool, args, f):
    """The base call under each running job: a refusal that names the job
    must be one the tool's description states. Returns True when a call was
    accepted (the fixture may have changed). A tool the first job refuses for
    something else is not held by the scene jobs, and the rest are skipped.
    Every job is tried, also after one accepted the call (on the fixture that
    call left), since a tool can be held by one job alone (taking an object
    out of its group by Render Animation). A reply that reads the same
    whatever job runs is about something else ("Nothing in progress to
    abort"), so only replies that differ between jobs count."""
    desc = " ".join(TOOLS[tool].get("description", "").split()).lower()
    replies = []
    wrote = False
    for job, word, setflag in JOBS:
        setflag(True)
        try:
            reply = REG[tool]["func"](dict(args))
        except Exception as e:
            reply = {"status": "RAISED", "message": type(e).__name__ + ": " + str(e)}
        finally:
            setflag(False)
        if not isinstance(reply, dict) or reply.get("status") != "error":
            wrote = True
            replies.append((job, word, None, reply))
            continue
        text = str(reply.get("message", ""))
        replies.append((job, word, text, reply))
        if job == "bake" and not any(w in text for w in _JOB_WORDS):
            return False
    if len({text for _j, _w, text, _r in replies}) > 1:
        for job, word, text, reply in replies:
            if text is not None and any(w in text for w in _JOB_WORDS) and word not in desc:
                record(f, "JOB_REFUSAL_UNSTATED", tool, job, args, reply, [word])
    return wrote


def run_tool(tool, f, stats):  # a generator: yields after each fixture rebuild so Blender's event loop runs
    schema = TOOLS[tool]["inputSchema"]
    props = schema.get("properties", {})
    req = schema.get("required", [])
    ro = TOOLS[tool].get("annotations", {}).get("readOnlyHint", False)
    invalid_only = tool in NEVER
    if tool in NEVER and tool not in CFG.get("force", []):
        stats["skipped"].append(tool)
        return
        yield
    global _FRESH
    if not _FRESH or tool in PREP:
        reset_file()
        yield
        build_fixture()
        yield
    _FRESH = tool not in PREP
    PREP.get(tool, lambda: None)()
    first = dict(CTX)
    base = base_args(tool)
    cases = [("base", dict(base), True)]
    for k, p in props.items():
        b = prop_base(tool, k, p)
        for lab, v, ok in mutations(p, b):
            a = dict(base)
            a[k] = v
            cases.append((f"{k}:{lab}", a, ok if ok is not None else None))
    for k, p in props.items():
        if p.get("type") == "string" and k.endswith("name"):
            a = dict(base)
            a[k] = UNREADABLE_NAME
            cases.append((f"{k}:unreadable", a, None))
    for k, p in props.items():
        if k in _OBJECT_ARGS and p.get("type") == "string":
            a = dict(base)
            a[k] = FRESH_NAME
            cases.append((f"{k}:fresh", a, None))
        elif k == "object_names":
            a = dict(base)
            a[k] = [FRESH_NAME]
            cases.append((f"{k}:fresh", a, None))
    for k in req:
        a = dict(base)
        a.pop(k, None)
        cases.append((f"missing:{k}", a, False))
        a = dict(base)
        a[k] = None
        cases.append((f"null:{k}", a, False))
    NESTED = {"set_group_material_properties": ("properties", "get_group_material_properties"),
              "set_group_material_locks": ("locks", None), "set_connection_settings": ("settings", "get_connection_settings")}
    if tool in NESTED:
        key = NESTED[tool][0]
        rd = T("get_group_material_properties", group_uuid=CTX["shell"]) if tool.startswith("set_group") else T("get_connection_settings")
        cur = rd.get("properties") or rd.get("parameters") or rd.get("settings") or {}
        if isinstance(cur, dict):
            for pk, pv in list(cur.items())[:80]:
                vals = []
                if isinstance(pv, dict):
                    pv = pv.get("value", pv)
                if isinstance(pv, bool):
                    vals = [("flip", not pv), ("str", "x"), ("num", 5)]
                elif isinstance(pv, (int, float)):
                    vals = ([("whole-float", float(pv))] if isinstance(pv, int) else []) + [("neg", -1), ("big", 1e9), ("nan", NAN), ("negzero", -0.0), ("zero", 0), ("str", "x"), ("bool", True), ("list", [1]), ("same", pv)]
                elif isinstance(pv, str):
                    vals = [("empty", ""), ("junk", "NOT_A_MEMBER"), ("num", 3), ("long", "x" * 70000)]
                for lab, v in vals:
                    a = dict(base)
                    a[key] = {pk: v}
                    cases.append((f"{key}.{pk}:{lab}", a, None))
        for lab, v in (("unknown-key", {"zz_not_a_param": 1}), ("empty", {}), ("list", []), ("str", "x"), ("null", None)):
            a = dict(base)
            a[key] = v
            cases.append((f"{key}:{lab}", a, None))
    a = dict(base)
    a["zz_extra"] = 1
    cases.append(("extra", a, False))
    cases.append(("empty-args", {}, len(req) == 0))
    if TRIM:
        cases = trim_cases(cases, ro)
    base_ok = None
    def remap(v):
        if isinstance(v, str):
            for k2, u in first.items():
                if u and v == u:
                    return CTX[k2]
            return v
        if isinstance(v, list):
            return [remap(x) for x in v]
        return v
    if not ro and not invalid_only and job_pass(tool, {k: remap(v) for k, v in base.items()}, f):
        reset_file()
        yield
        # One hand-back, after the reset, which is what gives the operators
        # a context; a second after the build cost a redraw of the window per
        # rebuild and changed no finding.
        build_fixture()
        PREP.get(tool, lambda: None)()
    cur = None
    for label, args, expect_in in cases:
        args = {k: remap(v) for k, v in args.items()}
        before = cur if cur is not None else snapshot()
        zero_before = zero_directions()
        t0 = time.time()
        try:
            # Through what an MCP call runs in, which also takes back what a
            # refused edit left that no undo step would.
            reply = _UNDO_STEPS.run_recorded(tool, REG[tool]["func"], args)
        except Exception as e:
            reply = {"status": "RAISED", "message": type(e).__name__ + ": " + str(e)}
            record(f, "RAISED", tool, label, args, reply)
        PROF["phase"]["calls"] = PROF["phase"].get("calls", 0.0) + time.time() - t0
        try:
            # What the transport writes (mcp.http_handler._encode_result): a
            # reply holding NaN, infinity or a value JSON has no spelling for
            # reaches the client as an internal error after the call ran.
            json.dumps(reply, indent=2, allow_nan=False)
        except (TypeError, ValueError) as e:
            record(f, "REPLY_NOT_JSON", tool, label, args, {"message": str(e)[:200]})
        if CFG.get("english"):
            bad = _non_english(reply)
            if bad:
                record(f, "NOT_ENGLISH", tool, label, args, reply, bad[:3])
        dt = time.time() - t0
        if dt > SLOW_SECONDS.get(tool, 5.0):
            record(f, "SLOW", tool, f"{label} ({dt:.1f} s)", args, reply, {"secs": dt})
        after = snapshot()
        cur = after
        stats["calls"] += 1
        st = reply.get("status") if isinstance(reply, dict) else None
        changed = changes(before, after)
        if label == "base":
            base_ok = st == "success"
            if not base_ok:
                record(f, "BASE_REFUSED", tool, label, args, reply)
        if st != "success" and expect_in is True and label != "base" and base_ok:
            record(f, "REFUSED_INSIDE", tool, label, args, reply)
        if isinstance(reply, dict):
            for bad in reply_shape_faults(reply):
                record(f, "REPLY_SHAPE", tool, label, args, reply, [bad])
        if _is_frame_arg(label) and tool not in ("capture_viewport_image",):
            text = str(reply.get("message", "")) if isinstance(reply, dict) else ""
            # A window or a run that STARTS at the last frame has no room
            # to end after it, which is a refusal about the pair.
            at_bound = (label.endswith((":max", ":elem-max"))
                        and not label.startswith(("frame_start:", "start_frame:")))
            past_bound = label.endswith((":above-max", ":huge-int", ":elem-above-max"))
            if past_bound and st == "success" and not tool.startswith("remove_"):
                # Removal tools name a key that already exists; every other
                # frame stops at the timeline's last one.
                record(f, "FRAME_PAST_LAST_STORED", tool, label, args, reply)
            if at_bound and st != "success" and base_ok and ("1048574" in text or "timeline" in text):
                record(f, "FRAME_LAST_REFUSED", tool, label + " :: " + text[:120], args, reply)
        if st != "success":
            if changed:
                record(f, "REFUSED_WROTE", tool, label, args, reply, changed)
            twin = whole_twin(label, args) if not changed else None
            if twin is not None and twin != args:
                try:
                    twin_reply = REG[tool]["func"](dict(twin))
                except Exception as e:
                    twin_reply = {"status": "RAISED", "message": type(e).__name__ + ": " + str(e)}
                if isinstance(twin_reply, dict) and twin_reply.get("status") == "success":
                    # The whole number as an integer is taken, as a float it
                    # is refused: the call wrote, so the fixture is rebuilt.
                    record(f, "WHOLE_FLOAT_REFUSED", tool, label, args, reply, [str(reply.get("message", ""))[:120]])
                    reset_file()
                    yield
                    build_fixture()
                    PREP.get(tool, lambda: None)()
                    _FRESH = tool not in PREP
                    cur = None
        else:
            # does an accepted call sit inside the schema?
            outside = []
            for k, v in args.items():
                if k not in props:
                    outside.append(f"{k}: not a property")
                elif not in_schema(v, props[k]):
                    outside.append(f"{k}={str(v)[:40]!r}")
            for k in req:
                if k not in args or args[k] is None:
                    outside.append(f"{k}: required missing")
            if outside and not (label.split(':',1)[-1] in ('enum:lower','enum:space') or label.endswith(('enum:lower','enum:space'))):
                record(f, "ACCEPTED_OUTSIDE", tool, label, args, reply, outside)
            if ro and changed:
                record(f, "READ_CHANGED", tool, label, args, reply, changed)
            if changed:
                stored = sorted(unreadable_names(after) - unreadable_names(before))
                if stored:
                    record(f, "UNREADABLE_NAME_STORED", tool, label, args, reply, stored[:3])
            zero_after = zero_directions()
            if len(zero_after) > len(zero_before):
                record(f, "ZERO_DIRECTION_STORED", tool, label, args, reply,
                       [z for z in zero_after if z not in zero_before][:3])
            if not ro and not changed and label != "base":
                stats["noop"] += 1
                record(f, "OK_NOOP", tool, label, args, reply)
            if not ro and changed:
                # state drifted: rebuild so later cases see the base fixture
                try:
                    reset_file()
                    yield
                    build_fixture()
                    PREP.get(tool, lambda: None)()
                    _FRESH = tool not in PREP
                    cur = None
                except Exception as e:
                    record(f, "FIXTURE_FAIL", tool, label, args, {"message": str(e)})
                    return
    return


def undo_main():
    """Undo, redo and the saved file of every accepted write: each case of
    ``ACCEPT_CASES`` is run through the executor's recorder
    (``mcp.undo_steps.run_recorded``, which pushes the step a tool call leaves)
    on a fixture whose state was pushed first, and then

      undo_<case>     ONE undo brings back the snapshot taken before the call
                      (a tool of a class that leaves no step is exempt: an
                      undo goes to the step before it);
      redo_<case>     one redo brings back the snapshot taken after it;
      persist_<case>  saving the file and loading it again reads back the
                      snapshot taken after the call, so nothing the call wrote
                      lives only in Python.

    The accepted-effects check says the write happened; these say Ctrl+Z takes
    back exactly that write and the file holds all of it."""
    steps = __import__(pkg + ".mcp.undo_steps", fromlist=["run_recorded"])

    def in_window():
        # Read each time: loading a file replaces the windows.
        return bpy.context.temp_override(window=bpy.context.window_manager.windows[0])

    def moved(a, b):
        # The overlay version is bumped by the undo itself, so that the
        # viewport redraws (bl_mcp_undo_restores_exactly A). A cache file a
        # call wrote stays after the undo, which no step can delete; the
        # records naming it are what the snapshot holds
        # (bl_mcp_undo_cache_files), and remove_stale_caches sweeps it.
        return [c for c in changes(a, b, lim=500)
                if not c.startswith("/scenes/Scene/addon/state/overlay_version")
                and not (c.startswith("/files/") and c.endswith(": added"))]

    # What a save and load changes besides the write under test, none of it
    # something an MCP call lost:
    #   - a datablock nothing uses is not saved;
    #   - the fixture's older scene-parameter list (add_dynamic_param writes
    #     it, and opening a file turns it into keys, as the tool's text says),
    #     with the keys and the setting values that follow from them;
    #   - the manifest of the files folder, which counts bytes and times;
    #   - a property written while it carries keys reads the key's value once
    #     the file is loaded (apply_material_preset lists it under
    #     'keyframed'), which these two cases name.
    keyed = {"apply_material_preset": ("/bend",), "set_scene_keyframe": ("/air_density",)}

    def persisted_by_design(change, unused):
        path = change.split(":")[0]
        if path.startswith(("/files/.manifest.json", "/scenes/Scene/addon/state/dyn_params",
                            "/anim/SceneAction", "/data/curves", "/data/actions")):
            return True
        if path.startswith("/anim/") and path[len("/anim/"):] in unused:
            return True
        return any(path.endswith(tail) for tail in keyed.get(current_tool[0], ()))

    current_tool = [None]
    checks = result.setdefault("checks", {})
    n_run = 0
    for case in ACCEPT_CASES:  # noqa: F821
        tool = case["tool"]
        label = case.get("label", tool)
        current_tool[0] = tool
        reset_file()
        yield
        build_fixture()
        yield
        left = lost = None
        try:
            pre = case.get("prep")
            if pre:
                pre()
                yield
            # The first look drains the console queue, which creates its text
            # block; the step is pushed after it so that block is part of it.
            snapshot()
            with in_window():
                bpy.ops.ed.undo_push(message="fixture " + label)
            before = snapshot()
            case.get("before", lambda: None)()
            args = case["args"]()
            reply = steps.run_recorded(tool, REG[tool]["func"], args)
            after = snapshot()
            if not (isinstance(reply, dict) and reply.get("status") == "success"):
                checks["undo_" + label] = {"ok": False, "details": "refused: " + str(reply)[:200]}
                continue
            if steps.operator_pushes_undo(tool):
                with in_window():
                    bpy.ops.ed.undo()
                # What the case names as gone for good: a cache file the call
                # deleted, and the records that named it, which the undo then
                # takes away as the removal did (core.pc2.reconcile_caches_after_step).
                left = [c for c in moved(before, snapshot())
                        if not any(a in c for a in case.get("undo_allow", ()))]
                with in_window():
                    bpy.ops.ed.redo()
                lost = moved(after, snapshot())
            # Blender does not save a datablock nothing uses.
            unused = {c.name for c in list(bpy.data.curves) + list(bpy.data.actions)
                      if c.users == 0}
            path = os.path.join(FUZZDIR + "_saved", label + ".blend")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with in_window():
                bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
                bpy.ops.wm.open_mainfile(filepath=path)
            yield
            kept = [c for c in moved(after, snapshot()) if not persisted_by_design(c, unused)]
        except Exception:
            checks["undo_" + label] = {"ok": False, "details": traceback.format_exc()[-500:]}
            continue
        n_run += 1
        if left is not None:
            checks["undo_" + label] = {"ok": not left, "details": {"left_after_undo": left[:8]}}
            checks["redo_" + label] = {"ok": not lost, "details": {"lost_after_redo": lost[:8]}}
        checks["persist_" + label] = {"ok": not kept, "details": {"changed_by_save_and_load": kept[:8]}}
    checks["undo_ran"] = {"ok": n_run > 0, "details": {"cases": n_run}}


def reply_field_checks(f):
    """The fields tools carry to state what the panel states, read against the
    panel's own answer (REPLY_FIELD):

    * ``capture_available`` of every pin of every group equals the predicate
      the Capture Deformation button is enabled by, with a deforming modifier
      added to one object and a parent to the Hair Curves object, and a pin
      it is false for is refused by capture_pin_deformation for that reason.
    * ``unavailable_reason`` is on no clickable operator and on no operator
      whose poll names none, nothing a read leaves behind on an operator
      class (a ``poll_message_set`` of the recorder), and under a running
      capture it is the very line capture_refusal gives the button.
    * ``frames_arriving`` of get_remote_status and get_fetch_status is what
      the communicator says, with a frame being applied and without.
    """
    pco = __import__(pkg + ".ui.dynamics.pin_capture_ops", fromlist=["x"])
    reg_uuid = __import__(pkg + ".core.uuid_registry", fromlist=["x"])

    def fail(label, detail):
        record(f, "REPLY_FIELD", "reply_fields", label + " :: " + str(detail)[:200], {}, {}, [str(detail)[:300]])

    # capture_available: an Armature modifier on Cloth, a parent for the hair.
    cloth = bpy.data.objects["Cloth"]
    rig = bpy.data.objects.new("FuzzRig", bpy.data.armatures.new("FuzzRig"))
    bpy.context.scene.collection.objects.link(rig)
    mod = cloth.modifiers.new("FuzzArmature", "ARMATURE")
    mod.object = rig
    bpy.data.objects["Hair"].parent = bpy.data.objects["Cloth2"]
    bpy.context.view_layer.update()
    seen = {True: 0, False: 0}
    for gkey in ("shell", "shell2", "solid", "rod", "sand", "pdrd", "rodc", "hair"):
        guuid = CTX.get(gkey)
        group = next((g for g in grp.iterate_object_groups(bpy.context.scene) if g.uuid == guuid), None)
        if group is None:
            continue
        for pin in group.pin_vertex_groups:
            obj_name, vg = grp.decode_vertex_group_identifier(pin.name)
            ident = obj_name + "::" + vg
            try:
                pin_obj = reg_uuid.resolve_pin(pin)
            except ValueError:
                pin_obj = None
            want = group.object_type != "PDRD" and pco.pin_object_supports_capture(pin_obj)
            reply = T("get_pin_deformation_status", group_uuid=guuid, vertex_group_identifier=ident)
            got = reply.get("capture_available")
            if got is not want:
                fail("capture_available " + ident, f"tool {got!r}, the button's predicate {want!r}")
            seen[bool(want)] += 1
            if not want and group.object_type != "STATIC":
                before = snapshot()
                refused = REG["capture_pin_deformation"]["func"](
                    {"group_uuid": guuid, "vertex_group_identifier": ident})
                text = str(refused.get("message", ""))
                if refused.get("status") != "error" or pco._capture_job.get("active"):
                    fail("capture refused " + ident, refused)
                elif changes(before, snapshot()):
                    fail("capture refusal wrote " + ident, changes(before, snapshot()))
    if not seen[True] or not seen[False]:
        fail("capture_available coverage", seen)

    # unavailable_reason.
    def operators():
        return T("get_ui_element_status", element_type="operator").get("elements", {}).get("operators", [])

    names = {o["bl_idname"]: o for o in operators()}
    for idname, o in names.items():
        if o.get("clickable") and "unavailable_reason" in o:
            fail("reason on clickable " + idname, o)
    stale = []
    for sub in (bpy.types.Operator.__subclasses__()):
        if "poll_message_set" in sub.__dict__:
            stale.append(sub.__name__)
    if stale:
        fail("recorder left on operator classes", stale[:5])
    sdo = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["x"])
    _bko._bake_job.__setitem__("active", True)
    try:
        # A tool call speaks English whatever language Blender runs in.
        with __import__(pkg + ".i18n.text", fromlist=["x"]).english_mode():
            want = sdo.capture_refusal("PIN")
        held = {o["bl_idname"]: o for o in operators()}.get("object.capture_pin_deformation", {})
        if not want or held.get("clickable") or held.get("unavailable_reason") != want:
            fail("reason under a bake", {"capture_refusal": want, "operator": held})
    finally:
        _bko._bake_job.__setitem__("active", False)
    stale = [sub.__name__ for sub in bpy.types.Operator.__subclasses__() if "poll_message_set" in sub.__dict__]
    if stale:
        fail("recorder left under a bake", stale[:5])

    # frames_arriving.
    for on in (False, True, False):
        _com.set_applying(on)
        try:
            for tool in ("get_remote_status", "get_fetch_status"):
                # get_remote_status answers only on a connection.
                rep = REG[tool]["func"]({})
                if rep.get("status") != "success":
                    continue
                got = rep.get("frames_arriving")
                if got is not (bool(_com.frames_arriving())) or got is not on:
                    fail(f"frames_arriving {tool} applying={on}", str(got) + " " + str(rep)[:150])
        finally:
            _com.set_applying(False)

    # Fields a read answers with that its description names, so a client
    # that reads the description finds what the reply holds.
    named_fields = {
        "get_fetch_status": ("export_ready", "export_blocked_reason"),
        "get_force_field_settings": ("check_running",),
        "list_solver_gpus": ("probed", "probe_error", "selected_index", "selected_uuid", "selected_name"),
        "get_latest_error": ("local_error", "remote_error", "has_errors"),
        "get_connection_info": ("project_info", "connected_project_name"),
        "list_profiles": ("absolute_path", "bound_path", "selected_entry", "non_entry_keys"),
    }
    for tool, keys in named_fields.items():
        rep = REG[tool]["func"](base_args(tool))
        text = TOOLS[tool]["description"]
        for key in keys:
            if rep.get("status") != "success":
                fail("named field " + tool, rep)
                break
            held = key in rep or any(key in v for v in rep.values() if isinstance(v, dict))
            if not held:
                fail(f"named field {tool}.{key}", "the reply holds no such field")
            if key not in text:
                fail(f"named field {tool}.{key}", "the description does not name it")


def accept_main():
    """Accepted-call correctness: each case calls one write tool with valid
    arguments on a fresh fixture, then (a) reads the intended change back from
    bpy data through the case's own check, and (b) diffs the full snapshot to
    prove nothing else changed (every changed path must match the case's allow
    list). ``ACCEPT_CASES`` is defined by the caller."""
    n_ok = 0
    for case in ACCEPT_CASES:  # noqa: F821
        tool = case["tool"]
        label = case.get("label", tool)
        reset_file()
        yield
        build_fixture()
        yield
        before = mem = None
        try:
            pre = case.get("prep")
            if pre:
                pre()
                yield
            before = snapshot()
            mem = case.get("before", lambda: None)()
            args = case["args"]()
            reply = REG[tool]["func"](args)
        except Exception as e:
            reply = {"status": "RAISED", "message": traceback.format_exc()[-600:]}
        after = snapshot()
        changed = changes(before if before is not None else after, after, lim=500)
        extra = [c for c in changed if not any(a in c.split(":")[0] for a in case.get("allow", []))]
        ok_reply = isinstance(reply, dict) and reply.get("status") == "success"
        try:
            eff = case["check"](mem) if ok_reply else "reply: " + str(reply)[:300]
        except Exception as e:
            eff = "check raised " + traceback.format_exc()[-400:]
        eff_ok = eff is True
        record(None if OUT is None else _OUTF[0], "ACCEPT_EFFECT_WRONG", tool, label, {}, reply, [str(eff)[:400]]) if not eff_ok else None
        if OUT and _OUTF[0] is not None:
            _OUTF[0].write(json.dumps({"kind": "ACCEPT_DIFF", "tool": tool, "label": label, "changed": changed}) + "\n")
        if extra:
            record(None if OUT is None else _OUTF[0], "ACCEPT_EXTRA_CHANGE", tool, label, {}, reply, extra[:12])
        result.setdefault("checks", {})["accept_effect_" + label] = {"ok": eff_ok, "details": str(eff)[:300]}
        result["checks"]["accept_only_intended_" + label] = {"ok": not extra, "details": extra[:8]}
        # The hints the tool is served with are shown here, never assumed.
        hints = TOOLS[tool].get("annotations", {}) if tool in TOOLS else {}
        if hints and ok_reply and before is not None:
            if hints.get("readOnlyHint"):
                result["checks"]["hint_read_only_" + label] = {"ok": not changed, "details": changed[:8]}
            if hints.get("destructiveHint") is False:
                # Only additions: no entry the call found is removed or rewritten.
                rewrote = rewrites(before, after, lim=200)
                result["checks"]["hint_additive_" + label] = {"ok": not rewrote, "details": rewrote[:8]}
            if hints.get("idempotentHint") and not hints.get("readOnlyHint"):
                try:
                    REG[tool]["func"](case["args"]())
                except Exception as e:
                    pass
                again = [c for c in changes(after, snapshot(), lim=500)
                         if not any(a in c.split(":")[0] for a in ("/overlay_version", "/color["))]
                result["checks"]["hint_idempotent_" + label] = {"ok": not again, "details": again[:8]}
        n_ok += 1
    # Every proven hint has a case that shows it, and is served as listed.
    covered = {c["tool"] for c in ACCEPT_CASES}  # noqa: F821
    unshown = sorted(t for t in dec.PROVEN_ANNOTATIONS if t not in covered)
    unserved = sorted(t for t, h in dec.PROVEN_ANNOTATIONS.items()
                      if t in TOOLS and TOOLS[t].get("annotations") != h)
    result["checks"]["hints_have_cases"] = {"ok": not unshown and not unserved and bool(dec.PROVEN_ANNOTATIONS),
                                            "details": {"no_case": unshown, "not_served": unserved}}
    result["checks"]["accept_ran"] = {"ok": n_ok > 0, "details": {"cases": n_ok}}


_OUTF = [None]

# Where the sweep's time goes, by phase and by tool, in the result as
# ``fuzz_profile``: a slow check is a defect, and this says which part.
PROF = {"phase": {}, "tool": {}, "count": {}}


def _timed(name, fn):
    def timed(*a, **kw):
        t0 = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            PROF["phase"][name] = PROF["phase"].get(name, 0.0) + time.perf_counter() - t0
            PROF["count"][name] = PROF["count"].get(name, 0) + 1
    return timed


for _name in ("reset_file", "build_fixture", "snapshot", "zero_directions", "job_pass", "changes"):
    globals()[_name] = _timed(_name, globals()[_name])


def main():
    global _FRESH
    if "ACCEPT_CASES" in globals() and CFG.get("undo"):
        yield from undo_main()
        return
    if "ACCEPT_CASES" in globals():
        import contextlib as _cl
        if OUT:
            os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with (open(OUT, "w") if OUT else _cl.nullcontext()) as f:
            _OUTF[0] = f
            yield from accept_main()
        return
    names = CFG.get("tools") or list(TOOLS)
    stats = {"calls": 0, "noop": 0, "skipped": []}
    import contextlib
    if OUT:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if CFG.get("language"):
        view = bpy.context.preferences.view
        view.language = CFG["language"]
        view.use_translate_interface = True
        view.use_translate_tooltips = True
        view.use_translate_reports = True
    with (open(OUT, "w") if OUT else contextlib.nullcontext()) as f:
        if "NAMED" in globals():
            yield from NAMED()
        reset_file()
        yield
        build_fixture()
        yield
        _FRESH = True
        if CFG.get("reply_fields", TRIM):
            reply_field_checks(f)
            reset_file()
            yield
            build_fixture()
            yield
        for x in FIXFAIL:
            record(f, "FIXTURE_CALL_FAILED", x[0], "", x[1], x[2])
        t_sweep = time.perf_counter()
        for n in names:
            t0 = time.perf_counter()
            try:
                yield from run_tool(n, f, stats)
            except Exception as e:
                record(f, "FUZZ_ERROR", n, "", {}, {"message": traceback.format_exc()[-800:]})
            PROF["tool"][n] = round(time.perf_counter() - t0, 3)
        PROF["phase"]["sweep_wall"] = time.perf_counter() - t_sweep
    stats["findings"] = len(FINDINGS)
    result["fuzz_stats"] = {k: (v if k != "skipped" else len(v)) for k, v in stats.items()}
    result["fuzz_findings"] = FINDINGS
    result["fuzz_profile"] = {
        "phase": {k: round(v, 2) for k, v in PROF["phase"].items()},
        "count": dict(PROF["count"]),
        # Two sweeps with the same digest found the same (kind, tool, case).
        "findings": {k: sum(1 for x in FINDINGS if x[0] == k) for k in sorted({x[0] for x in FINDINGS})},
        "findings_digest": hashlib.md5(json.dumps(sorted(FINDINGS)).encode()).hexdigest(),
        "slowest_tools": sorted(PROF["tool"].items(), key=lambda kv: -kv[1])[:25],
    }
    result.setdefault("checks", {})
    for kind in ("REFUSED_WROTE", "READ_CHANGED", "RAISED", "FUZZ_ERROR", "FIXTURE_FAIL", "SLOW",
                 "NOT_ENGLISH", "ZERO_DIRECTION_STORED", "JOB_REFUSAL_UNSTATED",
                 "UNREADABLE_NAME_STORED", "REPLY_NOT_JSON", "WHOLE_FLOAT_REFUSED",
                 "FRAME_PAST_LAST_STORED", "FRAME_LAST_REFUSED", "REPLY_SHAPE", "REPLY_FIELD"):
        hits = [f"{t}:{lab}" for k, t, lab in FINDINGS if k == kind]
        result["checks"]["fuzz_no_" + kind.lower()] = {"ok": not hits, "details": {"hits": hits[:20], "n": len(hits)}}
    result["checks"]["fuzz_ran"] = {"ok": stats["calls"] > 0, "details": result["fuzz_stats"]}


if bpy.app.background:
    # No event loop to hand the context back to, and no window to lose.
    for _step in main():
        pass
else:
    _GEN = main()

    _HANDED = [None]

    def DEFERRED():
        # The time the event loop held between two steps, past the timer's
        # own interval.
        if _HANDED[0] is not None:
            PROF["phase"]["event_loop"] = (PROF["phase"].get("event_loop", 0.0)
                                           + time.perf_counter() - _HANDED[0] - 0.02)
            PROF["count"]["event_loop"] = PROF["count"].get("event_loop", 0) + 1
        try:
            next(_GEN)
            _HANDED[0] = time.perf_counter()
        except StopIteration:
            shutil.rmtree(FUZZDIR, ignore_errors=True)
            return None
        return 0.02

'''
