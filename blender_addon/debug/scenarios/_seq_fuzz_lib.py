# File: scenarios/_seq_fuzz_lib.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Driver source (exec'd inside Blender, with ``pkg`` and ``result``) of the
# MCP SEQUENCE fuzzer: stateful, model-based, seeded.
#
# ``_fuzz_lib`` fuzzes one call at a time against a fixed fixture. This one
# draws seeded random SEQUENCES (20 to 200 steps) from the whole tool surface
# of tools/list and interleaves them with what a user does around the tools:
# undo and redo, a switch between two scenes, saving and reloading the file,
# disabling and enabling the add-on, stopping and starting the MCP server,
# entering and leaving Edit Mode, and edits made straight through bpy behind
# the tools' backs (deleting, renaming, duplicating, re-parenting an object,
# adding and removing vertex groups, deleting a vertex, ...). Arguments come
# from each tool's schema, from values harvested from earlier replies (real
# uuids, object names, vertex group identifiers, indices, frames), from earlier
# accepted calls with one field changed, and, now and then, from a list of odd
# values.
#
# After EVERY step the invariants of ``check_step`` hold:
#   BAD_REPLY / RAISED / LEAK   a reply is a status dict, no handler raised,
#                               no message carries a Python traceback or
#                               "Internal error"
#   REPLY_NOT_JSON              the transport can write the reply
#   REFUSED_WROTE               an error reply changed nothing (the fuzzer's
#                               whole-state snapshot is equal before and after)
#   READ_CHANGED                a readOnlyHint tool changed nothing
#   UNREADABLE_NAME_STORED / ZERO_DIRECTION_STORED   as _fuzz_lib
#   READS_INCONSISTENT          get_scene_info, get_active_groups, get_group,
#                               get_group_objects and list_vertex_groups agree
#                               with bpy and with each other, and every uuid a
#                               read returns resolves
#   ACCEPTED_NOT_VISIBLE        an accepted write is read back by its matching
#                               get_ tool
#   ENCODER_*                   the pre-transfer checks and the encoder either
#                               accept or refuse by a documented refusal, never
#                               raise anything else, write nothing, and refuse
#                               what the zero-direction audit finds
#   UNDO_LEFT / REDO_LOST       Ctrl+Z after an accepted call gives back the
#                               state before it and Ctrl+Shift+Z the state after
#   RELOAD_CHANGED_READS        save + load, and disable + enable of the add-on,
#                               leave every read-only tool's answer as it was
#   FILE_*, UUID_COLLISION      the file-level steps (Save As to a new folder,
#                               Save Copy, Revert, File New then open again,
#                               Recover Auto Save, Append, Link, Scene > Copy):
#                               a save leaves every read and carries the
#                               caches, a revert gives back the saved reads,
#                               no two writable objects share an identifier
#                               and every group keeps the objects it held;
#                               UNDO_LEFT / REDO_LOST also judge a chain of
#                               several accepted calls, with a scene switch
#   HTTP_*                      a call over HTTP gets 200 or a protocol error
#                               (never a 5xx), a stopped server refuses the
#                               connection, and a call queued when the server
#                               stops gets one protocol error and never ran
# A violation is shrunk (delta debugging) to a minimal step list, which is
# written to the findings file and named in the check; every failing seed is
# kept there.
#
# The caller prepends FUZZ_CFG (with a "seq" dict: seeds, min/max steps, out,
# http, shrink) and, with "http", MCP_LIB; FUZZ_LIB follows this source.

SEQ_LIB = r'''

import importlib, random, re, itertools, threading, socket, copy

SEQ = {}
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
LEAK_RE = re.compile(r"Traceback|Internal error|has no attribute|NoneType|KeyError|IndexError|AttributeError|"
                     r"TypeError|StructRNA|ReferenceError|not subscriptable|unhashable|object is not|"
                     r"RAISED|ZeroDivisionError|UnboundLocalError|NameError|AssertionError|OverflowError")
SEQ_SKIP = set()
# The tools that start a job running on its own timer between steps.
JOB_TOOLS = {"bake_all_animation", "bake_all_single_frame", "bake_group_animation", "bake_group_single_frame",
             "capture_pin_deformation", "capture_static_deformation", "resolve_intersections",
             "resolve_all_intersections", "recapture_all_deformations"}
# What reads the volatile fields of (reads_main's list).
READ_VOLATILE = {"get_modal_job_status", "get_console_lines",
                 # By design: the last Resolve Intersections reports are not
                 # kept in the file ("opening a file drops both", the tool's
                 # description), and a disabled add-on forgets them too.
                 "get_resolve_intersections_report",
                 # Likewise held in memory only (the panel's scan reports),
                 # so an add-on cycle starts without them.
                 "get_mesh_scan_reports"}
ODD = [None, "", " ", "x" * 200, -1, 0, 2 ** 31, 2 ** 63, 1e30, -1e30, 0.5, True, False, [], {}, [0], [[]],
       "‮", "Bad\nName", "../x", -0.0, "NOT_A_MEMBER", [None], {"a": 1}, 1e-30]
ODD_NONJSON = [float("nan"), float("inf")]

RNG = random.Random(0)
ALIAS = {}
REV = {}
CORPUS = []          # (tool, recorded args) of accepted calls, across sequences
ACC = {}             # tool -> accepted count, across sequences
SEQSTAT = {"sequences": 0, "steps": 0, "tool_calls": 0, "accepted": 0, "refused": 0, "http_calls": 0,
           "undo_checks": 0, "reload_checks": 0, "encoder_checks": 0, "read_checks": 0,
           "kinds": {}, "tools_accepted": {}, "tools_refused": {}, "violations": 0, "replays": 0}
SEQFIND = []
_UCOUNT = itertools.count(1)
STALE = {"groups": [], "objects": []}
SERVER = {"on": False, "port": None, "mod": None}


class Violation(Exception):
    def __init__(self, kind, detail):
        Exception.__init__(self, kind + ": " + str(detail)[:600])
        self.kind = kind
        self.detail = str(detail)[:1700]


def refresh_modules():
    """After the add-on was disabled and enabled, every module reference this
    source holds names the old one."""
    global REG, TOOLS, dec, sm, grp, _pairs, _UNDO_STEPS, _NAMES_MOD, _NAME_RULE, _com
    dec = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    sm = __import__(pkg + ".mcp.tool_schemas", fromlist=["get_tools_list"])
    grp = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    _pairs = __import__(pkg + ".core.direction_pairs", fromlist=["scene_refusals"])
    _UNDO_STEPS = __import__(pkg + ".mcp.undo_steps", fromlist=["x"])
    _NAMES_MOD = __import__(pkg + ".core.display_names", fromlist=["x"])
    _NAME_RULE = _NAMES_MOD.name_text_refusal
    _com = __import__(pkg + ".core.client", fromlist=["x"]).communicator
    REG = dec.get_handler_registry()
    TOOLS = {t["name"]: t for t in sm.get_tools_list()}


def jsonable(v):
    return json.loads(json.dumps(v, default=lambda o: repr(o)[:80], allow_nan=False)) if _all_numbers_finite(v) else v


def _all_numbers_finite(v):
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, (list, tuple)):
        return all(_all_numbers_finite(x) for x in v)
    if isinstance(v, dict):
        return all(_all_numbers_finite(x) for x in v.values())
    return True


# ------------------------------------------------------------ aliases
def alias_all():
    for k, u in CTX.items():
        if isinstance(u, str) and u:
            ALIAS["@" + k] = u
            REV[u] = "@" + k


def note_uuid(u):
    if u not in REV:
        a = "@U%d" % next(_UCOUNT)
        REV[u] = a
        ALIAS[a] = u


def harvest(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, str) and UUID_RE.match(v):
                note_uuid(v)
            elif isinstance(v, str) and k in ("vertex_group_identifier", "identifier") and "::" in v:
                POOLS["vgid"].add(v)
            else:
                harvest(v)
    elif isinstance(node, list):
        for x in node[:60]:
            harvest(x)


POOLS = {"vgid": set()}


def to_record(v):
    if isinstance(v, str):
        return REV.get(v, v)
    if isinstance(v, list):
        return [to_record(x) for x in v]
    if isinstance(v, dict):
        return {k: to_record(x) for k, x in v.items()}
    return v


def from_record(v):
    if isinstance(v, str):
        if v.startswith("@") and (v[1:2] == "U" or v in ALIAS):
            return ALIAS.get(v, "00000000-0000-4000-8000-%012d" % (abs(hash(v)) % 10 ** 12))
        return v
    if isinstance(v, list):
        return [from_record(x) for x in v]
    if isinstance(v, dict):
        return {k: from_record(x) for k, x in v.items()}
    return v


# ------------------------------------------------------------ argument generation
_NO = object()


def live_objs():
    return [o.name for o in bpy.data.objects]


def scene_groups():
    out = []
    for sc in bpy.data.scenes:
        try:
            out += [g.uuid for g in grp.iterate_active_object_groups(sc) if g.uuid]
        except Exception:
            pass
    return out


def harvested(key, sch):
    r = RNG
    t = sch.get("type")
    if key == "group_uuid" or key.endswith("_uuid"):
        live = scene_groups()
        if live and r.random() < 0.88:
            return r.choice(live)
        return r.choice(STALE["groups"] + ["", "00000000-0000-4000-8000-000000000000"])
    if t == "string" and key in ("object_name", "object_a", "object_b", "reference_object_name", "source",
                                 "target_object", "object"):
        pool = live_objs()
        if pool and r.random() < 0.88:
            return r.choice(pool)
        return r.choice(STALE["objects"] + ["Nope", FRESH_NAME])
    if key == "object_names":
        pool = live_objs()
        return [r.choice(pool) for _ in range(r.randint(1, 3))] if pool and r.random() < 0.9 else ["Nope"]
    if key in ("vertex_group_identifier", "identifier"):
        ids = set(POOLS["vgid"])
        for o in bpy.data.objects:
            for vg in o.vertex_groups:
                ids.add(o.name + "::" + vg.name)
        ids.add("Hair::Roots")
        ids = sorted(ids)
        return r.choice(ids) if ids and r.random() < 0.9 else "Nope::pin"
    if t == "string" and key in ("name", "new_name", "vertex_group_name"):
        pool = live_objs() + [g.name for sc in bpy.data.scenes for g in grp.iterate_active_object_groups(sc)]
        for o in bpy.data.objects:
            pool += [vg.name for vg in o.vertex_groups]
        return r.choice(pool + ["N%d" % r.randint(0, 5)] * 3) if r.random() < 0.8 else "Q%d" % r.randint(0, 99)
    if t == "integer" and key in ("index", "new_index"):
        v = r.randint(0, 3)
        return _into_schema_range(v, sch)
    if t == "integer" and "frame" in key:
        return _into_schema_range(r.choice([1, 2, 3, 5, 8, 12, 20, 60, bpy.context.scene.frame_end, r.randint(1, 40)]), sch)
    if key == "indices" and t == "array":
        n = r.randint(1, 6)
        return sorted(r.sample(range(25), n)) if r.random() < 0.9 else [r.randint(0, 40) for _ in range(n)]
    if t == "string" and (key.endswith("path") or key.endswith("_file") or key == "path"):
        return os.path.join(FUZZDIR, "f%d.json" % r.randint(0, 3))
    return _NO


def _into_schema_range(v, sch):
    lo, hi = sch.get("minimum"), sch.get("maximum")
    if lo is not None and v < lo:
        v = lo
    if hi is not None and v > hi:
        v = hi
    return v


def gen(sch, key, depth=0, tool=None):
    r = RNG
    if depth > 3 or not isinstance(sch, dict):
        return None
    if r.random() < 0.04:
        return r.choice(ODD + (ODD_NONJSON if not SERVER["on"] else []))
    h = harvested(key, sch)
    if h is not _NO and r.random() < 0.9:
        return h
    if "enum" in sch and sch["enum"]:
        return r.choice(sch["enum"])
    if "anyOf" in sch:
        return gen(r.choice(sch["anyOf"]), key, depth, tool)
    t = sch.get("type")
    if isinstance(t, list):
        t = r.choice([x for x in t if x != "null"] or t)
    if t == "boolean":
        return r.random() < 0.5
    if t == "integer":
        lo = int(sch.get("minimum", 0))
        hi = int(sch.get("maximum", lo + 40))
        if hi - lo > 10 ** 6:
            return r.choice([lo, hi, lo + 1, hi - 1, lo + r.randint(0, 100)])
        return r.choice([lo, hi, min(hi, lo + 1), max(lo, hi - 1), r.randint(lo, min(hi, lo + 30))])
    if t == "number":
        lo = float(sch.get("minimum", -2.0))
        hi = float(sch.get("maximum", 2.0))
        if hi - lo > 1e5:
            return r.choice([lo, hi, 0.0 if lo <= 0 <= hi else lo, round(lo + 1.0, 3)])
        return r.choice([lo, hi, round(lo + (hi - lo) * r.random(), 4), round(lo + (hi - lo) * r.random(), 2)])
    if t == "string":
        return r.choice(["a", "b", "Fresh", "x_y", "Cloth", "S1", "N0", "NOT_A_MEMBER"])
    if t == "array":
        items = sch.get("items", {})
        lo = int(sch.get("minItems", 0))
        hi = int(sch.get("maxItems", 4))
        n = r.randint(lo, max(lo, min(hi, 4)))
        return [gen(items, key, depth + 1, tool) for _ in range(n)]
    if t == "object":
        props = sch.get("properties") or {}
        if not props:
            return nested_value(tool, key)
        req = sch.get("required", [])
        return {k: gen(p, k, depth + 1, tool) for k, p in props.items() if k in req or r.random() < 0.4}
    return None


def nested_value(tool, key):
    """A property dict for a tool whose argument is an open mapping: one to
    three of the properties the matching get_ tool reports, each changed."""
    r = RNG
    getter = "get_" + tool[4:] if tool and tool.startswith("set_") else None
    if getter not in REG:
        return {}
    try:
        args = {}
        gp = TOOLS[getter]["inputSchema"].get("properties", {})
        if "group_uuid" in gp:
            live = scene_groups()
            if not live:
                return {}
            args["group_uuid"] = r.choice(live)
        rd = REG[getter]["func"](args)
    except Exception:
        return {}
    cur = None
    for k in ("properties", "parameters", "settings", "locks"):
        if isinstance(rd.get(k), dict):
            cur = rd[k]
            break
    if cur is None:
        cur = {k: v for k, v in rd.items() if k != "status"}
    out = {}
    for pk in r.sample(sorted(cur), min(len(cur), r.randint(1, 3))) if cur else []:
        pv = cur[pk]
        if isinstance(pv, dict):
            pv = pv.get("value", pv)
        if isinstance(pv, bool):
            out[pk] = not pv
        elif isinstance(pv, int):
            out[pk] = r.choice([pv + 1, max(0, pv - 1), 0, 1, 5, -1, 10 ** 6])
        elif isinstance(pv, float):
            out[pk] = r.choice([pv * 2, pv / 2 if pv else 0.5, 0.0, 1.0, -1.0, 1e9, 0.3])
        elif isinstance(pv, str):
            out[pk] = r.choice(["", "x", pv, "NOT_A_MEMBER"])
        elif isinstance(pv, list):
            out[pk] = r.choice([pv, [], [1.0, 0.0, 0.0], [0, 0, 0]])
        else:
            out[pk] = pv
    return out


def _swap_type(v):
    """The same value in the wrong JSON type (schema validation is off on the
    direct path, so the handler's own checks answer)."""
    r = RNG
    if isinstance(v, bool):
        return r.choice([1, 0, "true", None, [v]])
    if isinstance(v, int):
        return r.choice([float(v) + 0.5, str(v), [v], {"v": v}, None, True])
    if isinstance(v, float):
        return r.choice([str(v), [v], None, int(v) if abs(v) < 1e9 else 0, {"v": v}])
    if isinstance(v, str):
        return r.choice([[v], {"s": v}, 7, None, v + "\x00", v.upper(), " " + v + " "])
    if isinstance(v, list):
        return r.choice([{}, "x", None, v + [None], v[:-1], [v], [str(x) for x in v], v * 40])
    if isinstance(v, dict):
        return r.choice([[], "x", None, dict(v, extra=1), {k: _swap_type(x) for k, x in v.items()}])
    return r.choice(ODD)


ODDFLAG = [False]


def tool_args(tool):
    a = _tool_args(tool)
    ODDFLAG[0] = False
    if a and RNG.random() < 0.10 * SEQ.get("odd_rate", 1.0):
        ODDFLAG[0] = True
        k = RNG.choice(sorted(a))
        a[k] = _swap_type(a[k]) if RNG.random() < 0.7 else RNG.choice(ODD)
        if isinstance(a[k], (list, dict)):
            a[k] = copy.deepcopy(a[k])  # ODD's own lists are shared
        if isinstance(a[k], list) and RNG.random() < 0.3 and a[k]:
            a[k][RNG.randrange(len(a[k]))] = _swap_type(copy.deepcopy(a[k][0]))
    # The console is appended to this file, which makes a profile or any
    # other JSON file there unreadable, as the panel's Console Log Export
    # field would: by design, so the fuzzer does not aim it at one.
    p = a.get("log_file_path") if tool == "set_console_log_path" else None
    if isinstance(p, str) and os.path.isfile(p) and not p.endswith(".log"):
        a["log_file_path"] = os.path.join(FUZZDIR, "console.log")
    return a


def _tool_args(tool):
    sch = TOOLS[tool]["inputSchema"]
    props = sch.get("properties", {})
    req = sch.get("required", [])
    r = RNG
    # an earlier accepted call of the tool, with a field or two changed
    if CORPUS and r.random() < 0.6:
        same = [c for c in CORPUS if c[0] == tool]
        if same:
            _t, rec = r.choice(same)
            a = dict(from_record(rec))
            if r.random() < 0.7 and props:
                for _ in range(r.randint(1, 2)):
                    k = r.choice(sorted(props))
                    a[k] = gen(props[k], k, 0, tool)
            return a
    a = {}
    for k, p in props.items():
        if k in req and r.random() < 0.97 or k not in req and r.random() < 0.35:
            a[k] = gen(p, k, 0, tool)
    return a


def pick_tool():
    r = RNG
    names = [n for n in TOOLS if n not in SEQ_SKIP]
    ro = lambda n: TOOLS[n].get("annotations", {}).get("readOnlyHint", False)
    # Rare successes first: a tool accepted seldom is drawn more; the reads
    # are cheap and drawn less, so the writes shape the state.
    w = [(0.35 if ro(n) else 1.0) * (1.0 + 4.0 / (1.0 + ACC.get(n, 0))) for n in names]
    return r.choices(names, weights=w, k=1)[0]


# ------------------------------------------------------------ direct edits
def _in_layer(o):
    """Whether this very object is in the view layer (a linked copy of the same
    name is another object)."""
    return bpy.context.view_layer.objects.get(o.name) is o


def _o(name):
    return bpy.data.objects.get(name) if isinstance(name, str) else None


def _in_object_mode(o=None):
    # The object's own mode too: one in another scene can be in Edit Mode.
    return bpy.context.mode == "OBJECT" and (o is None or o.mode == "OBJECT")


def d_del_object(s):
    o = _o(s["name"])
    if o is None or not _in_object_mode(o):
        return
    STALE["objects"].append(o.name)
    bpy.data.objects.remove(o, do_unlink=True)


def d_unlink_object(s):
    o = _o(s["name"])
    # An object in no collection is not saved: only unlink one that stays in another.
    if o is None or not _in_object_mode(o) or len(o.users_collection) < 2:
        return
    o.users_collection[0].objects.unlink(o)


def d_rename_object(s):
    o = _o(s["name"])
    # Blender 5.2 segfaults (BKE_idtype_index_to_idfilter, or a null read in
    # the edit-mode undo) on an undo after an object is renamed while any
    # object is in Edit Mode; plain bpy does it with no add-on code (a plane,
    # Edit Mode, two undo pushes, a rename, ed.undo), so no add-on code can
    # change it. The rename waits for Object Mode.
    if o is not None and all(x.mode == "OBJECT" for x in bpy.data.objects):
        STALE["objects"].append(o.name)
        o.name = s["new"]


def d_dup_object(s):
    o = _o(s["name"])
    if o is None or not _in_object_mode(o):
        return
    c = o.copy()
    if o.data is not None and s.get("data", True):
        c.data = o.data.copy()
    c.name = s["new"]
    bpy.context.scene.collection.objects.link(c)


def d_move_object(s):
    o = _o(s["name"])
    if o is None or (o.animation_data is not None and o.animation_data.action is not None):
        return  # a keyed object is put back by the next frame change: the keys own its place
    o.location = s["loc"]
    o.scale = s["scale"]


def _mesh_animated(o):
    """Pin keyframes animate vertices[i].co, which an edit then loses."""
    return o.data.animation_data is not None and o.data.animation_data.action is not None


def d_del_vertex(s):
    o = _o(s["name"])
    # A mesh with shape keys takes its positions back from the basis key on
    # a load, which a bmesh write does not update: not an edit Blender makes.
    if (o is None or o.type != "MESH" or not _in_object_mode(o) or len(o.data.vertices) < 2
            or o.data.shape_keys is not None or _mesh_animated(o)):
        return
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.verts.ensure_lookup_table()
    bm.verts.remove(bm.verts[s["index"] % len(bm.verts)])
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()


def d_vgroup_new(s):
    o = _o(s["name"])
    if o is not None and o.type == "MESH" and _in_object_mode(o):
        vg = o.vertex_groups.new(name=s["vg"])
        if s.get("indices"):
            n = len(o.data.vertices)
            vg.add([i for i in s["indices"] if i < n], s.get("weight", 1.0), "REPLACE")


def d_vgroup_remove(s):
    o = _o(s["name"])
    if o is not None and o.vertex_groups and _in_object_mode(o):
        vg = o.vertex_groups[s["index"] % len(o.vertex_groups)]
        o.vertex_groups.remove(vg)


def d_vgroup_rename(s):
    o = _o(s["name"])
    if o is not None and o.vertex_groups and _in_object_mode(o):
        o.vertex_groups[s["index"] % len(o.vertex_groups)].name = s["vg"]


def d_modifier(s):
    o = _o(s["name"])
    if o is None or o.type not in ("MESH", "CURVE") or not _in_object_mode(o):
        return
    if s["add"] or not o.modifiers:
        o.modifiers.new(name="m" + str(s["index"]), type=s["type"])
    else:
        o.modifiers.remove(o.modifiers[s["index"] % len(o.modifiers)])


def d_parent(s):
    o, p = _o(s["name"]), _o(s["parent"])
    if o is not None and o is not p and _in_object_mode(o):
        if p is not None and p.parent is o:
            return
        o.parent = p


def d_hide(s):
    o = _o(s["name"])
    if o is None or not _in_object_mode(o):
        return
    if s["what"] == "viewport":
        o.hide_viewport = s["on"]
    elif s["what"] == "select":
        o.hide_select = s["on"]
    elif _in_layer(o):
        o.hide_set(s["on"])


def d_frame(s):
    sc = bpy.context.scene
    if s["what"] == "current":
        sc.frame_current = s["value"]
    elif s["what"] == "end":
        sc.frame_end = max(s["value"], sc.frame_start)
    elif s["what"] == "start":
        sc.frame_start = min(s["value"], sc.frame_end)
    else:
        sc.render.fps = s["value"]


def d_unit(s):
    bpy.context.scene.unit_settings.scale_length = s["value"]


def d_new_scene(s):
    if len(bpy.data.scenes) < 4:
        bpy.data.scenes.new(s["new"])


def d_del_scene(s):
    sc = bpy.data.scenes.get(s["name"])
    # Only a scene that holds nothing the reads name: an object only a deleted
    # scene held is not saved, so a reload would not bring it back.
    if sc is not None and sc is not bpy.context.scene and len(bpy.data.scenes) > 1 and not sc.objects:
        bpy.data.scenes.remove(sc)


def d_link_to_scene(s):
    o, sc = _o(s["name"]), bpy.data.scenes.get(s["scene"])
    if o is not None and sc is not None and o.name not in sc.collection.objects and _in_object_mode(o):
        sc.collection.objects.link(o)


def d_collection(s):
    o = _o(s["name"])
    if o is None or not _in_object_mode(o):
        return
    sc = bpy.context.scene
    c = bpy.data.collections.get(s["cname"])
    if c is None:
        c = bpy.data.collections.new(s["cname"])
        sc.collection.children.link(c)
    if s["what"] == "move":
        for u in list(o.users_collection):
            u.objects.unlink(o)
        c.objects.link(o)
    else:
        lc = bpy.context.view_layer.layer_collection.children.get(c.name)
        if lc is not None:
            lc.exclude = s["on"]


def d_purge(s):
    with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
        bpy.ops.outliner.orphans_purge(do_recursive=True)


def d_select(s):
    o = _o(s["name"])
    if o is None or not _in_object_mode(o):
        return
    vl = bpy.context.view_layer
    if _in_layer(o):
        for x in bpy.context.scene.objects:
            # A just-linked object joins the view layer when Blender next syncs it.
            if x.name in vl.objects:
                x.select_set(x is o)
        vl.objects.active = o


def d_shape_key(s):
    o = _o(s["name"])
    if o is not None and o.type == "MESH" and _in_object_mode(o):
        o.shape_key_add(name=s["new"])


def d_vertex_move(s):
    o = _o(s["name"])
    if (o is not None and o.type == "MESH" and _in_object_mode(o) and o.data.vertices
            and o.data.shape_keys is None and not _mesh_animated(o)):  # see d_del_vertex
        o.data.vertices[s["index"] % len(o.data.vertices)].co = s["co"]
        o.data.update()


def _edit_vertex(s, delete):
    """The artist's own way: Edit Mode, a vertex deleted or moved in its bmesh,
    back to Object Mode. Unlike the bmesh write d_del_vertex makes, this one
    keeps shape keys, and it runs on a mesh that carries pin keyframes."""
    o = _o(s["name"])
    if (o is None or o.type != "MESH" or not _in_object_mode(o) or len(o.data.vertices) < 2
            or not _in_layer(o)):
        return
    import bmesh
    bpy.context.view_layer.objects.active = o
    with w_window():
        bpy.ops.object.mode_set(mode="EDIT")
    try:
        bm = bmesh.from_edit_mesh(o.data)
        bm.verts.ensure_lookup_table()
        v = bm.verts[s["index"] % len(bm.verts)]
        if delete:
            bm.verts.remove(v)
        else:
            v.co = s["co"]
        bmesh.update_edit_mesh(o.data)
    finally:
        with w_window():
            bpy.ops.object.mode_set(mode="OBJECT")


def d_edit_del_vertex(s):
    _edit_vertex(s, True)


def d_edit_move_vertex(s):
    _edit_vertex(s, False)


def d_clear_prop(s):
    o = _o(s["name"])
    if o is not None and s["key"] in o.keys():
        del o[s["key"]]


def _curve_objs():
    return [o for o in bpy.data.objects if o.type in ("CURVE", "CURVES")]


def d_curve_add_point(s):
    o = _o(s["name"])
    if o is None or o.type != "CURVE" or not _in_object_mode(o) or not o.data.splines:
        return
    sp = o.data.splines[s["index"] % len(o.data.splines)]
    if sp.type == "BEZIER":
        sp.bezier_points.add(1)
        sp.bezier_points[-1].co = s["co"]
    else:
        sp.points.add(1)
        sp.points[-1].co = list(s["co"]) + [1.0]
    o.data.update_tag()


def d_curve_del_spline(s):
    o = _o(s["name"])
    if o is None or o.type != "CURVE" or not _in_object_mode(o) or not o.data.splines:
        return
    o.data.splines.remove(o.data.splines[s["index"] % len(o.data.splines)])


def d_curve_new_spline(s):
    o = _o(s["name"])
    if o is None or o.type != "CURVE" or not _in_object_mode(o):
        return
    sp = o.data.splines.new("POLY")
    sp.points.add(s.get("n", 3))
    for i, p in enumerate(sp.points):
        p.co = (s["co"][0] + i * 0.1, s["co"][1], s["co"][2], 1.0)


def d_curve_move_point(s):
    o = _o(s["name"])
    if o is None or o.type != "CURVE" or not _in_object_mode(o) or not o.data.splines:
        return
    sp = o.data.splines[s["index"] % len(o.data.splines)]
    pts = sp.bezier_points if sp.type == "BEZIER" else sp.points
    if len(pts):
        pts[s["index"] % len(pts)].co = list(s["co"]) + ([] if sp.type == "BEZIER" else [1.0])


def d_hair_add_curves(s):
    o = _o(s["name"])
    if o is None or o.type != "CURVES" or not _in_object_mode(o):
        return
    o.data.add_curves([s.get("n", 3)] * s.get("count", 1))


def d_hair_remove_curves(s):
    o = _o(s["name"])
    if o is None or o.type != "CURVES" or not _in_object_mode(o) or not len(o.data.curves):
        return
    o.data.remove_curves(indices=[s["index"] % len(o.data.curves)])


def d_hair_resize(s):
    o = _o(s["name"])
    if o is None or o.type != "CURVES" or not _in_object_mode(o) or not len(o.data.curves):
        return
    o.data.resize_curves(sizes=[s.get("n", 3)], indices=[s["index"] % len(o.data.curves)])


def d_hair_attr(s):
    o = _o(s["name"])
    if o is None or o.type != "CURVES" or not _in_object_mode(o):
        return
    at = o.data.attributes
    what = s.get("what", "new")
    user = [a for a in at if not a.is_internal and a.name != "position"]
    if what == "new":
        at.new(s["vg"], "FLOAT", "POINT")
    elif user:
        a = user[s["index"] % len(user)]
        if what == "remove" and not a.is_required:
            at.remove(a)
        elif what == "rename" and not a.is_required:
            a.name = s["vg"]


def d_hair_move_point(s):
    o = _o(s["name"])
    if o is None or o.type != "CURVES" or not _in_object_mode(o) or not len(o.data.points):
        return
    o.data.points[s["index"] % len(o.data.points)].position = s["co"]
    o.data.update_tag()


DIRECT = {n[2:]: f for n, f in list(globals().items()) if n.startswith("d_") and callable(f)}


def gen_direct():
    r = RNG
    objs = live_objs()
    if not objs:
        return {"k": "bpy", "op": "new_scene", "new": "S%d" % r.randint(0, 9)}
    n = r.choice(objs)
    op = r.choice(sorted(DIRECT))
    if op.startswith(("curve_", "hair_")):
        cands = [o.name for o in _curve_objs() if o.type == ("CURVES" if op.startswith("hair_") else "CURVE")]
        n = r.choice(cands) if cands else n
    s = {"k": "bpy", "op": op, "name": n}
    if op.startswith(("curve_", "hair_")):
        s["index"] = r.randint(0, 6)
        s["co"] = [round(r.uniform(-1, 1), 2) for _ in range(3)]
        s["n"] = r.randint(1, 5)
        s["count"] = r.randint(1, 3)
        s["what"] = r.choice(["new", "remove", "rename"])
        s["vg"] = r.choice(["Roots", "wp", "attr%d" % r.randint(0, 3)])
    if op in ("rename_object", "dup_object", "shape_key", "new_scene"):
        s["new"] = r.choice(["Cloth", "Solid", "Extra", "Ren%d" % r.randint(0, 9), n + "x"])
    if op == "dup_object":
        s["data"] = r.random() < 0.6
    if op == "move_object":
        s["loc"] = [round(r.uniform(-3, 3), 2) for _ in range(3)]
        s["scale"] = [r.choice([1.0, 0.0, 2.0, -1.0, 0.5]) for _ in range(3)]
    if op in ("del_vertex", "vgroup_remove", "vgroup_rename", "vertex_move", "edit_del_vertex", "edit_move_vertex"):
        s["index"] = r.randint(0, 30)
    if op in ("vertex_move", "edit_move_vertex"):
        s["co"] = [round(r.uniform(-1, 1), 2) for _ in range(3)]
    if op in ("vgroup_new", "vgroup_rename"):
        s["vg"] = r.choice(["pinA", "pinB", "g%d" % r.randint(0, 4), "Roots"])
    if op == "vgroup_new":
        s["indices"] = sorted(r.sample(range(25), r.randint(0, 5)))
        s["weight"] = r.choice([1.0, 0.5, 0.0])
    if op == "modifier":
        s["add"] = r.random() < 0.6
        s["type"] = r.choice(["SUBSURF", "SOLIDIFY", "BEVEL", "TRIANGULATE", "DECIMATE"])
        s["index"] = r.randint(0, 3)
    if op == "parent":
        s["parent"] = r.choice(objs + [None])
    if op == "hide":
        s["what"] = r.choice(["viewport", "select", "set"])
        s["on"] = r.random() < 0.5
    if op == "frame":
        s["what"] = r.choice(["current", "end", "start", "fps"])
        s["value"] = r.choice([1, 5, 30, 100, 250]) if s["what"] != "fps" else r.choice([24, 30, 60, 120])
    if op == "unit":
        s["value"] = r.choice([1.0, 0.01, 2.0, 0.001])
    if op == "new_scene":
        s["new"] = "S%d" % r.randint(0, 9)
    if op == "del_scene":
        s["name"] = r.choice([x.name for x in bpy.data.scenes])
    if op == "link_to_scene":
        s["scene"] = r.choice([x.name for x in bpy.data.scenes])
    if op == "collection":
        s["what"] = r.choice(["move", "exclude"])
        s["cname"] = r.choice(["C0", "C1"])
        s["on"] = r.random() < 0.5
    if op == "clear_prop":
        s["key"] = r.choice(sorted(_o(n).keys()) or ["x"]) if _o(n) is not None else "x"
    return s


# ------------------------------------------------------------ steps
def gen_step(run):
    r = RNG
    if SERVER["on"] and r.random() < 0.012 * SEQ.get("conc_rate", 1.0):
        y = r.random()
        if y < 0.6:
            return {"k": "concurrent", "seed": r.randint(0, 10 ** 6), "clients": r.randint(2, 7)}
        if y < 0.8:
            return {"k": "session_cap", "cap": r.randint(3, 8)}
        return {"k": "stop_attached", "streams": r.randint(0, 4), "calls": r.randint(1, 4)}
    if SEQ.get("file_rate", 1.0) and r.random() < 0.02 * SEQ.get("file_rate", 1.0):
        op = r.choice(FILE_OPS)
        st = {"k": "file", "op": op, "empty": r.random() < 0.5, "copy": r.choice(["FULL_COPY", "LINK_COPY"]),
              "rs": r.randint(0, 10 ** 6)}
        if op == "undo_chain":
            # create_curve starts a builder the file does not hold, which no step takes back.
            # And only the tools that leave a step: a call the panel's own button
            # does not step (Save Profile binding a path) is lost by an undo as it is by Ctrl+Z.
            writes = [n for n in TOOLS if n not in SEQ_SKIP and n not in JOB_TOOLS and n != "create_curve"
                      and not TOOLS[n].get("annotations", {}).get("readOnlyHint")
                      and _UNDO_STEPS.operator_pushes_undo(n)]
            calls = []
            for _ in range(r.randint(2, 4)):
                tool = r.choice(writes)
                calls.append({"tool": tool, "args": to_record(tool_args(tool))})
            st["calls"] = calls
            st["switch"] = r.random() < 0.4
            st["scene"] = r.choice([sc.name for sc in bpy.data.scenes])
        return st
    x = r.random()
    if x < 0.66:
        tool = pick_tool()
        s = {"k": "tool", "tool": tool, "args": to_record(tool_args(tool))}
        if SERVER["on"] and r.random() < (0.35 if ODDFLAG[0] else 0.12):
            s["http"] = True
        if r.random() < 0.10 and not TOOLS[tool].get("annotations", {}).get("readOnlyHint"):
            s["undo"] = True
        return s
    if x < 0.80:
        return gen_direct()
    if x < 0.85:
        return {"k": r.choice(["undo", "undo", "redo"])}
    if x < 0.88:
        return {"k": "scene", "name": r.choice([sc.name for sc in bpy.data.scenes])}
    if x < 0.92:
        return {"k": "mode", "mode": r.choice(["OBJECT", "OBJECT", "EDIT", "EDIT", "SCULPT", "WEIGHT_PAINT"])}
    if x < 0.935:
        return {"k": "reload"}
    if x < 0.94:
        return {"k": "addon_cycle"}
    if x < 0.96:
        return {"k": "server", "on": not SERVER["on"]}
    if x < 0.97 and SERVER["on"]:
        return {"k": "queued_stop"}
    return {"k": "checkpoint"}


def w_window():
    return bpy.context.temp_override(window=bpy.context.window_manager.windows[0])


def moved(a, b):
    # As undo_main: the overlay version counts the undo's redraw, and a cache
    # file a call wrote stays after the undo.
    return [c for c in changes(a, b, lim=500)
            if not c.startswith("/scenes/Scene/addon/state/overlay_version")
            and "/addon/state/overlay_version" not in c
            and not (c.startswith("/files/") and c.endswith(": added"))]


def ro_tool(tool):
    return TOOLS[tool].get("annotations", {}).get("readOnlyHint", False)


def job_running():
    try:
        return bool(REG["get_modal_job_status"]["func"]({}).get("any_running"))
    except Exception:
        return False


def check_reply(tool, reply, label):
    if not isinstance(reply, dict) or reply.get("status") not in ("success", "error"):
        raise Violation("BAD_REPLY", "%s -> %s" % (label, str(reply)[:300]))
    try:
        json.dumps(reply, indent=2, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise Violation("REPLY_NOT_JSON", "%s: %s" % (label, e))
    if reply["status"] == "error":
        msg = str(reply.get("message", ""))
        if LEAK_RE.search(msg):
            raise Violation("LEAK", "%s -> %s" % (label, msg[:300]))
        if not msg:
            raise Violation("BAD_REPLY", "%s: error without a message" % label)


def run_tool_step(s, run):
    tool = s["tool"]
    args = from_record(s["args"])
    if tool not in REG:
        return None
    label = tool + " " + json.dumps(jsonable(s["args"]), default=str)[:200]
    ro = ro_tool(tool)
    undo_probe = (s.get("undo") and not ro and bpy.context.mode == "OBJECT" and not job_running()
                  and all(o.mode == "OBJECT" for o in bpy.data.objects))
    if undo_probe or run["cur"] is None:
        # A pin's content hash follows an edit of its mesh a moment later, from
        # the settle timer or the next call that acts: the edit's, not this step's.
        importlib.import_module(pkg + ".core.uuid_registry").settle_shared_uuids()
    if undo_probe:
        snapshot()
        # The evaluation that gives a new object its identifier (and tells a
        # copy from the original) runs before the step, as it would between a
        # user's edits, so the step holds it.
        bpy.context.view_layer.update()
        zero_directions()  # the audit stamps the objects it walks, which the step must hold
        with w_window():
            bpy.ops.ed.undo_push(message="seq before " + tool)
        run["cur"] = None
    before = run["cur"] if run["cur"] is not None else snapshot()
    zero_before = zero_directions()
    pre = effect_pre(tool, args)
    t0 = time.time()
    if s.get("http") and SERVER["on"]:
        reply = http_call(tool, args, before)
    else:
        try:
            reply = _UNDO_STEPS.run_recorded(tool, REG[tool]["func"], args)
        except Exception as e:
            reply = {"status": "RAISED", "message": type(e).__name__ + ": " + str(e) + " @ " + traceback.format_exc().replace(os.path.dirname(os.path.dirname(os.__file__)), "").replace("/data/work/debug-mcp-box/debug-mcp-20261211d-h3/blender-user/5.2/extensions/user_default/ppf_contact_solver", "A")[-1100:]}
    if reply is None:
        run["cur"] = None
        return None
    dt = time.time() - t0
    SEQSTAT["tool_calls"] += 1
    if dt > SLOW_SECONDS.get(tool, 5.0):
        raise Violation("SLOW", "%s took %.1f s" % (label, dt))
    if isinstance(reply, dict) and reply.get("status") == "RAISED":
        raise Violation("RAISED", "%s -> %s" % (label, reply.get("message")))
    check_reply(tool, reply, label)
    after = snapshot()
    run["cur"] = after
    changed = changes(before, after)
    ok = reply["status"] == "success"
    harvest(reply)
    if ok:
        SEQSTAT["accepted"] += 1
        SEQSTAT["tools_accepted"][tool] = SEQSTAT["tools_accepted"].get(tool, 0) + 1
        ACC[tool] = ACC.get(tool, 0) + 1
        if not ro and len(CORPUS) < 3000 and not s.get("http"):
            CORPUS.append((tool, s["args"]))
            if len(CORPUS) > 2500:
                CORPUS.pop(RNG.randrange(len(CORPUS)))
    else:
        SEQSTAT["refused"] += 1
        SEQSTAT["tools_refused"][tool] = SEQSTAT["tools_refused"].get(tool, 0) + 1
    if not ok and changed:
        is_keyed = keyed_filter()
        # The full-pin coverage a refusal measured is the panel's cache of it,
        # kept by design so the panel shows the answer the caller got.
        changed = [x for x in changed if not is_keyed(x) and "/full_pin_checked" not in x and "/full_pin_cached" not in x]
    if not ok and changed:
        raise Violation("REFUSED_WROTE", "%s -> %s :: %s" % (label, str(reply.get("message"))[:160], changed[:4]))
    if ro and changed:
        raise Violation("READ_CHANGED", "%s :: %s" % (label, changed[:4]))
    if ok and not ro:
        stored = sorted(unreadable_names(after) - unreadable_names(before))
        if stored:
            raise Violation("UNREADABLE_NAME_STORED", "%s :: %s" % (label, stored[:3]))
        zero_after = zero_directions()
        if len(zero_after) > len(zero_before):
            raise Violation("ZERO_DIRECTION_STORED", "%s :: %s" % (label, [z for z in zero_after if z not in zero_before][:3]))
        effect_check(tool, args, reply, label)
        effect_check_more(tool, args, reply, label, pre)
    if ok and tool == "recapture_all_deformations":
        run["recapture"] = True  # its sub-captures keep their last outcome until it replaces them
    if ok and tool in JOB_TOOLS and job_running():
        run["job_yield"] = 8
        SEQSTAT["jobs_started"] = SEQSTAT.get("jobs_started", 0) + 1
    if ok and tool.startswith("abort_"):
        J = run.setdefault("jobs", {"prev": {}, "since": {}, "switched": set(), "aborted": set()})
        J["aborted"].update(J["prev"])
        SEQSTAT["job_aborts"] = SEQSTAT.get("job_aborts", 0) + 1
    if ok and tool == "create_group" and reply.get("group_uuid"):
        note_uuid(reply["group_uuid"])
    if tool in ("delete_group",) and ok:
        STALE["groups"].append(args.get("group_uuid"))
    # create_curve starts a pending curve and leaves a step only when it
    # removes an object, so it is not probed.
    if (undo_probe and ok and not job_running() and _UNDO_STEPS.operator_pushes_undo(tool)
            and tool not in _UNDO_STEPS.NEW_CURVE and bpy.context.mode == "OBJECT"):
        SEQSTAT["undo_checks"] += 1
        with w_window():
            if not bpy.ops.ed.undo.poll():
                raise Violation("UNDO_LEFT", "%s :: an accepted call left no undo step" % label)
            bpy.ops.ed.undo()
        left = moved(before, snapshot())
        if tool == "clear_all_deformations":
            # Documented: the records come back without their captures, since no undo step brings a file back.
            left = [x for x in left if ".pc2" not in x and "/has_captured_anim" not in x and "/operations: len" not in x]
        if left:
            raise Violation("UNDO_LEFT", "%s :: %s" % (label, left[:5]))
        with w_window():
            if not bpy.ops.ed.redo.poll():
                raise Violation("REDO_LOST", "%s :: no redo step after the undo" % label)
            bpy.ops.ed.redo()
        lost = moved(after, snapshot())
        if lost:
            raise Violation("REDO_LOST", "%s :: %s" % (label, lost[:5]))
        run["cur"] = None
    return reply


# What each accepted write must show in the matching read.
def _groups():
    return REG["get_active_groups"]["func"]({}).get("groups", [])


def _group(uuid):
    for g in _groups():
        if g.get("uuid") == uuid:
            return g
    return None


def effect_check(tool, args, reply, label):
    def bad(why):
        raise Violation("ACCEPTED_NOT_VISIBLE", "%s :: %s" % (label, why))
    sc = bpy.context.scene
    if tool == "create_group":
        g = _group(reply.get("group_uuid"))
        if g is None:
            bad("the new group is not in get_active_groups")
        if g.get("object_type") != str(args.get("type") or "SOLID").strip().upper():
            bad("type %r" % g.get("object_type"))
    elif tool == "delete_group":
        if _group(args.get("group_uuid")) is not None:
            bad("the deleted group is still listed")
    elif tool == "delete_all_groups":
        if _groups():
            bad("groups are still listed")
    elif tool == "rename_group":
        g = _group(args.get("group_uuid"))
        if g is None:
            bad("the group is gone")
        elif args.get("name") and g.get("name") != args["name"].strip() and g.get("name") != args["name"]:
            bad("name %r" % g.get("name"))
    elif tool == "set_group_type":
        g = _group(args.get("group_uuid"))
        if g is None or g.get("object_type") != str(args["type"]).strip().upper():
            bad("type %r" % (g and g.get("object_type")))
    elif tool == "add_objects_to_group":
        g = _group(args.get("group_uuid"))
        names = [a.get("name") for a in (g or {}).get("assigned_objects", [])]
        # The tool leaves out, with a warning, an object of a type the group
        # refuses and one already in a group (this or another).
        warned = json.dumps(reply)
        for n in args.get("object_names", []):
            if n not in names and ("'%s'" % n) not in warned:
                bad("%r is not in the group" % n)
    elif tool == "remove_object_from_group":
        g = _group(args.get("group_uuid"))
        if g is not None and args.get("object_name") in [a.get("name") for a in g.get("assigned_objects", [])]:
            bad("the object is still in the group")
    elif tool == "create_vertex_group":
        o = bpy.data.objects.get(args.get("object_name"))
        if o is not None and o.mode == "EDIT":
            return  # list_vertex_groups refuses an object in Edit Mode, by design
        vg_name = str(args.get("name")).strip()  # the handler trims a name
        vg = o.vertex_groups.get(vg_name) if o is not None else None
        if vg is None:
            bad("no such vertex group in bpy")
        rd = REG["list_vertex_groups"]["func"]({"object_name": o.name})
        if vg_name not in [v["name"] for v in rd.get("vertex_groups", [])]:
            bad("list_vertex_groups lacks it")
    elif tool == "add_pin_vertex_group":
        rd = REG["list_pins"]["func"]({"group_uuid": args.get("group_uuid")})
        if args.get("vertex_group_identifier") not in [p.get("vertex_group_identifier") for p in rd.get("pins", [])]:
            bad("list_pins lacks the pin")
    elif tool == "remove_pin_vertex_group":
        rd = REG["list_pins"]["func"]({"group_uuid": args.get("group_uuid")})
        if args.get("vertex_group_identifier") in [p.get("vertex_group_identifier") for p in rd.get("pins", [])]:
            bad("list_pins still lists the pin")
    elif tool == "add_merge_pair":
        rd = REG["list_merge_pairs"]["func"]({})
        pairs = {frozenset((p.get("object_a"), p.get("object_b"))) for p in rd.get("pairs", [])}
        if frozenset((args.get("object_a"), args.get("object_b"))) not in pairs:
            bad("list_merge_pairs lacks the pair")
    elif tool == "remove_merge_pair":
        rd = REG["list_merge_pairs"]["func"]({})
        pairs = {frozenset((p.get("object_a"), p.get("object_b"))) for p in rd.get("pairs", [])}
        if frozenset((args.get("object_a"), args.get("object_b"))) in pairs:
            bad("list_merge_pairs still lists the pair")
    elif tool == "clear_merge_pairs":
        if REG["list_merge_pairs"]["func"]({}).get("pairs"):
            bad("pairs remain")
    elif tool in ("add_invisible_wall", "add_invisible_sphere"):
        n = len(REG["list_invisible_colliders"]["func"]({}).get("colliders", []))
        if n < 1:
            bad("no collider listed")
    elif tool == "clear_invisible_colliders":
        if REG["list_invisible_colliders"]["func"]({}).get("colliders"):
            bad("colliders remain")
    elif tool == "set_scene_parameters":
        rd = REG["get_scene_parameters"]["func"]({})
        for k, v in args.items():
            cur = rd.get(k, rd.get("parameters", {}).get(k) if isinstance(rd.get("parameters"), dict) else None)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(cur, (int, float)) \
                    and abs(cur - v) > 1e-4 * max(1.0, abs(v)):
                bad("%s reads %r after %r" % (k, cur, v))
    elif tool == "set_group_material_properties":
        rd = REG["get_group_material_properties"]["func"]({"group_uuid": args["group_uuid"]})
        cur = rd.get("properties") or rd.get("parameters") or {}
        for k, v in (args.get("properties") or {}).items():
            c = cur.get(k)
            if isinstance(c, dict):
                c = c.get("value", c)
            if isinstance(v, bool) and c is not None and c != v:
                bad("%s reads %r after %r" % (k, c, v))
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(c, (int, float)) \
                    and abs(c - v) > 1e-4 * max(1.0, abs(v)):
                bad("%s reads %r after %r" % (k, c, v))


# ------------------------------------------------------------ accepted writes read back, by the matching list or get
# Every tool with a matching get_ or list_ read is judged by it: an add grows
# the list by one, a remove shrinks it, a clear empties it, a set shows the
# fields it was given, a move puts the item where it said.
def _rd(tool, a):
    try:
        r = REG[tool]["func"](a)
    except Exception as e:
        return {"status": "RAISED", "message": type(e).__name__ + ": " + str(e)}
    return r


def _eq(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, str) and isinstance(b, (int, float)) and not isinstance(b, bool):
        a = _num(a)
    if isinstance(b, str) and isinstance(a, (int, float)) and not isinstance(a, bool):
        b = _num(b)
    # A value given as text is coerced by the handler (its own checks name what
    # is not a boolean or a number): the read is judged against what the text says.
    if isinstance(a, str) and isinstance(b, bool):
        a = {"true": True, "yes": True, "on": True, "1": True, "false": False, "no": False, "off": False, "0": False, "": False}.get(a.strip().lower(), a)
    if isinstance(b, str) and isinstance(a, bool):
        b = {"true": True, "yes": True, "on": True, "1": True, "false": False, "no": False, "off": False, "0": False, "": False}.get(b.strip().lower(), b)
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b or (isinstance(a, (int, float)) and isinstance(b, (int, float)) and bool(a) == bool(b) and a in (0, 1) and b in (0, 1))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-4 * max(1.0, abs(a), abs(b))
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().upper() == b.strip().upper()
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    return a == b


def _mism(item, args, skip=(), rename=None):
    """The first argument that the item (a dict) reads differently."""
    rename = rename or {}
    for k, v in args.items():
        if k in skip or v is None:
            continue
        kk = rename.get(k, k)
        if isinstance(v, str) and isinstance(item, dict) and isinstance(item.get(kk), (int, float)) and not isinstance(item.get(kk), bool):
            # A number given as text is coerced by the handler, and the read is
            # the number it says; text that is no number is left to the handler.
            number = _num(v)
            if isinstance(number, (int, float)) and not _eq(number, item[kk]):
                return "%s reads %r after %r" % (kk, item[kk], v)
            continue
        if k == "angular_axis" and isinstance(v, (int, float)) and not isinstance(v, bool) and v == int(v):
            v = "PC%d" % (int(v) + 1)  # the tool's documented 0/1/2
        if isinstance(item, dict) and kk in item and not _eq(v, item[kk]):
            return "%s reads %r after %r" % (kk, item[kk], v)
    return None


_GP = lambda a: {"group_uuid": a.get("group_uuid"), "vertex_group_identifier": a.get("vertex_group_identifier")}
_GO = lambda a: {"group_uuid": a.get("group_uuid"), "object_name": a.get("object_name")}
_GU = lambda a: {"group_uuid": a.get("group_uuid")}
_IDX = lambda a: {"index": a.get("index")}
_NO_ARGS = lambda a: {}
# tool -> (reader, reader args, list key, mode, extra)
LISTSPEC = {}


def _spec(tools, reader, rargs, key, mode, **kw):
    for t in tools.split():
        LISTSPEC[t] = dict(reader=reader, rargs=rargs, key=key, mode=mode, **kw)


_spec("add_pin_operation", "list_pin_operations", _GP, "operations", "add")
_spec("remove_pin_operation", "list_pin_operations", _GP, "operations", "remove")
_spec("set_pin_operation", "list_pin_operations", _GP, "operations", "set", skip=("group_uuid", "vertex_group_identifier", "index"))
_spec("move_pin_operation", "list_pin_operations", _GP, "operations", "move")
_spec("clear_pin_operations", "list_pin_operations", _GP, "operations", "clear", keep="EMBEDDED_MOVE")
_spec("add_static_op", "list_static_ops", _GO, "static_ops", "add")
_spec("remove_static_op", "list_static_ops", _GO, "static_ops", "remove")
_spec("set_static_op", "list_static_ops", _GO, "static_ops", "set", skip=("group_uuid", "object_name", "index"))
_spec("move_static_op", "list_static_ops", _GO, "static_ops", "move")
_spec("clear_static_ops", "list_static_ops", _GO, "static_ops", "clear")
_spec("add_collision_window", "list_collision_windows", _GO, "windows", "add")
_spec("remove_collision_window", "list_collision_windows", _GO, "windows", "remove")
_spec("set_collision_window", "list_collision_windows", _GO, "windows", "set", skip=("group_uuid", "object_name", "index"))
_spec("clear_collision_windows", "list_collision_windows", _GO, "windows", "clear")
_spec("clear_velocity_keyframes", "list_velocity_keyframes", _GO, "keyframes", "clear")
_spec("add_material_map", "list_material_maps", _GU, "maps", "add", skip=("group_uuid", "parameter"))
_spec("remove_material_map", "list_material_maps", _GU, "maps", "remove")
_spec("set_material_map", "list_material_maps", _GU, "maps", "set", skip=("group_uuid", "index", "parameter"))
_spec("remove_invisible_collider", "list_invisible_colliders", _NO_ARGS, "colliders", "remove")
_spec("set_collider_properties", "list_invisible_colliders", _NO_ARGS, "colliders", "set", skip=("index", "position", "normal"))


def _list_of(rd, spec):
    v = rd.get(spec["key"]) if isinstance(rd, dict) else None
    return v if isinstance(v, list) else None


def effect_pre(tool, args):
    if tool == "duplicate_group":
        rd = _rd("get_active_groups", {})
        return rd.get("group_count") if isinstance(rd, dict) and rd.get("status") == "success" else None
    return list_pre(tool, args)


def list_pre(tool, args):
    spec = LISTSPEC.get(tool)
    if spec is None:
        return None
    try:
        rd = _rd(spec["reader"], spec["rargs"](args))
    except Exception:
        return None
    if not isinstance(rd, dict) or rd.get("status") != "success":
        return None
    return json.loads(json.dumps(rd, default=str))


def _list_check(tool, args, reply, label, pre):
    spec = LISTSPEC[tool]

    def bad(why):
        raise Violation("ACCEPTED_NOT_VISIBLE", "%s :: %s" % (label, why))
    if pre is None:
        return
    rd = _rd(spec["reader"], spec["rargs"](args))
    if not isinstance(rd, dict) or rd.get("status") != "success":
        bad("the reader %s refuses after the accepted call: %s" % (spec["reader"], str((rd or {}).get("message"))[:120]))
    a, b = _list_of(rd, spec), _list_of(pre, spec)
    if a is None or b is None:
        return
    mode = spec["mode"]
    msg = str(reply.get("message", ""))
    if mode == "add":
        if len(a) != len(b) + 1 and not re.search(r"already|nothing was added", msg):
            bad("%s has %d items after an add, it had %d" % (spec["reader"], len(a), len(b)))
    elif mode == "remove":
        if len(a) != len(b) - 1:
            bad("%s has %d items after a remove, it had %d" % (spec["reader"], len(a), len(b)))
    elif mode == "clear":
        keep = spec.get("keep")
        left = [x for x in a if not (keep and isinstance(x, dict) and x.get("op_type") == keep)]
        if left:
            bad("%s still lists %d items after the clear" % (spec["reader"], len(left)))
    elif mode == "set":
        i = args.get("index")
        if isinstance(i, int) and 0 <= i < len(a):
            m = _mism(a[i], args, spec.get("skip", ()))
            if m:
                bad("item %d of %s: %s" % (i, spec["reader"], m))
        if len(a) != len(b):
            bad("a set changed the item count %d -> %d" % (len(b), len(a)))
    elif mode == "move":
        i, j = args.get("index"), args.get("new_index")
        if isinstance(i, int) and isinstance(j, int) and 0 <= i < len(b) and 0 <= j < len(a):
            if json.dumps(a[j], sort_keys=True) != json.dumps(b[i], sort_keys=True):
                bad("the item at %d is not the one that was at %d" % (j, i))
        if len(a) != len(b):
            bad("a move changed the item count")


def _num(v):
    """A number the handler took from text is the number."""
    if isinstance(v, str):
        try:
            f = float(v.strip())
            return int(f) if f == int(f) else f
        except (ValueError, OverflowError):  # "nan" and "1e999" are not numbers here
            return v
    return v


def _find(items, key, val):
    val = _num(val)
    for x in items or []:
        if isinstance(x, dict) and x.get(key) == val:
            return x
    return None


def effect_check_more(tool, args, reply, label, pre):
    """The writes judged by a list or get beyond effect_check's first set."""
    def bad(why):
        raise Violation("ACCEPTED_NOT_VISIBLE", "%s :: %s" % (label, why))
    if tool in LISTSPEC:
        _list_check(tool, args, reply, label, pre)
        return
    F = lambda t, a=None: _rd(t, a or {})
    ok = lambda d: isinstance(d, dict) and d.get("status") == "success"
    if tool == "add_velocity_keyframe":
        rd = F("list_velocity_keyframes", _GO(args))
        it = _find(rd.get("keyframes"), "frame", args.get("frame"))
        if not ok(rd) or it is None:
            bad("list_velocity_keyframes lacks frame %r" % args.get("frame"))
        m = _mism(it, args, ("group_uuid", "object_name", "frame"))
        if m:
            bad(m)
    elif tool == "remove_velocity_keyframe":
        rd = F("list_velocity_keyframes", _GO(args))
        if ok(rd) and _find(rd.get("keyframes"), "frame", args.get("frame")) is not None:
            bad("the removed velocity keyframe is still listed")
    elif tool == "set_velocity_keyframe":
        rd = F("list_velocity_keyframes", _GO(args))
        kfs = rd.get("keyframes") or []
        i = args.get("index")
        if ok(rd) and isinstance(i, int) and 0 <= i < len(kfs):
            m = _mism(kfs[i], args, ("group_uuid", "object_name", "index"))
            if m:
                bad("keyframe %d: %s" % (i, m))
    elif tool == "paste_velocity_keyframes":
        rd = F("list_velocity_keyframes", _GO(args))
        if not ok(rd):
            bad("list_velocity_keyframes refuses after the paste")
    elif tool == "add_collider_keyframe":
        rd = F("list_collider_keyframes", _IDX(args))
        it = _find(rd.get("keyframes"), "frame", args.get("frame"))
        if not ok(rd) or it is None:
            bad("list_collider_keyframes lacks frame %r" % args.get("frame"))
        m = _mism(it, args, ("index", "frame", "radius"))
        if m:
            bad(m)
    elif tool == "remove_collider_keyframe":
        rd = F("list_collider_keyframes", _IDX(args))
        if ok(rd) and _find(rd.get("keyframes"), "frame", args.get("frame")) is not None:
            bad("the removed collider keyframe is still listed")
    elif tool in ("add_dynamic_param", "remove_dynamic_param"):
        rd = F("list_dynamic_params")
        want_t = str(args.get("param_type")).strip().upper()
        have = _find(rd.get("dynamic_params"), "param_type", want_t) is not None
        if ok(rd) and have != (tool == "add_dynamic_param"):
            bad("list_dynamic_params %s %s" % ("lacks" if tool == "add_dynamic_param" else "still lists", args.get("param_type")))
    elif tool in ("add_dynamic_param_keyframe", "remove_dynamic_param_keyframe"):
        rd = F("list_dynamic_params")
        p = _find(rd.get("dynamic_params"), "param_type", str(args.get("param_type")).strip().upper())
        if ok(rd):
            it = _find((p or {}).get("keyframes"), "frame", args.get("frame"))
            if (it is not None) != (tool == "add_dynamic_param_keyframe"):
                bad("keyframe at %r of %s %s" % (args.get("frame"), args.get("param_type"),
                                                 "missing" if tool.startswith("add") else "still listed"))
            if it is not None:
                m = _mism(it, args, ("param_type", "frame", "value"))
                if m:
                    bad(m)
    elif tool in ("set_group_material_keyframe", "remove_group_material_keyframe"):
        rd = F("list_group_material_keyframes", _GU(args))
        lst = (rd.get("keyframes") or {}).get(args.get("property_name")) or []
        it = next((x for x in lst if abs(x.get("frame", -1e9) - float(_num(args.get("frame", -1e9)))) < 1e-6), None)
        if ok(rd):
            if (it is not None) != (tool == "set_group_material_keyframe"):
                bad("the %s keyframe at %r is %s" % (args.get("property_name"), args.get("frame"),
                                                    "missing" if tool.startswith("set") else "still listed"))
            if it is not None and not _eq(it.get("value"), args.get("value")):
                bad("keyframe value reads %r after %r" % (it.get("value"), args.get("value")))
    elif tool in ("set_scene_keyframe", "remove_scene_keyframe"):
        rd = F("list_scene_keyframes")
        # The tool takes the setting in any case and lists it in lower case.
        lst = (rd.get("keyframes") or {}).get(str(args.get("setting")).strip().lower()) or []
        it = next((x for x in lst if abs(x.get("frame", -1e9) - float(_num(args.get("frame", -1e9)))) < 1e-6), None)
        if ok(rd) and (it is not None) != (tool == "set_scene_keyframe"):
            bad("the %s keyframe at %r is %s" % (args.get("setting"), args.get("frame"),
                                                "missing" if tool.startswith("set") else "still listed"))
    elif tool in ("add_material_map_sample", "remove_material_map_sample"):
        rd = F("list_material_maps", _GU(args))
        maps = rd.get("maps") or []
        i = args.get("index")
        if ok(rd) and isinstance(i, int) and 0 <= i < len(maps):
            has = _find(maps[i].get("samples"), "frame", args.get("frame")) is not None
            if has != (tool == "add_material_map_sample"):
                bad("sample at frame %r of map %d is %s" % (args.get("frame"), i, "missing" if has is False else "still listed"))
    elif tool in ("set_save_checkpoint_frames", "clear_save_checkpoint_frames"):
        rd = F("list_save_checkpoint_frames")
        want = sorted(set(_num(f) for f in (args.get("frames") or []))) if tool.startswith("set") else []
        if ok(rd) and sorted(rd.get("frames") or []) != want:
            bad("checkpoint frames read %r after %r" % (rd.get("frames"), want))
    elif tool == "set_visualization_settings":
        rd = F("get_visualization_settings")
        for k, v in args.items():
            if v is not None and ok(rd) and k in rd.get("settings", {}) and not _eq(rd["settings"][k], v):
                bad("%s reads %r after %r" % (k, rd["settings"][k], v))
    elif tool == "set_viewport_preview":
        rd = F("get_viewport_previews")
        g = _find(rd.get("groups"), "group_uuid", args.get("group_uuid"))
        if ok(rd) and g is not None and args.get("vertex_group_identifier") is None and args.get("operation_index") is None \
                and args.get("object_name") is None and args.get("collider_index") is None:
            m = _mism(g, args, ("group_uuid", "show", "show_center"))
            if m:
                bad(m)
        elif ok(rd):
            # The eyes of a collider, a pin, one of its operations and a Static
            # group's operation: each is read where the panel draws it.
            where = None
            if args.get("collider_index") is not None:
                where = _find(rd.get("colliders"), "collider_index", args.get("collider_index"))
            elif g is not None and args.get("object_name") is not None:
                where = next((x for x in g.get("static_ops") or []
                              if x.get("object_name") == args.get("object_name")
                              and x.get("static_op_index") == _num(args.get("static_op_index"))), None)
            elif g is not None and args.get("vertex_group_identifier") is not None:
                where = _find(g.get("pins"), "vertex_group_identifier", args.get("vertex_group_identifier"))
                if where is not None and args.get("operation_index") is not None:
                    where = _find(where.get("operations"), "operation_index", args.get("operation_index"))
            if where is not None:
                for k in ("show", "show_center"):
                    if args.get(k) is not None and not _eq(where.get(k), args[k]):
                        bad("%s reads %r after %r at %s" % (k, where.get(k), args[k], {
                            a: args[a] for a in ("vertex_group_identifier", "operation_index", "object_name", "static_op_index", "collider_index") if args.get(a) is not None}))
    elif tool == "set_pin_settings":
        rd = F("list_pins", _GU(args))
        it = _find(rd.get("pins"), "vertex_group_identifier", args.get("vertex_group_identifier"))
        if ok(rd):
            if it is None:
                bad("list_pins lacks the pin")
            m = _mism(it, args, ("group_uuid", "vertex_group_identifier"))
            if m:
                bad(m)
    elif tool == "rename_pin_vertex_group":
        rd = F("list_pins", _GU(args))
        names = [p.get("vertex_group_name") for p in rd.get("pins", [])]
        if ok(rd) and args.get("new_name") not in names:
            bad("list_pins lacks the renamed pin %r (has %s)" % (args.get("new_name"), names[:5]))
    elif tool == "duplicate_group":
        rd = F("get_active_groups")
        if ok(rd) and pre is not None and rd.get("group_count") != pre + 1:
            bad("group count %r after a duplicate, was %r" % (rd.get("group_count"), pre))
    elif tool == "set_group_overlay_color":
        rd = F("get_group", _GU(args))
        g = rd.get("group") or {}
        if ok(rd):
            col = [args.get(c) for c in "rgba"]
            if all(c is not None for c in col) and not _eq(col, g.get("color")):
                bad("color reads %r after %r" % (g.get("color"), col))
            if args.get("show") is not None and not _eq(args["show"], g.get("show_overlay_color")):
                bad("show_overlay_color reads %r after %r" % (g.get("show_overlay_color"), args["show"]))
    elif tool == "set_use_collision_windows":
        rd = F("get_group", _GU(args))
        if ok(rd) and not _eq(args.get("enable"), rd["group"].get("use_collision_windows")):
            bad("use_collision_windows reads %r after %r" % (rd["group"].get("use_collision_windows"), args.get("enable")))
    elif tool in ("set_object_included", "rename_group_object", "set_object_locks", "set_pdrd_hinge", "set_rest_shape_source", "set_grain_angle",
                  "set_object_tet_settings", "set_bend_reference", "set_bend_reference_shape_key", "remove_all_objects_from_group"):
        rd = F("get_group_objects", _GU(args))
        if not ok(rd):
            return
        objs = rd.get("objects") or []
        name = args.get("new_name") if tool == "rename_group_object" else args.get("object_name")
        it = _find(objs, "name", name)
        if tool == "remove_all_objects_from_group":
            if objs:
                bad("objects remain after remove_all_objects_from_group")
            return
        if it is None:
            bad("get_group_objects lacks %r" % name)
        if tool == "set_object_included" and not _eq(args.get("included"), it.get("included")):
            bad("included reads %r after %r" % (it.get("included"), args.get("included")))
        elif tool == "set_object_locks":
            m = _mism(it.get("locks"), args, ("group_uuid", "object_name"))
            if m:
                bad(m)
        elif tool == "set_pdrd_hinge":
            h = it.get("pdrd_hinge") or {}
            if args.get("enable") is not None and not _eq(args["enable"], h.get("enabled")):
                bad("pdrd_hinge.enabled reads %r after %r" % (h.get("enabled"), args["enable"]))
            if args.get("pca_axis") is not None and not _eq(h.get("pca_axis"), args["pca_axis"]):
                bad("pdrd_hinge.pca_axis reads %r after %r" % (h.get("pca_axis"), args["pca_axis"]))
        elif tool == "set_rest_shape_source" and not _eq(it.get("rest_shape_source"), args.get("source")):
            bad("rest_shape_source reads %r after %r" % (it.get("rest_shape_source"), args.get("source")))
        elif tool == "set_grain_angle" and not _eq(it.get("grain_angle"), args.get("angle")):
            bad("grain_angle reads %r after %r" % (it.get("grain_angle"), args.get("angle")))
        elif tool == "set_object_tet_settings" and args.get("tet_backend") is not None \
                and not _eq((it.get("tet") or {}).get("backend"), args["tet_backend"]):
            bad("tet.backend reads %r after %r" % ((it.get("tet") or {}).get("backend"), args["tet_backend"]))
        elif tool == "set_bend_reference_shape_key" and not _eq((it.get("bend_reference") or {}).get("shape_key_name"), args.get("shape_key_name")):
            bad("bend_reference.shape_key_name reads %r after %r" % ((it.get("bend_reference") or {}).get("shape_key_name"), args.get("shape_key_name")))
    elif tool == "set_merge_pair_properties":
        rd = F("list_merge_pairs")
        pair = next((p for p in rd.get("pairs", []) if {p.get("object_a"), p.get("object_b")} == {args.get("object_a"), args.get("object_b")}), None)
        if ok(rd):
            if pair is None:
                bad("list_merge_pairs lacks the pair")
            m = _mism(pair, args, ("object_a", "object_b"))
            if m:
                bad(m)
    elif tool == "save_profile":
        rd = F("list_profiles", {k: args[k] for k in ("kind", "group_uuid", "path") if k in args})
        if ok(rd) and str(args.get("name")).strip() not in [p.get("name") for p in rd.get("profiles", [])]:
            bad("list_profiles lacks the saved profile %r" % args.get("name"))
    elif tool == "set_connection_settings":
        rd = F("get_connection_settings")
        for k, v in (args.get("settings") or {}).items():
            if not ok(rd):
                break
            # The tool takes only the settings the read-back reports: one it
            # does not list is a write that cannot be seen, not a match.
            entry = (rd.get("settings") or {}).get(k)
            if not isinstance(entry, dict) or "value" not in entry:
                bad("get_connection_settings does not report %s, which the accepted call set" % k)
            if not _eq(entry["value"], v):
                bad("connection setting %s reads %r after %r" % (k, entry["value"], v))
    elif tool == "set_force_field_settings":
        rd = F("get_force_field_settings")
        for k in ("collection", "visualize", "preview_resolution", "script_source"):
            if ok(rd) and args.get(k) is not None and not _eq(rd.get("settings", {}).get(k), args[k]):
                bad("force field %s reads %r after %r" % (k, rd.get("settings", {}).get(k), args[k]))
    elif tool == "apply_material_preset":
        rd = F("get_group_material_properties", _GU(args))
        pr = F("list_material_presets", {})
        p = _find(pr.get("presets"), "name", args.get("preset_name"))
        if ok(rd) and p is not None:
            for k, v in (p.get("parameters") or {}).items():
                c = (rd.get("properties", {}).get(k) or {}).get("value")
                if c is not None and not _eq(c, v):
                    bad("%s reads %r after the preset set %r" % (k, c, v))


# ------------------------------------------------------------ consistency of the reads
def check_reads(label):
    check_curve_reads(label)
    SEQSTAT["read_checks"] += 1
    F = lambda t, a=None: REG[t]["func"](a or {})

    def bad(why):
        raise Violation("READS_INCONSISTENT", "%s :: %s" % (label, why))
    sc = bpy.context.scene
    si = F("get_scene_info")
    ag = F("get_active_groups")
    for name, rd in (("get_scene_info", si), ("get_active_groups", ag)):
        check_reply(name, rd, name)
        if rd["status"] != "success":
            bad("%s refused: %s" % (name, rd.get("message")))
    harvest(si)
    harvest(ag)
    if si["scene"]["name"] != sc.name:
        bad("scene name")
    if (si["scene"]["frame_start"], si["scene"]["frame_end"], si["scene"]["frame_current"]) != (
            sc.frame_start, sc.frame_end, sc.frame_current):
        bad("frame range")
    want = sorted((o.name, o.type) for o in sc.objects)
    got = sorted((o["name"], o["type"]) for o in si["objects"])
    if want != got or si["object_count"] != len(want):
        bad("objects %s vs bpy %s" % (got[:6], want[:6]))
    bgroups = [(g.uuid, g.name, g.object_type) for g in grp.iterate_active_object_groups(sc)]
    if [(g["uuid"], g["name"], g["object_type"]) for g in si["groups"]] != bgroups:
        bad("get_scene_info groups differ from bpy")
    if [(g["uuid"], g["name"], g["object_type"]) for g in ag["groups"]] != bgroups:
        bad("get_active_groups differ from bpy")
    if si["group_count"] != len(bgroups) or ag["group_count"] != len(bgroups):
        bad("group_count")
    getobj = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
    for g in ag["groups"]:
        one = F("get_group", {"group_uuid": g["uuid"]})
        if one.get("status") != "success":
            bad("get_group does not resolve the listed uuid %s: %s" % (g["uuid"], one.get("message")))
        if json.dumps(jsonable(one["group"]), sort_keys=True) != json.dumps(jsonable(g), sort_keys=True):
            bad("get_group differs from get_active_groups for %s" % g["name"])
        go = F("get_group_objects", {"group_uuid": g["uuid"]})
        if go.get("status") != "success":
            bad("get_group_objects refused a listed group: %s" % go.get("message"))
        if [o["name"] for o in go["objects"]] != [a["name"] for a in g["assigned_objects"]]:
            bad("get_group_objects names differ for %s" % g["name"])
        for a, item in zip(g["assigned_objects"], grp.get_group_by_uuid(sc, g["uuid"]).assigned_objects):
            real = getobj.resolve_assigned(item)
            if bool(a["missing"]) != (real is None):
                bad("missing flag of %s in %s is %r, bpy resolves %r" % (a["name"], g["name"], a["missing"], real))
            if not a["missing"] and a["uuid"] and getobj.get_object_by_uuid(a["uuid"]) is None:
                bad("object uuid %s of %s does not resolve" % (a["uuid"], a["name"]))
        pins = F("list_pins", {"group_uuid": g["uuid"]})
        check_reply("list_pins", pins, "list_pins")
        if pins["status"] == "success":
            harvest(pins)
            if pins["pin_count"] != len(pins["pins"]) or g["pin_count"] != pins["pin_count"]:
                bad("pin counts of %s: group says %s, list_pins %s/%s" % (g["name"], g["pin_count"], pins["pin_count"], len(pins["pins"])))
    for o in sc.objects:
        if o.type != "MESH" or o.mode != "OBJECT" or o.library is not None:
            continue
        rd = F("list_vertex_groups", {"object_name": o.name})
        check_reply("list_vertex_groups", rd, "list_vertex_groups")
        if rd["status"] != "success":
            continue
        have = [(v.name, v.index) for v in o.vertex_groups]
        if [(v["name"], v["index"]) for v in rd["vertex_groups"]] != have:
            bad("list_vertex_groups of %s differs from bpy" % o.name)
        if rd["mesh_vertex_count"] != len(o.data.vertices):
            bad("mesh_vertex_count of %s" % o.name)
        counts = {}
        for v in o.data.vertices:
            for ge in v.groups:
                counts[ge.group] = counts.get(ge.group, 0) + 1
        for v in rd["vertex_groups"]:
            if v["vertex_count"] != counts.get(v["index"], 0):
                bad("vertex_count of %s::%s is %s, bpy %s" % (o.name, v["name"], v["vertex_count"], counts.get(v["index"], 0)))


def check_curve_reads(label):
    """A curve or hair object edited straight through bpy reads as it is."""
    F = lambda t, a=None: REG[t]["func"](a or {})
    for o in bpy.context.scene.objects:
        # A linked copy shares a local object's name, and a name reads the local one.
        if o.type not in ("CURVE", "CURVES") or o.mode != "OBJECT" or o.library is not None:
            continue
        if o.type == "CURVES":
            npts = len(o.data.points)
        else:
            npts = sum(len(sp.bezier_points) if sp.type == "BEZIER" else len(sp.points) for sp in o.data.splines)
        rd = F("get_object_vertices", {"object_name": o.name, "limit": 1})
        check_reply("get_object_vertices", rd, "get_object_vertices")
        if rd["status"] == "success" and rd.get("count") != npts:
            raise Violation("READS_INCONSISTENT", "%s :: get_object_vertices count of %s is %s, bpy has %s points" % (
                label, o.name, rd.get("count"), npts))


def read_all_checked(label):
    """Every read-only tool, at its fixture arguments: none raises, none
    leaks, all are JSON."""
    out = read_everything()
    for name, rd in out.items():
        if isinstance(rd, dict) and rd.get("status") == "RAISED":
            raise Violation("RAISED", "%s: %s" % (name, rd.get("message")))
        if isinstance(rd, dict) and rd.get("status") == "error" and LEAK_RE.search(str(rd.get("message", ""))):
            raise Violation("LEAK", "%s :: %s" % (name, str(rd.get("message"))[:300]))
    return out


def action_fcurve_list(act):
    out = []
    for layer in act.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                out += list(bag.fcurves)
    return out


# ------------------------------------------------------------ the encoder
_CRASH = ("KeyError", "IndexError", "AttributeError", "TypeError", "ReferenceError", "ZeroDivisionError",
          "AssertionError", "OverflowError", "UnicodeError", "UnicodeEncodeError", "UnicodeDecodeError",
          "UnboundLocalError", "NameError", "StopIteration", "RecursionError", "MemoryError")


def keyed_filter():
    """A predicate on a change string: whether it is a keyed slider's value.
    Blender re-evaluates those on any frame change, which a refused tool
    that steps frames before it refuses (resolve_intersections) causes too."""
    keyed = set()
    for act in bpy.data.actions:
        for fc in action_fcurve_list(act):
            parts = fc.data_path.split(".")
            keyed.add((parts[-2] if len(parts) > 1 else "", parts[-1]))
    def is_keyed(change):
        path = change.split(":")[0]
        parts = [re.sub(r"\[\d+\]$", "", x) for x in path.split("/") if x]
        return len(parts) >= 2 and (parts[-2], parts[-1]) in keyed
    return is_keyed


def check_encoder(label, run):
    SEQSTAT["encoder_checks"] += 1
    ui = __import__(pkg + ".ui.solver", fromlist=["x"])
    enc = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    snapshot()
    before = snapshot()
    ctx = bpy.context
    # Transfer's own order: it encodes only a scene these checks accept.
    refused = ""
    for name in ("_check_uuid_consistency", "_check_merge_pairs_stitch"):
        try:
            refused = refused or getattr(ui, name)(ctx)
        except Exception as e:
            raise Violation("ENCODER_CRASH", "%s raised %s: %s (%s)" % (name, type(e).__name__, str(e)[:200], label))
    err = None
    if not refused:
        try:
            enc.prepare_upload(ctx)
        except Exception as e:
            err = e
    after = snapshot()
    # The encode records what it sent (the hashes a later Run compares), and
    # its frame steps re-evaluate every keyed slider: a slider whose last write
    # was at a frame other than the current one (set_group_material_keyframe,
    # a paste, a conversion of the old list) reads that value until then, and
    # the curve's value after. That is Blender's animation evaluation, kept as
    # a product question in the pass report, so a keyed slider is not judged.
    is_keyed = keyed_filter()
    # A pin keyframe animates the vertices it pins (fcurves on the mesh's
    # vertices[i].co), so every frame step puts those back where the curve
    # says: a position an edit moved is overwritten by the encoder's frame
    # steps, as by any frame change.
    animated = {"/objects/%s/mesh/v" % o.name for o in bpy.data.objects
                if o.type == "MESH" and o.data.animation_data is not None
                and o.data.animation_data.action is not None
                and any(fc.data_path.startswith("vertices[")
                        for fc in action_fcurve_list(o.data.animation_data.action))}
    c = [x for x in changes(before, after)
         if "/addon/state/pending_" not in x and not is_keyed(x)
         and x.split(":")[0] not in animated]
    if c:
        raise Violation("ENCODER_WROTE", "%s :: %s" % (label, c[:4]))
    if err is not None and (type(err).__name__ in _CRASH):
        raise Violation("ENCODER_CRASH", "%s: %s: %s" % (label, type(err).__name__, str(err)[:300]))
    zd = zero_directions()
    if zd and err is None and not refused:
        raise Violation("ENCODER_ACCEPTED_ZERO_DIRECTION", "%s :: %s" % (label, zd[:3]))
    run["cur"] = after


# ------------------------------------------------------------ server and HTTP
def server_start():
    if SERVER["on"]:
        return
    port = mcp_alloc_free_port()
    actual, mod = mcp_start_server(pkg, port)
    SERVER.update(on=True, port=actual, mod=mod)


def server_stop():
    if not SERVER["on"]:
        return
    mod = __import__(pkg + ".mcp.mcp_server", fromlist=["stop_mcp_server"])
    mod.stop_mcp_server()
    SERVER["on"] = False


def server_url():
    return "http://127.0.0.1:%d/mcp" % SERVER["port"]


def http_call(tool, args, before):
    """The call over HTTP: returns the tool's payload (or None for a call the
    transport refused as a protocol error, after checking that wrote nothing)."""
    SEQSTAT["http_calls"] += 1
    env, resp = mcp_call(pkg, server_url(), "tools/call", {"name": tool, "arguments": args},
                         timeout=float(SLOW_SECONDS.get(tool, 30.0)))  # an in-line call holds Blender for what its docstring says
    st = resp.get("status")
    if st is None or st == -1 or (isinstance(st, int) and st >= 500):
        raise Violation("HTTP_STATUS", "%s over HTTP answered %r %r" % (tool, st, str(resp.get("error"))[:120]))
    if "error" in env:
        after = snapshot()
        if changes(before, after):
            raise Violation("HTTP_ERROR_WROTE", "%s: protocol error %s but state changed" % (tool, str(env["error"])[:200]))
        if LEAK_RE.search(json.dumps(env["error"])):
            raise Violation("LEAK", "%s: protocol error %s" % (tool, str(env["error"])[:300]))
        return None
    payload = mcp_tool_payload(env)
    res = env.get("result") or {}
    if isinstance(payload, dict) and payload.get("status") in ("success", "error"):
        if bool(res.get("isError")) != (payload["status"] == "error"):
            raise Violation("HTTP_ISERROR", "%s: isError %r vs status %r" % (tool, res.get("isError"), payload["status"]))
    return payload


def check_stopped_refuses():
    resp = mcp_post("http://127.0.0.1:%d/mcp" % SERVER["port"], *mcp_build("tools/list", {}), timeout=3.0)
    if resp.get("status") not in (-1, 503):
        raise Violation("HTTP_STOPPED", "a stopped server answered %r" % (resp.get("status"),))


def queued_stop(run):
    """A tools/call that reached the server and waits in its queue when the
    server stops gets one protocol error, never an isError result, and never
    ran (the add-on is unchanged)."""
    tm = __import__(pkg + ".mcp.task_system", fromlist=["x"])
    before = snapshot()
    body, headers = mcp_build("tools/call", {"name": "create_group", "arguments": {"name": "queuedq", "type": "SHELL"}}, request_id=7)
    box = {}

    def worker():
        box["resp"] = mcp_post(server_url(), body, headers, timeout=25.0)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    # Wait (without pumping) until the request is in the queue.
    deadline = time.time() + 5.0
    queued = False
    while time.time() < deadline:
        if _queued_count():
            queued = True
            break
        time.sleep(0.002)
    server_stop()
    t.join(timeout=15.0)
    resp = box.get("resp") or {}
    run["cur"] = None
    after = snapshot()
    if not queued:
        return
    if changes(before, after):
        raise Violation("HTTP_QUEUED_RAN", "a call queued at stop changed the state: %s" % changes(before, after)[:3])
    try:
        env = json.loads(resp.get("body") or "{}")
    except Exception:
        env = {}
    if "error" not in env:
        raise Violation("HTTP_QUEUED_REPLY", "a call queued at stop got %r %s" % (resp.get("status"), str(resp.get("body"))[:200]))


# ------------------------------------------------------------ the long jobs, across the steps around them
JOB_KEYS = {"bake": "bake", "static_deformation_capture": "capture", "pin_deformation_capture": "capture",
            "resolve_intersections": "resolve"}


def build_jobs_extra():
    """A STATIC grid whose shape key animates, a shell with a pin hooked to a
    moving empty: the two captures start on them, and a bake of what a
    capture recorded. The capture spans several timer ticks."""
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, 40
    v, f = grid_geom(24)
    g = mesh_obj("JGround", v, [], f, loc=(3, 3, 0))
    g.shape_key_add(name="Basis")
    lift = g.shape_key_add(name="Lift")
    for p in lift.data:
        p.co.z += 0.5
    for fr, val in ((1, 0.0), (40, 1.0)):
        lift.value = val
        lift.keyframe_insert("value", frame=fr)
    v2, f2 = grid_geom(3)
    sh = mesh_obj("JSheet", v2, [], f2, loc=(3, -3, 0))
    sh.vertex_groups.new(name="JPin").add([0, 1], 1.0, "REPLACE")
    mover = bpy.data.objects.new("JMover", None)
    sc.collection.objects.link(mover)
    hook = sh.modifiers.new("JHook", "HOOK")
    hook.object = mover
    hook.vertex_group = "JPin"
    for fr, z in ((1, 0.0), (40, 0.3)):
        mover.location = (0, 0, z)
        mover.keyframe_insert("location", frame=fr)
    sc.frame_set(1)
    for key, name, typ in (("jstatic", "jstatic", "STATIC"), ("jpin", "jpin", "SHELL")):
        CTX[key] = T("create_group", name=name, type=typ).get("group_uuid")
    T("add_objects_to_group", group_uuid=CTX["jstatic"], object_names=["JGround"])
    T("add_objects_to_group", group_uuid=CTX["jpin"], object_names=["JSheet"])
    T("add_pin_vertex_group", group_uuid=CTX["jpin"], vertex_group_identifier="JSheet::JPin")
    for rec in (("capture_static_deformation", {"group_uuid": "@jstatic", "object_name": "JGround"}),
                ("capture_pin_deformation", {"group_uuid": "@jpin", "vertex_group_identifier": "JSheet::JPin"}),
                ("bake_group_animation", {"group_uuid": "@jstatic", "object_name": "JGround"}),
                ("recapture_all_deformations", {}), ("bake_all_animation", {}),
                ("abort_bake", {}), ("abort_static_deformation_capture", {}), ("abort_pin_deformation_capture", {})):
        for _ in range(4):
            CORPUS.append(rec)


def modal_job_ids():
    return sorted(op.bl_idname for w in bpy.context.window_manager.windows for op in w.modal_operators
                  if op is not None and any(x in op.bl_idname for x in ("bake", "capture", "resolve")))


def job_state():
    st = REG["get_modal_job_status"]["func"]({})
    return st


def check_jobs(run, label, final=False):
    st = job_state()
    check_reply("get_modal_job_status", st, "get_modal_job_status")
    if st.get("status") != "success":
        raise Violation("JOB_STATUS", "%s :: get_modal_job_status refused: %s" % (label, st.get("message")))
    J = run.setdefault("jobs", {"prev": {}, "since": {}, "switched": set(), "aborted": set()})
    jobs = {j["job"]: j for j in st["jobs"]}
    running = [j["job"] for j in st["jobs"] if j["running"]]
    if st["running_jobs"] != running or bool(st["any_running"]) != bool(running):
        raise Violation("JOB_STATUS", "%s :: running_jobs %r any_running %r vs the per-job entries %r" % (
            label, st["running_jobs"], st["any_running"], running))
    for j in st["jobs"]:
        if not j["running"]:
            if j["abort_requested"] or any(j[k] is not None for k in ("frames_done", "frames_total", "item_count", "status_line")):
                raise Violation("JOB_STATUS", "%s :: %s is not running but reports %r" % (label, j["job"], j))
        else:
            if j["frames_total"] is not None and j["frames_done"] is not None and j["job"] != "resolve_intersections" \
                    and not (0 <= j["frames_done"] <= j["frames_total"]):
                raise Violation("JOB_STATUS", "%s :: %s progress %r of %r" % (label, j["job"], j["frames_done"], j["frames_total"]))
    modal = modal_job_ids()
    if bool(modal) != bool(running):
        raise Violation("JOB_STATUS", "%s :: the status says running=%s, Blender's modal operators are %s" % (label, running, modal))
    if SEQ.get("joblog"):
        with open(SEQ["joblog"], "a") as jf:
            jf.write(json.dumps({"label": label, "t": round(time.time() % 10000, 2), "running": running,
                                 "modal": [op.bl_idname for w in bpy.context.window_manager.windows for op in w.modal_operators if op is not None],
                                 "outcomes": st["last_outcomes"]}, default=str) + "\n")
    if final:
        return st
    now = set(running)
    prev = J["prev"]
    t = time.time()
    for job in now:
        J.setdefault("start_scene", {}).setdefault(job, bpy.context.scene.name)
        J["since"].setdefault(job, t)
        if t - J["since"][job] > 150.0:
            raise Violation("JOB_STUCK", "%s :: %s has been running for %d s" % (label, job, t - J["since"][job]))
        if job in st["last_outcomes"] and job not in prev and not run.get("recapture"):
            raise Violation("JOB_STALE_OUTCOME", "%s :: %s runs and still reports the outcome of the last run: %r" % (label, job, st["last_outcomes"][job]))
    chained = [i for i in modal if "recapture" in i]
    if chained:
        J["recap_open"] = True
    elif J.get("recap_open"):
        J["recap_open"] = False
        if "recapture_all_deformations" not in st["last_outcomes"] and not run.get("job_reset") and not J["aborted"]:
            raise Violation("JOB_NO_OUTCOME", "%s :: Re-capture All ended with no outcome (%r; recent %s)" % (
                label, st["last_outcomes"], run.get("recent")))
    for job in (set(prev) - now) if not chained else ():
        J["since"].pop(job, None)
        # A Re-capture All reports its captures under its own name.
        reported = job in st["last_outcomes"] or "recapture_all_deformations" in st["last_outcomes"]
        if not reported and not run.get("job_reset") and job not in J["aborted"]:
            raise Violation("JOB_NO_OUTCOME", "%s :: %s ended with no outcome (%r; recent %s)" % (
                label, job, st["last_outcomes"], run.get("recent")))
        # The context scene follows the window's only on the next event, so a
        # switch counts when the context scene is another than the job began on.
        if job in J["switched"] and JOB_KEYS.get(job) == "capture" and job in st["last_outcomes"] \
                and bpy.context.scene.name != J.get("start_scene", {}).get(job) \
                and st["last_outcomes"][job].get("level") != "ERROR" and job not in J["aborted"]:  # [scene left]
            raise Violation("JOB_SCENE_SWITCH", "%s :: a capture whose scene was left ended %r" % (label, st["last_outcomes"][job]))
        J["switched"].discard(job)
        J["aborted"].discard(job)
        J.get("start_scene", {}).pop(job, None)
    J["prev"] = {j: True for j in now}
    run["job_reset"] = False
    J["aborted"] -= {j for j in J["aborted"] if j not in now} if not chained else set()
    return st


def drain_jobs(run, label):
    """Let every running job end by itself (ticks), within a bound."""
    t0 = time.time()
    while job_state().get("any_running") and time.time() - t0 < 90.0:
        yield
        time.sleep(0.05)
    check_jobs(run, label)
    if job_state().get("any_running"):
        raise Violation("JOB_STUCK", "%s :: a job still runs after 90 s" % label)
    run["cur"] = None


# ------------------------------------------------------------ several clients at once
LEGACY_V = "2025-11-25"


def _count_fds():
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return None


# ``n`` holders keep the pump from starting a tick; ``ticking`` says one is in
# flight. A tick takes the calls queued when it began and, when a cancellation
# empties a place ahead of it, one posted after (a count, not the ids), so a call
# seen "queued" while a tick ran may start before its cancel arrives. A holder
# therefore waits for the tick in flight to end before it posts what it will
# cancel.
PUMP_HOLD = {"n": 0, "ticking": False, "lock": threading.Lock()}


def _queued_count():
    tm = __import__(pkg + ".mcp.task_system", fromlist=["x"])
    with tm._mcp_lock:
        return len(tm._mcp_task_queue)


def _queued_with(text):
    """Whether a queued task names *text* (its arguments carry it)."""
    tm = __import__(pkg + ".mcp.task_system", fromlist=["x"])
    with tm._mcp_lock:
        return any(text in repr(t.get("args")) for t in tm._mcp_task_queue)


def _hold_pump(on):
    with PUMP_HOLD["lock"]:
        PUMP_HOLD["n"] += 1 if on else -1
    if on:
        end = time.time() + 120.0
        while PUMP_HOLD["ticking"] and time.time() < end:
            time.sleep(0.001)
        if PUMP_HOLD["ticking"]:
            raise Violation("CONC_HANG", "a pump tick has not ended in 120 s")


def _pump_until(threads, timeout):
    tm = __import__(pkg + ".mcp.task_system", fromlist=["process_mcp_tasks"])
    end = time.time() + timeout
    while any(t.is_alive() for t in threads) and time.time() < end:
        with PUMP_HOLD["lock"]:
            tick = PUMP_HOLD["n"] <= 0
            PUMP_HOLD["ticking"] = tick
        if tick:
            try:
                tm.process_mcp_tasks()
            finally:
                PUMP_HOLD["ticking"] = False
        time.sleep(0.005)
    return [t for t in threads if t.is_alive()]


def _legacy_build(method, params, rid, session=None):
    body, headers = mcp_build(method, params, request_id=rid, version=LEGACY_V, meta=False)
    if session:
        headers["Mcp-Session-Id"] = session
    return body, headers


def _legacy_init(url, rid):
    body, headers = _legacy_build("initialize", {"protocolVersion": LEGACY_V, "capabilities": {},
                                                  "clientInfo": {"name": "seqfuzz", "version": "0"}}, rid)
    headers.pop("MCP-Protocol-Version", None)
    resp = mcp_post(url, body, headers, timeout=20.0)
    sid = {k.lower(): v for k, v in resp.get("headers", {}).items()}.get("mcp-session-id")
    return resp, sid


def _raw_stream(port, method, headers, body_bytes, holder, stop):
    """Open a long-lived stream on a raw socket, read until stop is set, keep
    what arrived in holder."""
    lines = ["%s /mcp HTTP/1.1" % method, "Host: 127.0.0.1:%d" % port, "Content-Length: %d" % len(body_bytes)]
    lines += ["%s: %s" % kv for kv in headers.items()]
    data = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body_bytes
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.2)
    holder["data"] = b""
    holder["closed_by_server"] = False
    try:
        sock.connect(("127.0.0.1", port))
        sock.sendall(data)
        end = time.time() + 40.0
        while time.time() < end:
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                if stop.is_set():
                    break
                continue
            if not chunk:
                holder["closed_by_server"] = True
                break
            holder["data"] += chunk
    except Exception as e:
        holder["error"] = "%s: %s" % (type(e).__name__, e)
    finally:
        try:
            sock.close()
        except Exception:
            pass


def _reply_code_of(raw):
    head = raw.split(b"\r\n", 1)[0].decode("latin-1")
    parts = head.split(" ")
    return int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else -1


def _quiesce(base_threads, base_fds, label, wait=8.0):
    """Threads and descriptors of the episode are given back."""
    tm = __import__(pkg + ".mcp.task_system", fromlist=["process_mcp_tasks"])
    end = time.time() + wait
    while time.time() < end:
        tm.process_mcp_tasks()
        n, f = threading.active_count(), _count_fds()
        if n <= base_threads and (f is None or base_fds is None or f <= base_fds + 1):
            return
        time.sleep(0.05)
    n, f = threading.active_count(), _count_fds()
    names = sorted(t.name for t in threading.enumerate())[:12]
    raise Violation("CONC_LEAK", "%s: threads %d (was %d), fds %s (was %s) %s" % (label, n, base_threads, f, base_fds, names))


def concurrent_episode(run, s):
    """Several clients at once on the running server: modern stateless calls,
    legacy sessions, a cancellation, a client that drops its connection mid
    call, and open event streams. Every call is answered once, to its own
    caller, nothing hangs, and the threads and descriptors come back."""
    if not SERVER["on"]:
        return
    rng = random.Random(s["seed"])
    url, port = server_url(), SERVER["port"]
    sess_mod = __import__(pkg + ".mcp.sessions", fromlist=["x"])
    sub_mod = __import__(pkg + ".mcp.subscriptions", fromlist=["x"])
    tag = "cc%d" % s["seed"]
    before = snapshot()
    base_threads, base_fds = threading.active_count(), _count_fds()
    log = []
    lock = threading.Lock()
    stop = threading.Event()
    cancelled_queued = set()  # create_group calls cancelled while queued: never ran
    cancel_info = {}
    created_ok = []          # names of create_group the server answered success
    maybe = set()            # names whose call was cancelled or dropped: ran 0 or 1 times
    holders = []
    cthreads, sthreads = [], []
    reads = [("get_scene_info", {}), ("get_active_groups", {}), ("list_merge_pairs", {}), ("get_modal_job_status", {}),
             ("list_invisible_colliders", {}), ("get_scene_parameters", {})]

    def note(**kw):
        with lock:
            log.append(kw)

    def call(client, k, tool, args, session=None, legacy=False):
        rid = "%s-c%d-%d" % (tag, client, k)
        if legacy:
            body, headers = _legacy_build("tools/call", {"name": tool, "arguments": args}, rid, session)
        else:
            body, headers = mcp_build("tools/call", {"name": tool, "arguments": args}, request_id=rid)
        resp = mcp_post(url, body, headers, timeout=30.0)
        env = mcp_parse(resp)
        note(client=client, rid=rid, tool=tool, args=args, status=resp.get("status"), env=env, body=resp.get("body", ""))
        if tool == "create_group":
            pl = mcp_tool_payload(env) if "result" in env else {}
            if pl.get("status") == "success":
                with lock:
                    created_ok.append(args["name"])

    def client_main(c, plan):
        try:
            session = None
            for k, op in enumerate(plan):
                kind = op[0]
                if kind == "modern":
                    call(c, k, op[1], op[2])
                elif kind == "init":
                    resp, session = _legacy_init(url, "%s-c%d-%d" % (tag, c, k))
                    env = mcp_parse(resp)
                    note(client=c, rid="%s-c%d-%d" % (tag, c, k), tool="initialize", status=resp.get("status"), env=env, body=resp.get("body", ""))
                elif kind == "legacy" and session:
                    call(c, k, op[1], op[2], session=session, legacy=True)
                elif kind == "cancel" and session:
                    name = op[2]["name"]
                    rid = "%s-c%d-%d" % (tag, c, k)
                    body, headers = _legacy_build("tools/call", {"name": "create_group", "arguments": op[2]}, rid, session)
                    got = {}
                    _hold_pump(True)
                    try:
                        th = threading.Thread(target=lambda: got.update(r=mcp_post(url, body, headers, timeout=20.0)), daemon=True)
                        th.start()
                        t_end = time.time() + 3.0
                        while time.time() < t_end and not _queued_with(name):
                            time.sleep(0.002)
                        was_queued = _queued_with(name)
                        cb, ch = _legacy_build("notifications/cancelled", {"requestId": rid, "reason": "fuzz"}, None, session)
                        cr = mcp_post(url, cb, ch, timeout=10.0)
                        still_queued = _queued_with(name)
                        cancel_info[name] = "queued=%s cancel=%s/%s still_queued=%s" % (was_queued, cr.get("status"), str(cr.get("body"))[:80], still_queued)
                    finally:
                        _hold_pump(False)
                    th.join(25.0)
                    r = got.get("r") or {}
                    if was_queued and cr.get("status") == 202:
                        cancelled_queued.add(name)
                        SEQSTAT["conc_cancel_queued"] = SEQSTAT.get("conc_cancel_queued", 0) + 1
                        if "result" in mcp_parse(r):
                            note(client=c, rid=rid + "-cx", tool="client", status=-1, env={}, body="",
                                 error="a call cancelled while queued still answered with a result: %s" % str(r.get("body"))[:200])
                    else:
                        maybe.add(name)
                    note(client=c, rid=rid + "-cancel", tool="cancel", status=cr.get("status"), env={}, body=cr.get("body", ""))
                elif kind == "drop":
                    name = op[2]["name"]
                    maybe.add(name)
                    use_legacy = bool(session) and op[1] == "legacy"
                    rid = "%s-c%d-%d" % (tag, c, k)
                    if use_legacy:
                        body, headers = _legacy_build("tools/call", {"name": "create_group", "arguments": op[2]}, rid, session)
                    else:
                        body, headers = mcp_build("tools/call", {"name": "create_group", "arguments": op[2]}, request_id=rid)
                    payload = json.dumps(body).encode("utf-8")
                    lines = ["POST /mcp HTTP/1.1", "Host: 127.0.0.1:%d" % port, "Content-Length: %d" % len(payload), "Connection: close"]
                    lines += ["%s: %s" % kv for kv in headers.items()]
                    sk = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    try:
                        sk.connect(("127.0.0.1", port))
                        sk.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + payload)
                    finally:
                        sk.close()
                    note(client=c, rid=rid, tool="drop", status=None, env={}, body="")
                elif kind == "listen":
                    h = {}
                    holders.append(("listen", h))
                    b, hd = mcp_build("subscriptions/listen", {"notifications": {}}, request_id="%s-c%d-%d" % (tag, c, k))
                    hd["Accept"] = "application/json, text/event-stream"
                    th = threading.Thread(target=_raw_stream, args=(port, "POST", hd, json.dumps(b).encode(), h, stop), daemon=True)
                    th.start()
                    sthreads.append(th)
                elif kind == "getstream" and session:
                    h = {}
                    holders.append(("get", h))
                    hd = {"Accept": "text/event-stream", "MCP-Protocol-Version": LEGACY_V, "Mcp-Session-Id": session}
                    th = threading.Thread(target=_raw_stream, args=(port, "GET", hd, b"", h, stop), daemon=True)
                    th.start()
                    sthreads.append(th)
        except Exception as e:
            note(client=c, rid=None, tool="client", status=-1, env={}, body="", error=traceback.format_exc()[-400:])

    n_clients = s.get("clients", 4)
    for c in range(n_clients):
        plan = []
        mode = rng.choice(["modern", "legacy", "legacy", "mixed"])
        if mode != "modern":
            plan.append(("init",))
        for k in range(rng.randint(2, 6)):
            x = rng.random()
            if x < 0.45:
                t, a = rng.choice(reads)
                plan.append((("legacy" if mode != "modern" and rng.random() < 0.7 else "modern"), t, a))
            elif x < 0.75:
                nm = "%s_%d_%d" % (tag, c, k)
                plan.append((("legacy" if mode != "modern" and rng.random() < 0.6 else "modern"), "create_group", {"name": nm, "type": "SHELL"}))
            elif x < 0.83 and mode != "modern":
                plan.append(("cancel", "create_group", {"name": "%s_x%d_%d" % (tag, c, k), "type": "SOLID"}))
            elif x < 0.90:
                plan.append(("drop", rng.choice(["legacy", "modern"]), {"name": "%s_d%d_%d" % (tag, c, k), "type": "SHELL"}))
            elif x < 0.95:
                plan.append(("listen",))
            elif mode != "modern":
                plan.append(("getstream",))
        th = threading.Thread(target=client_main, args=(c, plan), daemon=True)
        th.start()
        cthreads.append(th)
    # the clients that hold streams finish their plans at once; the streams stay up
    alive = _pump_until(cthreads, 40.0)
    if alive:
        raise Violation("CONC_HANG", "%d client threads still waiting after 40 s: %s" % (len(alive), [t.name for t in alive]))
    # Streams open now are counted, then released.
    open_n = len(holders)
    stop.set()
    alive = _pump_until(sthreads, 15.0)
    if alive:
        raise Violation("CONC_HANG", "%d stream threads did not end within 15 s of the clients closing them" % len(alive))
    run["cur"] = None
    # every answer belongs to its caller, once
    seen = {}
    for e in log:
        rid = e.get("rid")
        if e.get("error"):
            raise Violation("CONC_CLIENT_ERROR", e["error"])
        if rid is None or e["tool"] in ("drop", "cancel"):
            continue
        seen[rid] = seen.get(rid, 0) + 1
        st = e.get("status")
        env = e.get("env") or {}
        if e.get("cancelled"):
            if env and env.get("id") not in (rid, None):
                raise Violation("CONC_WRONG_ID", "a cancelled call %s was answered with id %r" % (rid, env.get("id")))
            continue
        if st is None or st == -1 or (isinstance(st, int) and st >= 500):
            raise Violation("CONC_STATUS", "%s %s answered %r %s" % (e["tool"], rid, st, str(e.get("body"))[:200]))
        if env.get("id") != rid:
            raise Violation("CONC_WRONG_ID", "%s sent id %s, the reply carries %r (%s)" % (e["tool"], rid, env.get("id"), str(e.get("body"))[:200]))
        if "result" in env and e["tool"] not in ("initialize",):
            pl = mcp_tool_payload(env)
            if e["tool"] == "get_scene_info" and isinstance(pl, dict) and pl.get("status") == "success":
                if pl["scene"]["name"] != bpy.context.scene.name:
                    raise Violation("CONC_WRONG_STATE", "get_scene_info reports scene %r, the window shows %r" % (pl["scene"]["name"], bpy.context.scene.name))
        if "error" in env and "result" in env:
            raise Violation("CONC_BOTH", "reply carries both result and error: %s" % rid)
    for rid, n in seen.items():
        if n != 1:
            raise Violation("CONC_TWICE", "%s was answered %d times" % (rid, n))
    # streams: a listen stream is acknowledged, a GET stream answers 200
    for kind, h in holders:
        raw = h.get("data", b"")
        if not raw:
            if h.get("error"):
                raise Violation("CONC_STREAM", "%s stream failed: %s" % (kind, h["error"]))
            continue
        if _reply_code_of(raw) not in (200, 503):
            raise Violation("CONC_STREAM", "%s stream answered %r" % (kind, raw[:120]))
    # exactly once
    names = [g.name for sc in bpy.data.scenes for g in grp.iterate_active_object_groups(sc) if g.name.startswith(tag)]
    for nm in set(names):
        if names.count(nm) != 1:
            raise Violation("CONC_TWICE", "group %s exists %d times: a call ran more than once" % (nm, names.count(nm)))
    missing = [nm for nm in created_ok if nm not in names]
    if missing:
        raise Violation("CONC_LOST", "answered success but the group is missing: %s" % missing[:3])
    ran = [nm for nm in names if nm in cancelled_queued]
    if ran:
        raise Violation("CONC_CANCEL_RAN", "a call cancelled while it waited in the queue ran anyway: %s :: %s" % (ran[:3], [cancel_info.get(x) for x in ran[:3]]))
    extra = [nm for nm in names if nm not in created_ok and nm not in maybe]
    if extra:
        raise Violation("CONC_GHOST", "groups no answered call made: %s" % extra[:3])
    if sub_mod._open_streams != 0:
        _quiesce(base_threads, base_fds, "streams", 5.0)
        if sub_mod._open_streams != 0:
            raise Violation("CONC_LEAK", "%d event stream slots still held" % sub_mod._open_streams)
    _quiesce(base_threads, base_fds, "episode of %d clients, %d streams" % (n_clients, open_n))
    # the server still answers
    env, resp = mcp_call(pkg, url, "tools/call", {"name": "get_scene_info", "arguments": {}}, request_id="after", timeout=20.0)
    if env.get("id") != "after" or "result" not in env:
        raise Violation("CONC_DEAD", "the server does not answer after the episode: %s" % str(resp.get("body"))[:200])
    SEQSTAT["conc_episodes"] = SEQSTAT.get("conc_episodes", 0) + 1
    SEQSTAT["conc_calls"] = SEQSTAT.get("conc_calls", 0) + len(log)
    SEQSTAT["conc_streams"] = SEQSTAT.get("conc_streams", 0) + open_n


def session_cap_episode(run, s):
    """The session table never grows past its bound: the least recently used
    idle session is ended, one with an open stream is not, and when every one
    holds a stream the new one is refused (503), not mis-served."""
    if not SERVER["on"]:
        return
    sm_ = __import__(pkg + ".mcp.sessions", fromlist=["x"])
    sub_mod = __import__(pkg + ".mcp.subscriptions", fromlist=["x"])
    url, port = server_url(), SERVER["port"]
    cap = s.get("cap", 6)
    saved = sm_._MAX_SESSIONS
    base_threads, base_fds = threading.active_count(), _count_fds()
    stop = threading.Event()
    threads, holders, sids = [], [], []
    sm_.clear_all_sessions()
    sm_._MAX_SESSIONS = cap
    try:
        def drive(fn):
            out = {}
            th = threading.Thread(target=lambda: out.update(r=fn()), daemon=True)
            th.start()
            if _pump_until([th], 20.0):
                raise Violation("CONC_HANG", "a session call did not answer in 20 s")
            return out.get("r")
        for i in range(cap + 3):
            resp, sid = drive(lambda: _legacy_init(url, "cap-%d" % i))
            if sid is None:
                raise Violation("SESSION_CAP", "initialize %d refused with idle sessions to evict: %s" % (i, str(resp.get("body"))[:200]))
            sids.append(sid)
        if len(sm_._sessions) > cap:
            raise Violation("SESSION_CAP", "the table holds %d sessions, the bound is %d" % (len(sm_._sessions), cap))
        gone = sids[:3]
        for sid in gone:
            b, h = _legacy_build("tools/list", {}, "cap-list", sid)
            r = drive(lambda: mcp_post(url, b, h, timeout=10.0))
            if r.get("status") != 404:
                raise Violation("SESSION_CAP", "an evicted session answered %r, not 404" % r.get("status"))
        live = sids[-cap:]
        # hold a GET stream on every live session: nothing is idle, so a new one is refused
        for sid in live:
            h = {}
            holders.append(h)
            hd = {"Accept": "text/event-stream", "MCP-Protocol-Version": LEGACY_V, "Mcp-Session-Id": sid}
            th = threading.Thread(target=_raw_stream, args=(port, "GET", hd, b"", h, stop), daemon=True)
            th.start()
            threads.append(th)
        end = time.time() + 5.0
        while time.time() < end and sub_mod._open_streams < cap:
            _pump_until([], 0.0)
            time.sleep(0.02)
        resp, sid = drive(lambda: _legacy_init(url, "cap-full"))
        if sid is not None or resp.get("status") != 503:
            raise Violation("SESSION_CAP", "with every session holding a stream a new one got %r %s" % (resp.get("status"), str(resp.get("body"))[:160]))
    finally:
        stop.set()
        _pump_until(threads, 15.0)
        sm_._MAX_SESSIONS = saved
        for sid in sids:
            sm_.delete_session(sid)
    run["cur"] = None
    _quiesce(base_threads, base_fds, "session cap episode")
    if sub_mod._open_streams != 0:
        raise Violation("CONC_LEAK", "%d event stream slots still held after the cap episode" % sub_mod._open_streams)
    SEQSTAT["cap_episodes"] = SEQSTAT.get("cap_episodes", 0) + 1


def stop_attached_episode(run, s):
    """The server stops with clients attached: streams end with a graceful
    result or a closed connection, a call waiting in the queue gets one
    protocol error and never ran, and nothing is left running."""
    if not SERVER["on"]:
        return
    tm = __import__(pkg + ".mcp.task_system", fromlist=["x"])
    sub_mod = __import__(pkg + ".mcp.subscriptions", fromlist=["x"])
    url, port = server_url(), SERVER["port"]
    base_threads, base_fds = threading.active_count(), _count_fds()
    before = snapshot()
    stop = threading.Event()
    holders, threads, boxes = [], [], []
    for i in range(s.get("streams", 3)):
        h = {}
        holders.append(h)
        b, hd = mcp_build("subscriptions/listen", {"notifications": {}}, request_id="sa-l%d" % i)
        hd["Accept"] = "application/json, text/event-stream"
        th = threading.Thread(target=_raw_stream, args=(port, "POST", hd, json.dumps(b).encode(), h, stop), daemon=True)
        th.start()
        threads.append(th)
    def worker(i):
        body, headers = mcp_build("tools/call", {"name": "create_group", "arguments": {"name": "sa_q%d" % i, "type": "SHELL"}}, request_id="sa-q%d" % i)
        boxes.append((i, mcp_post(url, body, headers, timeout=25.0)))
    # the streams are up before the calls queue
    end = time.time() + 5.0
    while time.time() < end and sub_mod._open_streams < s.get("streams", 3):
        tm.process_mcp_tasks()
        time.sleep(0.02)
    cthreads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(s.get("calls", 3))]
    _hold_pump(True)
    for t in cthreads:
        t.start()
    end = time.time() + 5.0
    while time.time() < end and _queued_count() < len(cthreads):
        time.sleep(0.002)
    SEQSTAT["stop_queued"] = SEQSTAT.get("stop_queued", 0) + (1 if _queued_count() else 0)
    server_stop()
    _hold_pump(False)
    alive = _pump_until(cthreads + threads, 20.0)
    run["cur"] = None
    if alive:
        stop.set()
        raise Violation("CONC_HANG", "%d clients still attached 20 s after the server stopped" % len(alive))
    stop.set()
    ran = [g.name for sc in bpy.data.scenes for g in grp.iterate_active_object_groups(sc) if g.name.startswith("sa_q")]
    answered = {i: r for i, r in boxes}
    for i, r in answered.items():
        env = mcp_parse(r)
        st = r.get("status")
        if "result" in env:
            if ("sa_q%d" % i) not in ran:
                raise Violation("CONC_LOST", "call sa-q%d answered with a result but did not run" % i)
        elif env.get("id") not in ("sa-q%d" % i, None) or (st not in (-1, 503, 200, 400, 500) and "error" not in env):
            raise Violation("CONC_STOP_REPLY", "call sa-q%d after stop: %r %s" % (i, st, str(r.get("body"))[:200]))
        if "error" in env and ("sa_q%d" % i) in ran:
            raise Violation("HTTP_QUEUED_RAN", "call sa-q%d got a protocol error but ran" % i)
    for h in holders:
        raw = h.get("data", b"")
        if raw and _reply_code_of(raw) == 200 and b"result" not in raw and not h.get("closed_by_server"):
            raise Violation("CONC_STREAM", "a listen stream was neither ended with a result nor closed at stop: %r" % raw[-160:])
    if sub_mod._open_streams != 0:
        _quiesce(base_threads, base_fds, "stop", 5.0)
        if sub_mod._open_streams != 0:
            raise Violation("CONC_LEAK", "%d stream slots still held after stop" % sub_mod._open_streams)
    _quiesce(base_threads, base_fds, "stop with clients attached")
    SEQSTAT["stop_attached"] = SEQSTAT.get("stop_attached", 0) + 1


# ------------------------------------------------------------ the run of one sequence
def build_start(kind):
    # Nothing of an earlier sequence stays: its saved files and captures would
    # be found beside this one's blend after a reload.
    if os.path.isdir(FUZZDIR):
        shutil.rmtree(FUZZDIR, ignore_errors=True)
    os.makedirs(FUZZDIR, exist_ok=True)
    reset_file()
    yield
    if kind in ("full", "jobs"):
        build_fixture()
        yield
        alias_all()
        if kind == "jobs":
            build_jobs_extra()
            yield
            alias_all()
    else:
        sc = bpy.context.scene
        v, f = grid_geom(4)
        mesh_obj("Cloth", v, [], f)
        mesh_obj("Cloth2", v, [], f, loc=(1, 0, 0))
        mesh_obj("Solid", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [], [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)], loc=(0, 0, 2))
        mesh_obj("Rod", [(0, 0, 0), (0.2, 0, 0), (0.4, 0, 0), (0.6, 0, 0)], [(0, 1), (1, 2), (2, 3)], [], loc=(0, 0, 3))
        fv, ff = grid_geom(2, 0.0)
        mesh_obj("Floor", fv, [], ff, loc=(0, 0, -1))
        s2 = bpy.data.scenes.new("Scene2")
        mesh_obj("Cloth3", v, [], f, scene=s2)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(FUZZDIR, "proj.blend"))
        CTX.clear()
        for key in ("shell", "shell2", "solid", "rod", "sand", "static", "pdrd", "rodc", "hair", "s2"):
            CTX[key] = "00000000-0000-4000-8000-0000000000%02d" % len(CTX)
        CTX["sc"] = sc.name


SEEDED = [False]


def seed_corpus():
    """The fuzzer's valid base call of every tool (on the full fixture), in
    recorded form, so a sequence starts from calls that are near accepted."""
    if SEEDED[0]:
        return
    SEEDED[0] = True
    for t in sorted(TOOLS):
        if t in SEQ_SKIP:
            continue
        try:
            a = base_args(t)
        except Exception:
            continue
        CORPUS.append((t, to_record(a)))


def settle_scene():
    """Blender evaluates a keyed property and an object's world matrix only
    on a frame change or a depsgraph update, so right after a direct edit or
    an undo they read what the last evaluation left, and a reload brings the
    evaluated values. Both sides of a compare are read after the same step
    the encoder takes, a frame change to the current frame."""
    win = bpy.context.window_manager.windows[0]
    shown = win.scene
    # An object of a scene nobody shows has no evaluated matrix after a load:
    # each scene is shown once.
    cleanup = __import__(pkg + ".ui.dynamics.group_ops", fromlist=["x"])._apply_cleanup
    migrate = __import__(pkg + ".core.compat.scene_dyn_params", fromlist=["x"]).convert_legacy_dyn_params
    for sc in list(bpy.data.scenes):
        win.scene = sc
        # What an open or an enable does once: the old scene-parameter list
        # becomes curves, and a group member that resolves to no object (its
        # UUID property gone) is dropped, which the add-on does from a timer.
        migrate(sc)
        cleanup()
        here = sc.frame_current
        # Setting the frame it is already on evaluates nothing.
        sc.frame_set(here + 1)
        sc.frame_set(here)
        bpy.context.view_layer.update()
    win.scene = shown


def _blank_names_settled(a, b):
    """An add-on enable names a group whose name is empty "Group N" (the
    panel shows it so anyway): make the before side say what the after does."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in a:
            if key not in b:
                continue
            x, y = a[key], b[key]
            if (x == "" and isinstance(y, str) and y.startswith("Group ")
                    and (key == "name" or key.endswith("_name"))):
                a[key] = y
            else:
                _blank_names_settled(x, y)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for x, y in zip(a, b):
            _blank_names_settled(x, y)


def read_compare(first, second, addon_cycle=False, jobs=()):
    """What differs between two read_everything() results, by tool. The
    console's own text block is not a datablock of the artist's: it is made
    when the first message is flushed, which a save or a load can bring.
    *jobs* ran at the first read and were ended before the second: a tool that
    said then that one is in progress has another answer now."""
    console_name = __import__(pkg + ".models.console", fromlist=["console"]).console.console_name
    lost = []
    for name in first:
        if name in READ_VOLATILE:
            continue
        a, b = first[name], second.get(name)
        if jobs and "in progress" in json.dumps(a) and "in progress" not in json.dumps(b):
            continue
        if name == "get_scene_info":
            # The file's own path is what a save as changes.
            a, b = [json.loads(json.dumps(x)) for x in (a, b)]
            for x in (a, b):
                if isinstance(x, dict):
                    x.pop("blend_file", None)
        if name == "get_connection_info":
            # The MCP server's own port and sockets are the running server's,
            # not the file's: a save and a load never move them, and the
            # restore after an add-on cycle is judged by SERVER_NOT_RESTORED.
            a, b = [json.loads(json.dumps(x)) for x in (a, b)]
            for x in (a, b):
                if isinstance(x, dict):
                    x.pop("mcp_server", None)
        if name == "get_force_field_settings":
            a, b = [json.loads(json.dumps(x)) for x in (a, b)]
            for x in (a, b):
                if isinstance(x, dict) and isinstance(x.get("available_texts"), list):
                    x["available_texts"] = [t for t in x["available_texts"] if t != console_name]
        if addon_cycle:
            a, b = [json.loads(json.dumps(x)) for x in (a, b)]
            _blank_names_settled(a, b)
        if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
            lost.append(name + ": " + "; ".join(diff(a, b, lim=4))[:300])
    return lost


def read_again(first, label, frame, jobs, addon_cycle=False):
    """read_all_checked() after a reload, and what it lost of *first*, read on *frame*. A
    capture or a bake of *jobs* had moved the scene to that frame and its end puts back the
    artist's, so the two are compared on the same one."""
    sc = bpy.context.scene
    now = sc.frame_current
    if not jobs or now == frame:
        second = read_all_checked(label)
        return second, read_compare(first, second, addon_cycle=addon_cycle, jobs=jobs)
    sc.frame_set(frame)
    lost = read_compare(first, read_all_checked(label), addon_cycle=addon_cycle, jobs=jobs)
    sc.frame_set(now)
    return read_all_checked(label), lost


def leave_edit_modes():
    """Leave every non-Object mode (writing Edit Mode's data back), in every
    scene: an object of a scene the window left is still in its mode. Returns
    [(scene name, object name, mode)] to enter again."""
    win = bpy.context.window_manager.windows[0]
    shown = win.scene
    modes = []
    seen = set()
    for sc in list(bpy.data.scenes):
        for o in list(sc.objects):
            if o.mode != "OBJECT" and o.name not in seen:
                seen.add(o.name)  # one object, one mode, whichever scene links it
                modes.append((sc.name, o.name, o.mode))
    for scn in sorted({m[0] for m in modes}):
        win.scene = bpy.data.scenes[scn]
        was_active = bpy.context.view_layer.objects.active
        for _skipped_scene, name, _mode in [m for m in modes if m[0] == scn]:
            o = bpy.data.objects.get(name)
            if o is None or o.mode == "OBJECT" or not _in_layer(o):
                continue
            bpy.context.view_layer.objects.active = o
            with w_window():
                bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.objects.active = was_active
    win.scene = shown
    left = [o.name for o in bpy.data.objects if o.mode != "OBJECT"]
    if left:
        raise Violation("DRIVER_EXCEPTION", "could not leave the mode of %s" % left[:3])
    return modes


def reenter_modes(modes):
    win = bpy.context.window_manager.windows[0]
    shown = win.scene
    for scn in sorted({m[0] for m in modes}):
        sc = bpy.data.scenes.get(scn)
        if sc is None:
            continue
        win.scene = sc
        was_active = bpy.context.view_layer.objects.active
        for _skipped_scene, name, mode in [m for m in modes if m[0] == scn]:
            o = bpy.data.objects.get(name)
            if o is None or not _in_layer(o):
                continue
            bpy.context.view_layer.objects.active = o
            with w_window():
                bpy.ops.object.mode_set(mode=mode)
        # The active object is the one the scene had; entering a mode on
        # the way must not move it (the reads a panel poll gives follow it).
        bpy.context.view_layer.objects.active = was_active
    win.scene = shown


def ctx_note(tag):
    if SEQ.get("joblog"):
        vl = bpy.context.view_layer
        w = bpy.context.window_manager.windows[0]
        with open(SEQ["joblog"], "a") as jf:
            jf.write(json.dumps({"ctx": tag, "scene": bpy.context.scene.name, "window_scene": w.scene.name,
                                 "active": vl.objects.active.name if vl.objects.active else None,
                                 "active_object": bpy.context.active_object.name if bpy.context.active_object else None,
                                 "mode": bpy.context.mode, "vl_scene": [vl.name]}) + "\n")


def do_reload(run, modes=()):
    snapshot()  # drains the console queue, which makes its text block
    settle_scene()
    ctx_note("reload-before-read")
    first, frame = read_all_checked("before reload"), bpy.context.scene.frame_current
    jobs_before = list(job_state().get("running_jobs") or [])
    shown_name = bpy.context.window_manager.windows[0].scene.name
    path = os.path.join(FUZZDIR, "seq.blend")
    with w_window():
        # Blender writes the last undo step's memory file when it has one, so
        # an edit made behind its back (a script's, without a step) would be
        # lost in the file: a user's edits each push a step.
        if not modes:
            bpy.ops.ed.undo_push(message="fuzz: before save")
    reenter_modes(modes)
    with w_window():
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)
    yield
    # The scene a window shows after a load is Blender's; the reads are judged on the one shown before.
    back = bpy.data.scenes.get(shown_name)
    if back is not None and bpy.context.window_manager.windows[0].scene is not back:
        bpy.context.window_manager.windows[0].scene = back
        yield
    if modes:
        # What a load leaves of the mode is Blender's; the reads are judged in Object Mode.
        leave_edit_modes()
        SEQSTAT["edit_reloads"] = SEQSTAT.get("edit_reloads", 0) + 1
    J = run.setdefault("jobs", {"prev": {}, "since": {}, "switched": set(), "aborted": set()})
    J["prev"], J["since"] = {}, {}
    J["switched"].clear()
    run["job_reset"] = True
    after_jobs = job_state()
    if after_jobs.get("any_running"):
        raise Violation("JOB_SURVIVED_RELOAD", "a file load left %s running (it was %s before)" % (after_jobs["running_jobs"], jobs_before))
    if jobs_before:
        SEQSTAT["job_reloads"] = SEQSTAT.get("job_reloads", 0) + 1
    settle_scene()
    ctx_note("reload-after-read")
    second, lost = read_again(first, "after reload", frame, jobs_before)
    SEQSTAT["reload_checks"] += 1
    if lost:
        raise Violation("RELOAD_CHANGED_READS", lost[:3])
    run["saved"] = {"path": path, "reads": second, "scene": shown_name}
    run["cur"] = None


def do_addon_cycle(run, modes=()):
    import importlib
    snapshot()
    settle_scene()
    first, frame = read_all_checked("before add-on cycle"), bpy.context.scene.frame_current
    _mm = __import__(pkg + ".mcp.mcp_server", fromlist=["is_mcp_running"])
    was_on = _mm.is_mcp_running()
    port = _mm.get_mcp_server().port if was_on else None
    if was_on != SERVER["on"] or (was_on and port != SERVER["port"]):
        raise Violation("SERVER_STATE_LOST", "the driver thinks on=%s port=%s, the add-on runs on=%s port=%s" % (
            SERVER["on"], SERVER["port"], was_on, port))
    reload_mod = importlib.import_module(pkg + ".core.reload_server")
    jobs_before = list(job_state().get("running_jobs") or [])
    reload_mod._save_server_state_before_reload()
    reenter_modes(modes)
    bpy.ops.preferences.addon_disable(module=pkg)
    for mod_name in [n for n in sys.modules if n == pkg or n.startswith(pkg + ".")]:
        del sys.modules[mod_name]
    importlib.invalidate_caches()
    bpy.ops.preferences.addon_enable(module=pkg)
    yield
    refresh_modules()
    if modes:
        leave_edit_modes()
        SEQSTAT["edit_cycles"] = SEQSTAT.get("edit_cycles", 0) + 1
    J = run.setdefault("jobs", {"prev": {}, "since": {}, "switched": set(), "aborted": set()})
    J["prev"], J["since"] = {}, {}
    J["switched"].clear()
    run["job_reset"] = True
    after_jobs = job_state()
    if after_jobs.get("any_running"):
        raise Violation("JOB_SURVIVED_RELOAD", "an add-on cycle left %s running (it was %s before)" % (after_jobs["running_jobs"], jobs_before))
    for job in jobs_before:
        out = (after_jobs.get("last_outcomes") or {}).get(job)
        if not out or out.get("level") != "ERROR":
            raise Violation("JOB_CUT_SHORT_LOST", "%s was running at the add-on cycle and its outcome reads %r, not the documented ERROR" % (job, out))
    if jobs_before:
        SEQSTAT["job_cycles"] = SEQSTAT.get("job_cycles", 0) + 1
    # The add-on restarts the servers a moment after it registers.
    mod = __import__(pkg + ".mcp.mcp_server", fromlist=["is_mcp_running"])
    t_wait = time.time()
    while was_on and not mod.is_mcp_running() and time.time() - t_wait < 10.0:
        yield
        time.sleep(0.1)
    running = mod.is_mcp_running()
    if running != was_on or (running and mod.get_mcp_server().port != port):
        raise Violation("SERVER_NOT_RESTORED", "server was %s on %s, after the add-on cycle running=%s on %s" % (
            was_on, port, running, mod.get_mcp_server().port if running else None))
    SERVER.update(on=running, port=port if running else None, mod=mod if running else None)
    # The enable's own deferred jobs (a blank group name becomes "Group N",
    # 1 s after) have run before anything is read.
    t_wait = time.time()
    while time.time() - t_wait < 1.6:
        yield
        time.sleep(0.1)
    settle_scene()
    _second, lost = read_again(first, "after add-on cycle", frame, jobs_before, addon_cycle=True)
    if lost:
        raise Violation("RELOAD_CHANGED_READS", lost[:3])
    run["cur"] = None


# ------------------------------------------------------------ file-level steps
FILE_OPS = ("save_as", "save_copy", "revert", "new_open", "append", "link_lib", "scene_copy", "undo_chain", "recover")


def member_map():
    """Every active group of every scene: the session identities of the
    objects its members resolve to (None where a member resolves to nothing)."""
    reg = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
    out = {}
    for sc in bpy.data.scenes:
        for g in grp.iterate_active_object_groups(sc):
            row = []
            for a in g.assigned_objects:
                o = reg.resolve_assigned(a) if a.uuid else None
                row.append(None if o is None else o.session_uid)
            out[(sc.name, g.uuid)] = row
    return out


def shared_identifiers():
    """The identifiers two or more writable objects of the open file carry."""
    seen = {}
    for o in bpy.data.objects:
        u = o.get("_solver_uuid")
        if u and o.library is None and o.override_library is None:
            seen.setdefault(str(u), []).append(o.name)
    return {u: n for u, n in seen.items() if len(n) > 1}


def _file_checks(label, before_members, run):
    """What holds after any file-level step, whatever it did to the file:
    the reads agree with bpy, no read raises, no identifier is shared by two
    writable objects, and every group that existed still holds the objects it
    held."""
    settle_scene()
    check_reads(label)
    read_all_checked(label)
    dups = shared_identifiers()
    if dups:
        raise Violation("UUID_COLLISION", "%s :: %s" % (label, sorted(dups.items())[:3]))
    if before_members is not None:
        after = member_map()
        for key, row in before_members.items():
            if key in after and after[key] != row:
                raise Violation("FILE_MEMBERS_MOVED", "%s :: group %s of scene %s held %s, now %s" % (
                    label, key[1][:8], key[0], row, after[key]))


def _jobs_reset(run):
    J = run.setdefault("jobs", {"prev": {}, "since": {}, "switched": set(), "aborted": set()})
    J["prev"], J["since"] = {}, {}
    J["switched"].clear()
    run["job_reset"] = True


def _scratch(kind):
    d = os.path.join(FUZZDIR, "%s%d" % (kind, next(_UCOUNT)))
    os.makedirs(d, exist_ok=True)
    return d


def _stamped_settled(first, second):
    """A save gives an object that has no identifier one (the fixture's note on
    FRESH_NAME), and a read before it says "": make that side say what the
    other does."""
    if isinstance(first, dict) and isinstance(second, dict):
        for key in first:
            if key not in second:
                continue
            if key == "object_uuid" and first[key] == "" and second[key]:
                first[key] = second[key]
            elif key == "message" and isinstance(first[key], str) and "has no UUID" in first[key]:
                first[key] = second[key]
            else:
                _stamped_settled(first[key], second[key])
    elif isinstance(first, list) and isinstance(second, list) and len(first) == len(second):
        for a, b in zip(first, second):
            _stamped_settled(a, b)


def _disk_reads_dropped(reads):
    """The reads that name files the disk holds: a profile, and the clear-all
    button, which finds capture files a revert leaves in place."""
    out = {k: v for k, v in reads.items() if k != "list_profiles"}
    ui = copy.deepcopy(out.get("get_ui_element_status"))
    if isinstance(ui, dict) and isinstance(ui.get("elements"), dict):
        ui["elements"].get("operators", {}).pop("solver.clear_all_deformations", None)
        out["get_ui_element_status"] = ui
    return out


def _data_files(blend):
    """The names of the files in the data folder beside a saved .blend
    (<folder>/data/<file stem>/), where its solver caches live."""
    if not blend:
        return set()
    d = os.path.join(os.path.dirname(blend), "data", os.path.splitext(os.path.basename(blend))[0])
    out = set()
    for root, _dirs, names in os.walk(d):
        # captures.carried is the save's own marker, not a cache.
        out.update(os.path.relpath(os.path.join(root, n), d) for n in names if n != "captures.carried")
    return out


def do_file_op(s, run):
    """Save As to a new folder, Save Copy, Revert, File New and open again,
    Append, Link and Scene > Copy: each judged by the reads (what a tool
    reads is what bpy holds, and a save leaves every read as it was)."""
    op = s["op"]
    pick_rng = random.Random(s.get("rs", 0))  # the choices of this step alone, so a replay repeats them
    win = bpy.context.window_manager.windows[0]
    if op == "undo_chain":
        modes = leave_edit_modes()
        snapshot()
        settle_scene()
    if op == "undo_chain":
        # Several accepted calls, each leaving a step (and, now and then, a
        # switch to another scene between them): that many undos give back the
        # state before the first, and that many redos the state after the last.
        if bpy.context.mode != "OBJECT" or job_running() or any(o.mode != "OBJECT" for o in bpy.data.objects):
            return
        other = bpy.data.scenes.get(s.get("scene") or "")
        shown = win.scene.name
        with w_window():
            bpy.ops.ed.undo_push(message="seq chain start")
        before = snapshot()
        pushed = 0
        calls = s.get("calls") or []
        for i, c in enumerate(calls):
            if i == len(calls) // 2 and other is not None and s.get("switch"):
                win.scene = other
            tool = c["tool"]
            if tool not in REG or ro_tool(tool) or tool in JOB_TOOLS:
                continue
            args = from_record(c["args"])
            try:
                reply = _UNDO_STEPS.run_recorded(tool, REG[tool]["func"], args)
            except Exception as e:
                raise Violation("RAISED", "undo chain: %s raised %s: %s" % (tool, type(e).__name__, e))
            if reply is None:
                continue
            check_reply(tool, reply, "undo chain: " + tool)
            if (reply["status"] == "success" and _UNDO_STEPS.operator_pushes_undo(tool)
                    and tool not in _UNDO_STEPS.NEW_CURVE and tool != "clear_all_deformations"):
                pushed += 1
            if job_running() or bpy.context.mode != "OBJECT":
                return
        if not pushed:
            return
        after = snapshot()
        end_scene = win.scene.name
        SEQSTAT["undo_chains"] = SEQSTAT.get("undo_chains", 0) + 1
        what = [c["tool"] for c in calls]
        for n in range(pushed):
            with w_window():
                if not bpy.ops.ed.undo.poll():
                    raise Violation("UNDO_LEFT", "undo chain %s :: undo %d of %d has no step" % (what, n + 1, pushed))
                bpy.ops.ed.undo()
        # Which scene the window shows is the user's, not the step's.
        win = bpy.context.window_manager.windows[0]
        if win.scene.name != shown and shown in bpy.data.scenes:
            win.scene = bpy.data.scenes[shown]
        left = moved(before, snapshot())
        # Files on disk (a saved profile, a cache) are no step's.
        # The tint a linked member of a group wears is in memory only: a load
        # brings the library's own color and the next overlay refresh the tint.
        linked_color = tuple("/objects/%s/color" % o.name for o in bpy.data.objects if o.library is not None)
        # The clipboards are the window manager's and the panel's Copy leaves no step either.
        left = [x for x in left if not x.startswith(("/files/", "/extra/wm/") + linked_color) and ".pc2" not in x
                and "/has_captured_anim" not in x and "/operations: len" not in x]
        if left:
            raise Violation("UNDO_LEFT", "undo chain %s (%d steps, switch=%s) :: %s" % (what, pushed, s.get("switch"), left[:5]))
        for n in range(pushed):
            with w_window():
                if not bpy.ops.ed.redo.poll():
                    raise Violation("REDO_LOST", "undo chain %s :: redo %d of %d has no step" % (what, n + 1, pushed))
                bpy.ops.ed.redo()
        win = bpy.context.window_manager.windows[0]
        if win.scene.name != end_scene and end_scene in bpy.data.scenes:
            win.scene = bpy.data.scenes[end_scene]
        lost = [x for x in moved(after, snapshot()) if not x.startswith(("/files/", "/extra/wm/") + linked_color)]
        if lost:
            raise Violation("REDO_LOST", "undo chain %s (%d steps, switch=%s) :: %s" % (what, pushed, s.get("switch"), lost[:5]))
        return
    modes = leave_edit_modes()
    snapshot()
    settle_scene()
    ctx_note("file-" + op)
    first = read_all_checked("before " + op)
    members = member_map()
    quiet = not job_running()
    win = bpy.context.window_manager.windows[0]
    shown_name = win.scene.name
    # The modes were left above, so a step can be pushed: a save writes the
    # last step's memory file, which holds an edit made behind Blender's back
    # only once a step follows it.
    with w_window():
        if bpy.context.mode == "OBJECT":
            bpy.ops.ed.undo_push(message="fuzz: before " + op)
    label = "after file " + op
    if op in ("save_as", "save_copy"):
        path = os.path.join(_scratch("sa" if op == "save_as" else "sc"), "f.blend")
        was = bpy.data.filepath
        held = _data_files(was)
        with w_window():
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=(op == "save_copy"))
        # The caches the file's records name go with it to the new folder.
        gone = sorted(held - _data_files(path))
        if gone:
            raise Violation("FILE_CACHES_LEFT", "%s left %s behind (%d files) of the data folder beside %s" % (op, gone[:3], len(gone), was))
        if op == "save_copy" and bpy.data.filepath != was:
            raise Violation("FILE_PATH_MOVED", "a Save Copy moved the open file from %r to %r" % (was, bpy.data.filepath))
        if op == "save_as" and os.path.normcase(bpy.data.filepath) != os.path.normcase(path):
            raise Violation("FILE_PATH_MOVED", "Save As %r left the open file at %r" % (path, bpy.data.filepath))
        settle_scene()
        second = read_all_checked(label)
        first = copy.deepcopy(first)
        _stamped_settled(first, second)
        lost = read_compare(first, second) if quiet else []
        if lost:
            raise Violation("RELOAD_CHANGED_READS", ["%s: %s" % (op, x) for x in lost[:3]])
        _file_checks(label, members, run)
        if op == "save_as" and quiet:
            run["saved"] = {"path": path, "reads": second, "scene": shown_name}
        return
    if op == "revert":
        saved = run.get("saved")
        if not saved or not os.path.isfile(saved["path"]) or os.path.normcase(bpy.data.filepath) != os.path.normcase(saved["path"]):
            return
        jobs_before = list(job_state().get("running_jobs") or [])
        with w_window():
            bpy.ops.wm.revert_mainfile()
        yield
        # The reads were taken with the scene the window showed at the save.
        _after_load(run, saved["scene"], jobs_before)
        yield from _settle_after_load()
        second = read_all_checked(label)
        # A profile file is the disk's, which a revert leaves as it is.
        # An identifier stamped after the file was written (by the first
        # evaluation after the save) is in the session's reads and not in the file.
        want = _disk_reads_dropped(saved["reads"])
        got = copy.deepcopy(_disk_reads_dropped(second))
        _stamped_settled(got, want)
        lost = read_compare(want, got)
        if lost:
            raise Violation("RELOAD_CHANGED_READS", ["revert: %s" % x for x in lost[:3]])
        _file_checks(label, None, run)
        return
    if op == "recover":
        # Recover Auto Save: a copy kept elsewhere is opened as the session.
        path = os.path.join(_scratch("rc"), "f.blend")
        with w_window():
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
        jobs_before = list(job_state().get("running_jobs") or [])
        with w_window():
            bpy.ops.wm.recover_auto_save(filepath=path)
        yield
        _after_load(run, shown_name, jobs_before)
        run["saved"] = None
        yield from _settle_after_load()
        second = read_all_checked(label)
        first = copy.deepcopy(first)
        _stamped_settled(first, second)
        lost = read_compare(first, second)
        if lost:
            raise Violation("RELOAD_CHANGED_READS", ["recover: %s" % x for x in lost[:3]])
        _file_checks(label, None, run)
        return
    if op == "new_open":
        path = os.path.join(_scratch("no"), "f.blend")
        with w_window():
            bpy.ops.wm.save_as_mainfile(filepath=path)
        jobs_before = list(job_state().get("running_jobs") or [])
        with w_window():
            bpy.ops.wm.read_homefile(use_empty=bool(s.get("empty")))
        yield
        _jobs_reset(run)
        if job_state().get("any_running"):
            raise Violation("JOB_SURVIVED_RELOAD", "File New left %s running (it was %s before)" % (job_state()["running_jobs"], jobs_before))
        run["saved"] = None
        yield from _settle_after_load()
        settle_scene()
        check_reads("after File New")
        read_all_checked("after File New")
        # What the tools say in a file that holds none of the project. The
        # calls write files (a profile, a log) that the project's reads name
        # again after the reopen, so the folder is put back.
        kept = FUZZDIR + "_kept"
        shutil.rmtree(kept, ignore_errors=True)
        shutil.copytree(FUZZDIR, kept)
        for tool in sorted(TOOLS):
            if tool in SEQ_SKIP or tool == "populate_example":
                continue
            if pick_rng.random() > 0.15:
                continue
            try:
                args = base_args(tool)
            except Exception:
                continue
            try:
                reply = _UNDO_STEPS.run_recorded(tool, REG[tool]["func"], args)
            except Exception as e:
                raise Violation("RAISED", "after File New: %s raised %s: %s" % (tool, type(e).__name__, e))
            if reply is not None:
                check_reply(tool, reply, "after File New: " + tool)
        shutil.rmtree(FUZZDIR)
        shutil.copytree(kept, FUZZDIR)
        shutil.rmtree(kept)
        with w_window():
            bpy.ops.wm.open_mainfile(filepath=path)
        yield
        _after_load(run, shown_name, [])
        yield from _settle_after_load()
        second = read_all_checked("after reopen")
        lost = read_compare(first, second)
        if lost:
            raise Violation("RELOAD_CHANGED_READS", ["new_open: %s" % x for x in lost[:3]])
        _file_checks("after reopen", None, run)
        run["saved"] = {"path": path, "reads": second, "scene": shown_name}
        return
    if op in ("append", "link_lib"):
        src = os.path.join(_scratch("ap"), "src.blend")
        with w_window():
            bpy.ops.wm.save_as_mainfile(filepath=src, copy=True)
        link = op == "link_lib"
        picked = []
        sc = bpy.context.scene
        with bpy.data.libraries.load(src, link=link) as (frm, to):
            names = sorted(frm.objects)
            pick = pick_rng.sample(names, min(len(names), pick_rng.randint(1, 4))) if names else []
            picked = list(pick)
            to.objects = pick
        for o in to.objects:
            if o is not None:
                sc.collection.objects.link(o)
        bpy.context.view_layer.update()
        yield
        # The Append operator leaves a step; a script's edit through the data API leaves none.
        if _in_object_mode() and not job_running():
            with w_window():
                bpy.ops.ed.undo_push(message="fuzz: " + op)
        _file_checks("after file " + op + " " + ",".join(picked), members, run)
        return
    if op == "scene_copy":
        if len(bpy.data.scenes) >= 4:
            return
        before_scenes = {x.name for x in bpy.data.scenes}
        kind = s.get("copy") or "FULL_COPY"
        with w_window():
            bpy.ops.scene.new(type=kind)
        yield
        new = [x for x in bpy.data.scenes if x.name not in before_scenes]
        if len(new) != 1:
            raise Violation("BAD_STEP", "Scene > %s made %s" % (kind, [x.name for x in new]))
        _file_checks("after file scene_copy " + kind, members, run)
        # The copy's groups hold objects the copy shows.
        sc = new[0]
        reg = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
        for g in grp.iterate_active_object_groups(sc):
            for a in g.assigned_objects:
                o = reg.resolve_assigned(a)
                if o is not None and o.name not in sc.objects and kind == "FULL_COPY":
                    raise Violation("FILE_COPY_SHARES", "group %s of the full copy %s holds %s, which that scene does not show" % (g.name, sc.name, o.name))
        return
    raise Violation("BAD_STEP", s)


def _after_load(run, shown_name, jobs_before):
    back = bpy.data.scenes.get(shown_name)
    if back is not None and bpy.context.window_manager.windows[0].scene is not back:
        bpy.context.window_manager.windows[0].scene = back
    _jobs_reset(run)
    after_jobs = job_state()
    if after_jobs.get("any_running"):
        raise Violation("JOB_SURVIVED_RELOAD", "a file load left %s running (it was %s before)" % (after_jobs["running_jobs"], jobs_before))
    leave_edit_modes()
    run["cur"] = None


def _settle_after_load():
    yield
    settle_scene()



def exec_step(s, run):
    k = s["k"]
    SEQSTAT["kinds"][k] = SEQSTAT["kinds"].get(k, 0) + 1
    if k == "tool":
        run_tool_step(s, run)
        return
    if k == "bpy":
        fn = DIRECT.get(s["op"])
        if fn is not None:
            fn(s)
            # A user's edit leaves an undo step, and Blender tags what an undo
            # restores for evaluation only against the steps it holds.
            if _in_object_mode() and not job_running():
                with w_window():
                    bpy.ops.ed.undo_push(message="fuzz: " + s["op"])
        run["cur"] = None
        return
    run["cur"] = None
    if k in ("undo", "redo"):
        op = bpy.ops.ed.undo if k == "undo" else bpy.ops.ed.redo
        with w_window():
            # Nothing to undo or redo is a poll failure, not a call to judge.
            if op.poll():
                op()
        return
    if k == "scene":
        sc = bpy.data.scenes.get(s["name"])
        if sc is not None:
            if sc is not bpy.context.window_manager.windows[0].scene:
                J = run.setdefault("jobs", {"prev": {}, "since": {}, "switched": set(), "aborted": set()})
                # The jobs running now, not at the last check: one ticks on in every yield.
                J["switched"].update(j for j in (job_state().get("running_jobs") or []) if JOB_KEYS.get(j) == "capture")
            bpy.context.window_manager.windows[0].scene = sc
        return
    if k == "mode":
        o = bpy.context.view_layer.objects.active
        if o is not None and o.type == "MESH" and _in_layer(o):
            try:
                with w_window():
                    bpy.ops.object.mode_set(mode=s["mode"])
            except RuntimeError:
                pass
        return
    if k == "server":
        if s["on"]:
            server_start()
        else:
            server_stop()
            check_stopped_refuses()
        return
    if k == "queued_stop":
        if SERVER["on"]:
            queued_stop(run)
        return
    if k == "concurrent":
        concurrent_episode(run, s)
        return
    if k == "session_cap":
        session_cap_episode(run, s)
        return
    if k == "stop_attached":
        stop_attached_episode(run, s)
        return
    if k == "checkpoint":
        check_reads("checkpoint")
        read_all_checked("checkpoint")
        check_encoder("checkpoint", run)
        return
    if k == "file":
        yield from do_file_op(s, run)
        return
    if k == "drain":
        yield from drain_jobs(run, "drain")
        return
    if k in ("reload", "addon_cycle"):
        # In Edit Mode the reads differ by design with the mode (a vertex
        # count), so they are taken after leaving it, the mode is entered
        # again, and the file is saved and loaded, or the add-on cycled, in it.
        modes = leave_edit_modes()
        if k == "reload":
            yield from do_reload(run, modes)
        else:
            yield from do_addon_cycle(run, modes)
        return
    raise Violation("BAD_STEP", s)


def _trail(step):
    """Each step is written down before it runs, so a Blender that crashes
    on one leaves the sequence that led to it (PPF_SEQ_TRAIL)."""
    path = SEQ.get("trail")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(step, default=str) + "\n")


def run_steps(steps, replay, run_tag):
    """Run a recorded or generated sequence. Returns (violation or None, the
    steps run)."""
    global RNG
    done = []
    run = {"cur": None}
    SERVER.update(on=False, port=None, mod=None)
    # A restart record an earlier cycle left would bring a server back.
    _rs = __import__(pkg + ".core.reload_server", fromlist=["x"])
    bpy.app.driver_namespace.pop(_rs._RESTART_STATE_KEY, None)
    _m = __import__(pkg + ".mcp.mcp_server", fromlist=["is_mcp_running"])
    if _m.is_mcp_running():
        _m.stop_mcp_server()
    viol = None
    try:
        first = steps[0] if replay else {"k": "fixture", "kind": RNG.choice(["full", "full", "mini", "jobs", "jobs"]),
                                         "http": bool(SEQ.get("http")) and RNG.random() < 0.5}
        done.append(first)
        _trail(first)
        yield from build_start(first["kind"])
        if first["kind"] in ("full", "jobs"):
            seed_corpus()
        if first.get("http"):
            server_start()
        n = len(steps) - 1 if replay else RNG.randint(SEQ.get("min", 20), SEQ.get("max", 60))
        i = 0
        while i < n:
            s = steps[i + 1] if replay else gen_step(run)
            if not replay:
                done.append(s)
            _trail(s)
            i += 1
            run["recent"] = (run.get("recent", []) + [(s.get("tool") or s.get("op") or s["k"])])[-6:]
            try:
                r = exec_step(s, run)
                if r is not None:
                    yield from r
                check_jobs(run, "after %s" % (s.get("tool") or s.get("op") or s["k"]))
                if s["k"] != "checkpoint" and (i % 3 == 0 or s["k"] in ("bpy", "undo", "redo", "scene", "mode")):
                    check_reads("after %s" % (s.get("tool") or s.get("op") or s["k"]))
                if i % 7 == 0 and bpy.context.mode == "OBJECT":
                    check_encoder("after step %d" % i, run)
            except Violation as v:
                viol = v
                break
            except Exception as e:
                viol = Violation("DRIVER_EXCEPTION", traceback.format_exc()[-700:])
                break
            SEQSTAT["steps"] += 1
            if i % 4 == 0 or s["k"] in ("bpy", "scene", "mode", "undo", "redo") or run.get("job_yield", 0) > 0:
                if run.get("job_yield", 0) > 0:
                    run["job_yield"] -= 1
                    time.sleep(0.05)
                yield
                run["cur"] = None
        if viol is None:
            try:
                yield from drain_jobs(run, "end")
            except Violation as v:
                viol = v
        if viol is None and bpy.context.mode == "OBJECT":
            try:
                check_reads("end")
                check_encoder("end", run)
            except Violation as v:
                viol = v
    finally:
        if SERVER["on"]:
            try:
                server_stop()
            except Exception as e:
                # A stop that raises is a defect of the server, not the end of
                # the run's housekeeping to swallow.
                if viol is None:
                    viol = Violation("SERVER_STOP_RAISED", "%s: %s" % (type(e).__name__, str(e)[:300]))
        if bpy.context.mode != "OBJECT":
            try:
                with w_window():
                    bpy.ops.object.mode_set(mode="OBJECT")
            except Exception:
                pass
    if replay:
        done = list(steps)
    return viol, done


def shrink(steps, kind, budget):
    """Delta debugging: the shortest sub-list of steps (the fixture step stays)
    that still ends in a violation of the same kind."""
    head, body = steps[0], steps[1:]
    n = 2
    tries = 0
    while len(body) >= 2 and tries < budget:
        size = max(1, len(body) // n)
        shrunk = False
        for lo in range(0, len(body), size):
            cand = body[:lo] + body[lo + size:]
            if not cand:
                continue
            tries += 1
            SEQSTAT["replays"] += 1
            v, _ = yield from run_steps([head] + cand, True, "shrink")
            if v is not None and v.kind == kind:
                body = cand
                n = max(n - 1, 2)
                shrunk = True
                break
            if tries >= budget:
                break
        if not shrunk:
            if n >= len(body):
                break
            n = min(len(body), n * 2)
    return [head] + body


# The fixed scripts the gate runs besides its seeds: one of each new class,
# so a regression in it fails in a minute.
SCRIPTS = {
    "jobs_across_steps": [
        {"k": "fixture", "kind": "jobs", "http": False},
        {"k": "tool", "tool": "capture_static_deformation", "args": {"group_uuid": "@jstatic", "object_name": "JGround"}},
        {"k": "tool", "tool": "get_scene_info", "args": {}},
        {"k": "undo"}, {"k": "scene", "name": "Scene"},
        {"k": "tool", "tool": "capture_pin_deformation", "args": {"group_uuid": "@jpin", "vertex_group_identifier": "JSheet::JPin"}},
        {"k": "reload"},
        {"k": "tool", "tool": "capture_static_deformation", "args": {"group_uuid": "@jstatic", "object_name": "JGround"}},
        {"k": "addon_cycle"},
        {"k": "tool", "tool": "capture_static_deformation", "args": {"group_uuid": "@jstatic", "object_name": "JGround"}},
        {"k": "tool", "tool": "abort_static_deformation_capture", "args": {}},
        {"k": "tool", "tool": "bake_group_animation", "args": {"group_uuid": "@jstatic", "object_name": "JGround"}},
    ],
    "clients_at_once": [
        {"k": "fixture", "kind": "full", "http": True},
        {"k": "concurrent", "seed": 5, "clients": 5},
        {"k": "concurrent", "seed": 77, "clients": 4},
        {"k": "session_cap", "cap": 4},
        {"k": "stop_attached", "streams": 3, "calls": 3},
    ],
    "file_ops": [
        {"k": "fixture", "kind": "jobs", "http": True},
        {"k": "tool", "tool": "capture_static_deformation", "args": {"group_uuid": "@jstatic", "object_name": "JGround"}},
        {"k": "drain"},
        {"k": "tool", "tool": "capture_pin_deformation", "args": {"group_uuid": "@jpin", "vertex_group_identifier": "JSheet::JPin"}},
        {"k": "drain"},
        {"k": "file", "op": "save_as"}, {"k": "file", "op": "save_copy"},
        {"k": "file", "op": "append", "rs": 11}, {"k": "file", "op": "link_lib", "rs": 12},
        {"k": "file", "op": "scene_copy", "copy": "FULL_COPY"},
        {"k": "file", "op": "scene_copy", "copy": "LINK_COPY"},
        {"k": "file", "op": "undo_chain", "calls": [
            {"tool": "set_group_material_properties", "args": {"group_uuid": "@shell", "properties": {"friction": 0.3}}},
            {"tool": "rename_group", "args": {"group_uuid": "@solid", "name": "renamed"}}]},
        {"k": "file", "op": "revert"},
        {"k": "file", "op": "recover"},
        {"k": "file", "op": "new_open", "empty": False, "rs": 5},
        {"k": "file", "op": "new_open", "empty": True, "rs": 6},
        {"k": "file", "op": "revert"},
    ],
    "edit_mode_cycles": [
        {"k": "fixture", "kind": "full", "http": False},
        {"k": "mode", "mode": "EDIT"}, {"k": "reload"},
        {"k": "mode", "mode": "EDIT"}, {"k": "addon_cycle"},
        {"k": "bpy", "op": "edit_del_vertex", "name": "Cloth", "index": 3},
        {"k": "bpy", "op": "hair_remove_curves", "name": "Hair", "index": 1},
        {"k": "bpy", "op": "curve_del_spline", "name": "RodCurve", "index": 0},
        {"k": "checkpoint"},
    ],
}


def SEQ_MAIN():
    global RNG, SEQ, SEQ_SKIP
    SEQ = dict(CFG.get("seq") or {})
    SEQ_SKIP = set(NEVER) | {"populate_example"}
    if SEQ.get("strict_reads"):
        # Challenge the volatile list: only the two reads that are not kept in the file by design.
        READ_VOLATILE.intersection_update({"get_modal_job_status", "get_console_lines", "get_resolve_intersections_report", "get_mesh_scan_reports"})
    refresh_modules()
    checks = result.setdefault("checks", {})
    out = SEQ.get("out")
    outf = open(out, "a") if out else None
    if SEQ.get("replay"):
        # Replays the "steps" of each record of a findings file (JSON lines).
        result["replay"] = []
        for line in open(SEQ["replay"]):
            rec = json.loads(line)
            RNG = random.Random(rec.get("seed", 0))
            ALIAS.clear()
            REV.clear()
            POOLS["vgid"].clear()
            if SEQ.get("replay_shrink"):
                small = yield from shrink(rec["steps"], rec["kind"], int(SEQ["replay_shrink"]))
                result["replay"].append({"seed": rec["seed"], "kind": rec["kind"], "min_steps": small})
                continue
            viol, _done = yield from run_steps(rec["steps"], True, "replay")
            result["replay"].append({"seed": rec["seed"], "kind": rec["kind"],
                                     "again": None if viol is None else viol.kind + ": " + viol.detail[:400]})
        return
    seeds = shard(list(SEQ.get("seeds") or range(4)))
    found_kinds = {}
    t_start = time.time()
    budget_s = SEQ.get("seconds")
    for seed in seeds:
        if budget_s and time.time() - t_start > budget_s:
            break
        RNG = random.Random(seed)
        ALIAS.clear()
        REV.clear()
        POOLS["vgid"].clear()
        STALE["groups"].clear()
        STALE["objects"].clear()
        SEQSTAT["sequences"] += 1
        viol, steps = yield from run_steps([None], False, "seed %s" % seed)
        if viol is None:
            continue
        SEQSTAT["violations"] += 1
        rec = {"seed": seed, "kind": viol.kind, "detail": viol.detail, "n_steps": len(steps)}
        if SEQ.get("shrink", True):
            try:
                small = yield from shrink(steps, viol.kind, SEQ.get("shrink_budget", 60))
            except Exception:
                small = steps
            rec["steps"] = small
            rec["n_min"] = len(small)
        else:
            rec["steps"] = steps
        found_kinds.setdefault(viol.kind, []).append(rec)
        SEQFIND.append(rec)
        if outf:
            outf.write(json.dumps(rec, default=str) + "\n")
            outf.flush()
    if SEQ.get("scripts", True) and not SEQ.get("seeds_only"):
        for name, steps in shard(list(SCRIPTS.items())):
            ALIAS.clear()
            REV.clear()
            POOLS["vgid"].clear()
            RNG = random.Random(1)
            SEQSTAT["sequences"] += 1
            viol, _ = yield from run_steps(list(steps), True, "script " + name)
            checks["seq_script_" + name] = {"ok": viol is None, "details": None if viol is None else viol.kind + ": " + viol.detail[:500]}
            if viol is not None:
                SEQSTAT["violations"] += 1
                SEQFIND.append({"seed": "script:" + name, "kind": viol.kind, "detail": viol.detail, "n_steps": len(steps)})
    if outf:
        outf.close()
    SEQSTAT["tools_accepted_n"] = len(SEQSTAT["tools_accepted"])
    result["seq_stats"] = SEQSTAT
    result["seq_findings"] = [{k: v for k, v in f.items() if k != "steps"} for f in SEQFIND]
    all_kinds = ("BAD_REPLY", "RAISED", "LEAK", "REPLY_NOT_JSON", "REFUSED_WROTE", "READ_CHANGED",
                 "UNREADABLE_NAME_STORED", "ZERO_DIRECTION_STORED", "READS_INCONSISTENT", "ACCEPTED_NOT_VISIBLE",
                 "ENCODER_CRASH", "ENCODER_WROTE", "ENCODER_ACCEPTED_ZERO_DIRECTION", "UNDO_LEFT", "REDO_LOST",
                 "RELOAD_CHANGED_READS", "HTTP_STATUS", "HTTP_ERROR_WROTE", "HTTP_ISERROR", "HTTP_STOPPED",
                 "HTTP_QUEUED_RAN", "HTTP_QUEUED_REPLY", "CONC_HANG", "CONC_CANCEL_RAN", "CONC_LEAK", "CONC_WRONG_ID", "CONC_TWICE", "CONC_LOST", "CONC_GHOST", "CONC_STATUS", "CONC_STREAM", "CONC_DEAD", "CONC_BOTH", "CONC_CLIENT_ERROR", "CONC_WRONG_STATE", "CONC_STOP_REPLY", "SESSION_CAP", "JOB_STATUS", "JOB_STUCK", "JOB_STALE_OUTCOME", "JOB_NO_OUTCOME", "JOB_SCENE_SWITCH", "JOB_SURVIVED_RELOAD", "JOB_CUT_SHORT_LOST", "SERVER_NOT_RESTORED", "SERVER_STATE_LOST", "SLOW", "DRIVER_EXCEPTION", "BAD_STEP", "UUID_COLLISION", "FILE_MEMBERS_MOVED", "FILE_PATH_MOVED", "FILE_COPY_SHARES", "FILE_CACHES_LEFT")
    for kind in all_kinds:
        hits = found_kinds.get(kind, [])
        checks["seq_no_" + kind.lower()] = {"ok": not hits, "details": {
            "n": len(hits), "first": [{"seed": h["seed"], "detail": h["detail"][:300], "min_steps": h.get("steps", [])[:12]}
                                       for h in hits[:2]]}}
    checks["seq_ran"] = {"ok": SEQSTAT["sequences"] > 0 and SEQSTAT["steps"] > 0, "details": {
        k: v for k, v in SEQSTAT.items() if k not in ("tools_accepted", "tools_refused")}}

'''
