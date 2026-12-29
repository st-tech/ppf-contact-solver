# File: scenarios/bl_mcp_contract_audit.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every tool's declared contract against its handler, over the whole tool
# list, so a tool added tomorrow is held to it without anyone writing a check
# for it.
#
# A tool's inputSchema and description are all a client has: it validates its
# arguments against the schema and plans from the description. A handler that
# accepts what the schema excludes, refuses what it allows, or enforces a
# limit the schema never states makes both of those wrong. Each check below
# reads the contract as tools/list serves it and sends the handler the values
# at and just past it. The other arguments of a call are placeholders that no
# handler can resolve, so a call that gets past the argument checks fails
# later and writes nothing; what these checks look for is a value that is
# ACCEPTED when it should not be, or REFUSED by name when it is allowed.
#
#   A. every_argument_is_described -- every property of every tool has a
#      non-empty description, and every ``required`` name is a property.
#   B. limits_are_enforced -- for every property with a minimum, a maximum, a
#      minItems / maxItems or an enum: the value one step past each bound, a
#      vector of the wrong length and a spelling outside the enum are never
#      accepted, and the bounds themselves, and each enum member, are never
#      refused for the argument's own limit.
#   C. negative_positions_are_refused -- an argument counting from zero (an
#      index into a list the tool reports) is refused when negative: Python
#      would otherwise read -1 as the last entry.
#   D. described_range_is_the_schema_range -- a number whose description
#      states ">= N", "at least N", "A to B" or "in [A, B]" carries that
#      minimum and maximum in its schema.
#   E. refused_spellings_are_in_the_schema -- a text argument whose refusal
#      lists the spellings it takes offers them as an enum, unless it is in
#      the short list of arguments that accept more than one spelling of the
#      same thing (a case, a space around it) and say so.
#   G. wrong_types_extra_and_null_are_refused_by_name -- for every tool, an
#      argument of the wrong JSON type, an argument the tool does not take
#      and a null for a required argument are refused, and the refusal names
#      the argument.
#   O. every_number_states_its_storable_range -- every integer and number
#      argument, and the numbers of a list, carry a minimum and a maximum
#      (the 32-bit or single-precision range where nothing narrower holds).
#   F. ports_are_ports -- the SSH, Docker and native ports are 1 to 65535 in
#      the schema and in set_connection_settings, which is the panel's field.
#
#   H. enums_are_read_by_one_rule -- every enum argument takes a member, the
#      same letters in another case, or with spaces around them, and nothing
#      else (set_scene_parameters' friction_mode and precond, judged on what
#      the scene holds afterwards). B sends each enum member in all three
#      spellings to every tool.
#   I. enum_arguments_state_what_they_take -- device, gpu_backend, profile
#      kind, example target, pin direction, the statistics channel and value
#      and the map parameter carry an enum in the schema, the two device
#      lists are the scene selectors' own items, and each is read by the same
#      rule.
#   J. pressure_is_not_a_map_parameter -- 'pressure' is left out of the map
#      parameter enum and refused by its own reason in any spelling.
#   K. keyframes_start_at_the_earliest_start_frame -- set_scene_keyframe and
#      set_group_material_keyframe refuse a frame before Starting Frame's
#      minimum (0), and write nothing; a key at 0 is taken, as Insert
#      Keyframe takes it with a simulation starting there.
#   N. a_range_past_the_timeline_is_refused -- set_scene_parameters refuses a
#      start and count whose last frame is past the timeline's, and writes
#      nothing.
#   L3. enum_values_in_a_dict_are_read_by_the_one_rule -- a material parameter
#      or a connection setting spelled in another case, with spaces around
#      it, is taken as the identifier.
#   L2. reported_locks_are_taken_back_on_static -- set_object_locks takes the
#      locks a STATIC object reports, and refuses a different one.
#   L. reported_hinge_and_tet_are_taken_back -- the hinge and the
#      tetrahedralizer settings get_group_objects reports for an object of any
#      group type are accepted by their writers; a changed value is refused.
#   M. debug_tools_do_what_the_panel_does -- delete_log_file deletes the file
#      the console log field holds and no other; execute_server_command
#      refuses a script that has words the query would drop.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: capture_viewport_image is only named in the tool list; it is not called (run with PPF_BLENDER_HEADLESS=1 and passes).

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import re, traceback
import bpy
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dec = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    schemas_mod = __import__(pkg + ".mcp.tool_schemas", fromlist=["get_tools_list"])
    registry = dec.get_handler_registry()
    tools = {t["name"]: t for t in schemas_mod.get_tools_list()}

    def call(tool, args):
        return registry[tool]["func"](args)

    def check(name, good, details):
        result["checks"][name] = {"ok": bool(good), "details": details}

    def ok(reply):
        return reply.get("status") == "success"

    # Tools whose in-range call would reach outside Blender, and tools that
    # end the session the audit runs in.
    NEVER_CALLED = {
        "run_python_script", "execute_shell_command", "execute_server_command",
        "delete_log_file", "force_terminate_server", "kill_other_solvers",
        "install_cbor2", "install_docker", "install_paramiko",
        "git_pull_local", "git_pull_remote", "delete_jupyter_notebook",
        "delete_remote_data", "debug_data_send", "run_simulation",
        "export_alembic", "export_usd", "export_jupyter_notebook",
        "export_statistics_csv", "capture_viewport_image", "show_console",
    }
    # In-range values of these start a connection; only the refusals are sent.
    OUT_OF_RANGE_ONLY = {
        "connect_ssh", "connect_docker", "connect_linux_native",
        "connect_mac_native", "connect_win_native",
    }

    def placeholder(prop):
        kind = prop.get("type")
        if prop.get("enum"):
            return prop["enum"][0]
        if kind == "string":
            return "ZZ_none"
        if kind == "integer":
            return 9999
        if kind == "number":
            return 1.0
        if kind == "boolean":
            return True
        if kind == "array":
            if prop.get("items", {}).get("type") == "array":
                return [[0.0, 0.0, 0.0]]
            numbers = prop.get("items", {}).get("type") in ("number", "integer")
            return [0.0, 0.0, 0.0] if numbers else ["ZZ_none"]
        if kind == "object":
            return {"ZZ": 1}
        return "ZZ"

    def companions(tool, skip):
        schema = tool["inputSchema"]
        props = schema.get("properties", {})
        return {n: placeholder(props[n]) for n in schema.get("required", [])
                if n != skip}

    # ---------------------------------------------------------------- A
    undescribed, dangling = [], []
    for name, tool in sorted(tools.items()):
        props = tool["inputSchema"].get("properties", {})
        for arg, prop in props.items():
            if not str(prop.get("description", "")).strip():
                undescribed.append(name + "." + arg)
        for arg in tool["inputSchema"].get("required", []):
            if arg not in props:
                dangling.append(name + "." + arg)
    check("A_every_argument_is_described", not undescribed and not dangling,
          {"undescribed": undescribed, "dangling_required": dangling})

    # ---------------------------------------------------------------- O
    # A whole number is read within 32 bits and any other number within single
    # precision (the handler refuses the rest by name), so a schema that
    # states no limit for one is looser than the handler.
    unbounded = []
    for name, tool in sorted(tools.items()):
        for arg, prop in tool["inputSchema"].get("properties", {}).items():
            for where, node in ((arg, prop), (arg + "[]", prop.get("items", {}))):
                if node.get("type") in ("integer", "number") and (
                        "minimum" not in node or "maximum" not in node):
                    unbounded.append(name + "." + where)
    check("O_every_number_states_its_storable_range", not unbounded,
          {"unbounded": unbounded[:20]})

    # ---------------------------------------------------------------- B
    accepted_wrongly, refused_wrongly = [], []
    LIMIT_WORDS = ("must be", "within", "at least", "at most", "between",
                   "one of", "range", "Invalid", "invalid")
    probed = 0
    # A bound of one argument that the placeholder of another cannot meet: a
    # window must end after it starts, and the placeholder start is 9999.
    DEPENDS_ON_ANOTHER = {
        ("add_collision_window", "frame_end"), ("set_collision_window", "frame_end"),
        ("add_pin_operation", "frame_end"), ("set_pin_operation", "frame_end"),
        ("add_static_op", "frame_end"), ("set_static_op", "frame_end"),
        # and a start at the timeline's last frame leaves no frame after it
        # for the placeholder end.
        ("add_collision_window", "frame_start"), ("set_collision_window", "frame_start"),
        ("add_pin_operation", "frame_start"), ("set_pin_operation", "frame_start"),
        ("add_static_op", "frame_start"), ("set_static_op", "frame_start"),
        # the range of a keyframed value is its setting's, which only the call
        # knows; the schema states the storable range every number has.
        ("set_scene_keyframe", "value"),
        # an easing is read only by an interpolation that eases, which the
        # placeholder call does not name; bl_mcp_key_easing probes it with one.
        ("set_scene_keyframe", "easing"), ("set_group_material_keyframe", "easing"),
        # read only with auto_range off; bl_flow_view sets it in one call with that.
        ("set_flow_view_settings", "largest_value"),
    }
    for name, tool in sorted(tools.items()):
        if name in NEVER_CALLED:
            continue
        for arg, prop in tool["inputSchema"].get("properties", {}).items():
            low, high = prop.get("minimum"), prop.get("maximum")
            integer = prop.get("type") == "integer"
            step = 1 if integer else None
            tests = []  # (label, value, allowed)
            if low is not None:
                tests += [("min", low, True),
                          ("below_min", low - 1 if integer else
                           low - max(abs(low) * 0.01, 0.001), False)]
            if high is not None:
                tests += [("max", high, True),
                          ("above_max", high + 1 if integer else
                           high + max(abs(high) * 0.01, 0.001), False)]
            if "enum" in prop:
                tests += [("enum:" + str(e), e, True) for e in prop["enum"]]
                tests += [("not_in_enum", "ZZ_BAD", False)]
                # One rule for every enum: the same letters in another case,
                # or with spaces around them, name the member.
                for e in prop["enum"]:
                    if isinstance(e, str) and e.strip():
                        tests += [("enum_lower:" + e, e.lower(), True),
                                  ("enum_upper:" + e, e.upper(), True),
                                  ("enum_padded:" + e, " " + e + " ", True)]
            if "minItems" in prop and prop.get("items", {}).get("type") in (
                    "number", "integer"):
                n = prop["minItems"]
                inner = prop["items"].get("minimum", 1.0)
                inner = 1.0 if inner is None else inner
                tests += [("exact_length", [inner] * n, True),
                          ("too_short", [inner] * (n - 1), False),
                          ("too_long", [inner] * (prop.get("maxItems", n) + 1),
                           False)]
            for label, value, allowed in tests:
                if allowed and name in OUT_OF_RANGE_ONLY:
                    continue
                args = companions(tool, arg)
                args[arg] = value
                reply = call(name, args)
                probed += 1
                accepted = reply.get("status") == "success"
                message = str(reply.get("message", ""))
                if not allowed and accepted:
                    accepted_wrongly.append((name, arg, label, value))
                # A list position is judged against the list, which is empty.
                positional = prop.get("minimum") == 0 and "index" in arg
                if (allowed and not accepted and not positional
                        and (name, arg) not in DEPENDS_ON_ANOTHER
                        and arg in message
                        and any(w in message for w in LIMIT_WORDS)
                        and "ZZ_none" not in message):
                    refused_wrongly.append((name, arg, label, value, message[:160]))
    check("B_limits_are_enforced", not accepted_wrongly and not refused_wrongly and probed > 100,
          {"probed": probed, "accepted_wrongly": accepted_wrongly,
           "refused_wrongly": refused_wrongly})

    # ---------------------------------------------------------------- C
    taken_negative = []
    for name, tool in sorted(tools.items()):
        if name in NEVER_CALLED or name in OUT_OF_RANGE_ONLY:
            continue
        for arg, prop in tool["inputSchema"].get("properties", {}).items():
            if (prop.get("type") == "integer" and prop.get("minimum") == 0
                    and re.search(r"index|offset|limit", arg)):
                args = companions(tool, arg)
                args[arg] = -1
                if call(name, args).get("status") == "success":
                    taken_negative.append((name, arg))
    zero_based = sorted(
        name + "." + arg for name, tool in tools.items()
        for arg, prop in tool["inputSchema"].get("properties", {}).items()
        if prop.get("type") == "integer" and re.search(r"[Zz]ero-based", str(prop.get("description", "")))
        and prop.get("minimum") != 0)
    check("C_negative_positions_are_refused", not taken_negative and not zero_based,
          {"accepted_negative": taken_negative,
           "zero_based_without_minimum": zero_based})

    # ---------------------------------------------------------------- D
    mismatched = []
    number = r"(-?\d+(?:\.\d+)?)"
    for name, tool in sorted(tools.items()):
        for arg, prop in tool["inputSchema"].get("properties", {}).items():
            if prop.get("type") not in ("integer", "number"):
                continue
            text = str(prop.get("description", ""))
            want_low = want_high = None
            m = re.search(r"(?:>=|at least)\s*" + number, text)
            if m:
                want_low = float(m.group(1))
            m = re.search(r"(?:\bin|within)\s*\[" + number + r",\s*" + number + r"\]", text)
            if m:
                want_low, want_high = float(m.group(1)), float(m.group(2))
            m = re.search(r"(?<![\w.\[])" + number + r" to " + number + r"(?![\w.])", text)
            if m and want_low is None:
                want_low, want_high = float(m.group(1)), float(m.group(2))
            for label, want, have in (("minimum", want_low, prop.get("minimum")),
                                      ("maximum", want_high, prop.get("maximum"))):
                if want is not None and (have is None or abs(float(have) - want) > 1e-6 * max(1.0, abs(want))):
                    mismatched.append((name, arg, label, want, have))
    check("D_described_range_is_the_schema_range", not mismatched, mismatched)

    # ---------------------------------------------------------------- E
    # No exceptions: an argument that refuses a text by listing the ones it
    # takes offers them as an enum, and every enum is read by one rule (a
    # member, in any case, with spaces around it), which B sends.
    LENIENT = set()
    gaps = []
    for name, tool in sorted(tools.items()):
        # A connect_* call with placeholder arguments would start connecting.
        if name in NEVER_CALLED or name in OUT_OF_RANGE_ONLY:
            continue
        for arg, prop in tool["inputSchema"].get("properties", {}).items():
            if prop.get("type") != "string" or "enum" in prop:
                continue
            args = companions(tool, arg)
            args[arg] = "ZZ_BAD"
            message = str(call(name, args).get("message", ""))
            lists = re.search(r"one of|valid (values|types|options|kinds|parameters)|Valid (values|types|options|kinds|parameters)", message)
            names_value = "ZZ_BAD" in message and "ZZ_none" not in message.split("ZZ_BAD")[0][-12:]
            if lists and names_value and (name, arg) not in LENIENT:
                gaps.append((name, arg, message[:140]))
    check("E_refused_spellings_are_in_the_schema", not gaps, gaps)

    # ---------------------------------------------------------------- G
    WRONG = {
        "string": [5, [1], {"a": 1}, True],
        "integer": ["abc", 1.5, [1], {"a": 1}, True],
        "number": ["abc", [1], {"a": 1}, True],
        "boolean": ["maybe", 5, [1], {"a": 1}],
        "array": ["abc", 5, {"a": 1}],
        "object": ["abc", 5, [1]],
    }
    unrefused = []
    for name, tool in sorted(tools.items()):
        if name in NEVER_CALLED or name in OUT_OF_RANGE_ONLY:
            continue
        props = tool["inputSchema"].get("properties", {})
        required = tool["inputSchema"].get("required", [])
        base = {n: placeholder(props[n]) for n in required}
        reply = call(name, dict(base, zz_extra_argument=1))
        if (tool["inputSchema"].get("additionalProperties") is False
                and (reply.get("status") == "success"
                     or "zz_extra_argument" not in str(reply.get("message")))):
            unrefused.append((name, "zz_extra_argument", reply.get("message")))
        for arg in required:
            args = dict(base)
            args[arg] = None
            reply = call(name, args)
            if reply.get("status") == "success" or arg not in str(reply.get("message")):
                unrefused.append((name, arg, "null", reply.get("message")))
        for arg, prop in props.items():
            if prop.get("enum"):
                continue
            for bad in WRONG.get(prop.get("type"), []):
                args = dict(base)
                args[arg] = bad
                reply = call(name, args)
                if reply.get("status") == "success" or arg not in str(reply.get("message")):
                    unrefused.append((name, arg, repr(bad), reply.get("message")))
    check("G_wrong_types_extra_and_null_are_refused_by_name", not unrefused,
          unrefused[:20])

    # ---------------------------------------------------------------- F
    bad_ports = []
    for name, arg in (("connect_ssh", "port"), ("connect_docker", "port"),
                      ("connect_linux_native", "port"),
                      ("connect_mac_native", "port"), ("connect_win_native", "port")):
        prop = tools[name]["inputSchema"]["properties"][arg]
        if name == "connect_ssh":
            if (prop.get("minimum"), prop.get("maximum")) != (1, 65535):
                bad_ports.append((name, prop.get("minimum"), prop.get("maximum")))
        elif prop.get("minimum") is None or prop.get("maximum") != 65535:
            bad_ports.append((name, prop.get("minimum"), prop.get("maximum")))
    held = {}
    for value in (0, 65536, -1):
        reply = call("set_connection_settings", {"settings": {"port": value}})
        held[value] = reply.get("status")
    shown = call("get_connection_settings", {})["settings"]["port"]
    edges = {value: call("set_connection_settings", {"settings": {"port": value}})
             for value in (65535, 22)}
    check("F_ports_are_ports",
          not bad_ports and set(held.values()) == {"error"}
          and all(reply.get("status") == "success" for reply in edges.values()),
          {"schema": bad_ports, "refused": held, "edges": edges,
           "reported_range": [shown.get("min"), shown.get("max")]})

    # ---------------------------------------------------------------- H
    # One rule reads every enum: a member, the same letters in another case,
    # or with spaces around them. Judged on what Blender holds afterwards.
    import os, tempfile
    rna = __import__(pkg + ".mcp.rna_bindings", fromlist=["x"])
    state = __import__(pkg + ".models.groups", fromlist=["get_addon_data"]).get_addon_data(
        bpy.context.scene).state
    state.friction_mode = "MIN"
    state.precond = "BLOCK_JACOBI"
    spelled = {
        "friction_mode_padded_lower": call("set_scene_parameters",
                                           {"friction_mode": " mean "}),
        "precond_lower": call("set_scene_parameters", {"precond": "schwarz"}),
    }
    held = (state.friction_mode, state.precond)
    refused_bad = call("set_scene_parameters", {"friction_mode": "median"})
    refused_blank = call("set_scene_parameters", {"friction_mode": "  "})
    check("H_enums_are_read_by_one_rule",
          all(r_.get("status") == "success" for r_ in spelled.values())
          and held == ("MEAN", "SCHWARZ")
          and refused_bad.get("status") == "error"
          and refused_blank.get("status") == "error"
          and (state.friction_mode, state.precond) == held,
          {"held": held, "bad": refused_bad.get("message"),
           "blank": refused_blank.get("message")})

    # ---------------------------------------------------------------- I
    # The argument checks of the enums no property carries are in the schema.
    def original(tool):
        return getattr(registry[tool]["func"], "_original_func", registry[tool]["func"])

    def prop_of(tool, arg):
        return tools[tool]["inputSchema"]["properties"][arg]

    def converted(tool, **args):
        return dec.validate_and_convert_args(original(tool), args)

    problems = []
    rna_device = [i.identifier for i in state.bl_rna.properties["native_device"].enum_items] \
        if "native_device" in state.bl_rna.properties else None
    ssh = __import__(pkg + ".models.groups", fromlist=["get_addon_data"]).get_addon_data(
        bpy.context.scene).ssh_state
    rna_device = [i.identifier for i in ssh.bl_rna.properties["native_device"].enum_items]
    rna_backend = [i.identifier for i in ssh.bl_rna.properties["native_gpu_backend"].enum_items]
    for tool in ("connect_linux_native", "connect_win_native", "start_remote_server"):
        if prop_of(tool, "device").get("enum") != [""] + rna_device:
            problems.append((tool, "device", prop_of(tool, "device").get("enum"), rna_device))
    for tool in ("connect_linux_native", "connect_win_native", "start_remote_server"):
        if prop_of(tool, "gpu_backend").get("enum") != [""] + rna_backend:
            problems.append((tool, "gpu_backend", prop_of(tool, "gpu_backend").get("enum"), rna_backend))
    if prop_of("connect_mac_native", "device").get("enum") != [""] + rna_device:
        problems.append(("connect_mac_native", "device"))
    cases = (
        ("list_profiles", {"kind": " scene "}, "kind", "SCENE"),
        ("save_profile", {"kind": "material", "name": "x"}, "kind", "MATERIAL"),
        ("load_profile", {"kind": "Pin", "name": "x"}, "kind", "PIN"),
        ("clear_profile_path", {"kind": "connection"}, "kind", "CONNECTION"),
        ("populate_example", {"example": "x", "target": "current"}, "target", "CURRENT"),
        ("move_pin_vertex_group", {"group_uuid": "u", "vertex_group_identifier": "a::b",
                                   "direction": "down"}, "direction", "DOWN"),
        ("connect_linux_native", {"path": "p", "device": "cpu", "gpu_backend": "Cuda"},
         "device", "CPU"),
        ("connect_linux_native", {"path": "p", "device": "", "gpu_backend": " rocm"},
         "gpu_backend", "ROCM"),
        ("connect_linux_native", {"path": "p", "device": "  "}, "device", ""),
    )
    for tool, args, name, want in cases:
        try:
            got = converted(tool, **args)[name]
        except Exception as exc:
            got = type(exc).__name__ + ": " + str(exc)
        if got != want:
            problems.append((tool, name, args[name], got, want))
    for tool, args, name in (
        ("list_profiles", {"kind": "SCENES"}, "kind"),
        ("populate_example", {"example": "x", "target": "OLD"}, "target"),
        ("connect_linux_native", {"path": "p", "device": "TPU"}, "device"),
        ("connect_linux_native", {"path": "p", "gpu_backend": "METAL"}, "gpu_backend"),
        ("move_pin_vertex_group", {"group_uuid": "u", "vertex_group_identifier": "a::b",
                                   "direction": ""}, "direction"),
    ):
        try:
            converted(tool, **args)
            problems.append((tool, name, "accepted", args))
        except dec.ValidationError:
            pass
    # Spellings of arguments bound to nothing: the statistics channel, the
    # export value, the map parameter.
    for tool, name, text, want in (
        ("get_object_statistics_series", "channel", " speed ", "SPEED"),
        ("export_statistics_csv", "value", "surface_area", "SURFACE_AREA"),
        ("add_material_map", "parameter", "Young-Mod", "young-mod"),
        ("set_material_map", "parameter", " PRESSURE", "pressure"),
        ("set_scene_keyframe", "setting", " Air_Density ", "air_density"),
        ("remove_scene_keyframe", "setting", "GRAVITY", "gravity"),
        ("set_intersection_allowance_objects", "allowance", " Inter_Object", "inter_object"),
    ):
        got = rna.canonical_arguments(tool, original(tool), {name: text})[name]
        if got != want:
            problems.append((tool, name, text, got, want))
        offered = prop_of(tool, name).get("enum")
        if not offered or ("pressure" in offered):
            problems.append((tool, name, "enum", offered))
    check("I_enum_arguments_state_what_they_take", not problems, problems)

    # ---------------------------------------------------------------- J
    # 'pressure' is not offered and is refused with its own reason, in any case.
    grp = call("create_group", {"name": "Gmap", "type": "SHELL"})
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2)
    bpy.context.active_object.name = "MapObj"
    call("add_objects_to_group", {"group_uuid": grp["group_uuid"], "object_names": ["MapObj"]})
    pressure = [call("add_material_map", {
        "group_uuid": grp["group_uuid"], "parameter": text,
        "source_type": "VERTEX_GROUP", "source_name": "w", "target_value": 2.0})
        for text in ("pressure", "PRESSURE", " Pressure ")]
    maps_after_refusals = call("list_material_maps", {"group_uuid": grp["group_uuid"]})
    mapped = call("add_material_map", {
        "group_uuid": grp["group_uuid"], "parameter": " Young-Mod ",
        "source_type": "VERTEX_GROUP", "source_name": "w", "target_value": 2.0})
    maps_after = call("list_material_maps", {"group_uuid": grp["group_uuid"]})
    stored = [m.get("parameter") for m in maps_after.get("maps", [])]
    check("J_pressure_is_not_a_map_parameter",
          all(r_.get("status") == "error" and "spatial map" in r_.get("message", "")
              for r_ in pressure)
          and not maps_after_refusals.get("maps")
          and mapped.get("status") == "success" and stored == ["young-mod"],
          {"pressure": [r_.get("message", "")[:60] for r_ in pressure],
           "mapped": mapped.get("message"), "stored": stored})

    # ---------------------------------------------------------------- K
    # A key sits on a Blender frame the simulation can start on: Starting Frame's
    # minimum (0) or later; a simulation starting at 0 is keyed at 0.
    scene_keys_before = call("list_scene_keyframes", {})["keyframes"]
    refused_frames = {
        (tool, frame): call(tool, args | {"frame": frame})
        for frame in (-1, -100)
        for tool, args in (
            ("set_scene_keyframe", {"setting": "air_density", "value": 0.005}),
            ("set_group_material_keyframe",
             {"group_uuid": grp["group_uuid"], "property_name": "friction", "value": 0.2}),
        )
    }
    untouched = (call("list_scene_keyframes", {})["keyframes"] == scene_keys_before
                 and call("list_group_material_keyframes",
                          {"group_uuid": grp["group_uuid"]})["keyframes"] == {})
    kept_density = state.air_density
    first = {
        "scene": call("set_scene_keyframe", {"setting": "air_density", "value": 0.005, "frame": 0}),
        "group": call("set_group_material_keyframe", {
            "group_uuid": grp["group_uuid"], "property_name": "friction",
            "value": 0.2, "frame": 0}),
    }
    keyed = (call("list_scene_keyframes", {})["keyframes"].get("air_density"),
             call("list_group_material_keyframes",
                  {"group_uuid": grp["group_uuid"]})["keyframes"].get("friction"))
    check("K_keyframes_start_at_the_earliest_start_frame",
          all(r_.get("status") == "error" and "frame" in r_.get("message", "")
              for r_ in refused_frames.values())
          and untouched
          and all(r_.get("status") == "success" for r_ in first.values())
          and all(k and k[0]["frame"] == 0.0 for k in keyed)
          and prop_of("set_scene_keyframe", "frame").get("minimum")
          == state.bl_rna.properties["frame_start"].hard_min == 0
          and prop_of("set_group_material_keyframe", "frame").get("minimum") == 0,
          {"refused": {str(k): v.get("message") for k, v in refused_frames.items()},
           "untouched": untouched, "first": first, "keyed": keyed})

    # ---------------------------------------------------------------- L
    # get_group_objects reports a hinge and tetrahedralizer settings for an
    # object of every group type; the writers take back what is held.
    shell = call("create_group", {"name": "Gshell", "type": "SHELL"})["group_uuid"]
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2)
    bpy.context.active_object.name = "Hinged"
    call("add_objects_to_group", {"group_uuid": shell, "object_names": ["Hinged"]})
    row = call("get_group_objects", {"group_uuid": shell})["objects"][0]
    hinge, tet = row["pdrd_hinge"], row["tet"]
    wrote_hinge = call("set_pdrd_hinge", {
        "group_uuid": shell, "object_name": "Hinged",
        "enable": hinge["enabled"], "pca_axis": hinge["pca_axis"]})
    wrote_tet = call("set_object_tet_settings", {
        "group_uuid": shell, "object_name": "Hinged",
        "tet_backend": tet["backend"], **tet["overrides"]})
    changed = {
        "hinge_on": call("set_pdrd_hinge", {"group_uuid": shell, "object_name": "Hinged",
                                            "enable": True}),
        "hinge_axis": call("set_pdrd_hinge", {
            "group_uuid": shell, "object_name": "Hinged", "enable": False,
            "pca_axis": (hinge["pca_axis"] + 1) % 3}),
        "tet_backend": call("set_object_tet_settings", {
            "group_uuid": shell, "object_name": "Hinged",
            "tet_backend": "TETGEN" if tet["backend"] == "FTETWILD" else "FTETWILD"}),
        "tet_value": call("set_object_tet_settings", {
            "group_uuid": shell, "object_name": "Hinged", "ftetwild_epsilon": 0.0123}),
    }
    after = call("get_group_objects", {"group_uuid": shell})["objects"][0]
    # An override that is on, on an object whose group is not SOLID.
    solid = call("create_group", {"name": "Gsolid", "type": "SOLID"})["group_uuid"]
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.active_object.name = "Cubic"
    call("add_objects_to_group", {"group_uuid": solid, "object_names": ["Cubic"]})
    set_on = call("set_object_tet_settings", {
        "group_uuid": solid, "object_name": "Cubic", "tet_backend": "TETGEN",
        "tetgen_min_ratio": 1.5})
    retyped = call("set_group_type", {"group_uuid": solid, "type": "SHELL"})
    row2 = [o for o in call("get_group_objects", {"group_uuid": solid})["objects"]][0]
    again = call("set_object_tet_settings", {
        "group_uuid": solid, "object_name": "Cubic",
        "tet_backend": row2["tet"]["backend"], **row2["tet"]["overrides"]})
    moved = call("set_object_tet_settings", {
        "group_uuid": solid, "object_name": "Cubic", "tetgen_min_ratio": 1.25})
    row3 = call("get_group_objects", {"group_uuid": solid})["objects"][0]
    check("L_reported_hinge_and_tet_are_taken_back",
          ok(wrote_hinge) and ok(wrote_tet)
          and all(r_.get("status") == "error" for r_ in changed.values())
          and after["pdrd_hinge"] == hinge and after["tet"] == tet
          and ok(set_on) and ok(retyped)
          and row2["tet"]["overrides"].get("tetgen_min_ratio") == 1.5
          and ok(again) and moved.get("status") == "error"
          and row3["tet"] == row2["tet"],
          {"hinge": wrote_hinge.get("message"), "tet": wrote_tet.get("message"),
           "changed": {k: v.get("message") for k, v in changed.items()},
           "again": again.get("message"), "moved": moved.get("message"),
           "row2": row2["tet"], "retyped": retyped.get("message")})

    # ---------------------------------------------------------------- L2
    # The locks get_group_objects reports for a STATIC object are taken back
    # whole; a different value is still refused.
    static = call("create_group", {"name": "Gstatic", "type": "STATIC"})["group_uuid"]
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.active_object.name = "Wall"
    call("add_objects_to_group", {"group_uuid": static, "object_names": ["Wall"]})
    locks = call("get_group_objects", {"group_uuid": static})["objects"][0]["locks"]
    held_back = call("set_object_locks", {
        "group_uuid": static, "object_name": "Wall", **locks})
    empty_call = call("set_object_locks", {"group_uuid": static, "object_name": "Wall"})
    changed_lock = call("set_object_locks", {
        "group_uuid": static, "object_name": "Wall",
        "lock_translation_enable": not locks["lock_translation_enable"]})
    axis_lock = call("set_object_locks", {
        "group_uuid": static, "object_name": "Wall",
        "lock_translation_axis": [0.0, 1.0, 0.0]})
    locks_after = call("get_group_objects", {"group_uuid": static})["objects"][0]["locks"]
    check("L2_reported_locks_are_taken_back_on_static",
          ok(held_back)
          and empty_call.get("status") == "error"
          and "Nothing to set" in empty_call.get("message", "")
          and changed_lock.get("status") == "error"
          and axis_lock.get("status") == "error"
          and "dynamic group" in changed_lock.get("message", "")
          and locks_after == locks,
          {"held_back": held_back.get("message"), "empty": empty_call.get("message"),
           "changed": changed_lock.get("message"), "axis": axis_lock.get("message"),
           "locks": locks, "after": locks_after})

    # ---------------------------------------------------------------- L3
    # An enum value inside a dict argument is read by the same rule.
    spelled_value = call("set_group_material_properties", {
        "group_uuid": shell, "properties": {"bend_rest_angle_source": " from_geometry "}})
    held_source = call("get_group_material_properties", {"group_uuid": shell}
                       )["properties"]["bend_rest_angle_source"]["value"]
    wrong_value = call("set_group_material_properties", {
        "group_uuid": shell, "properties": {"bend_rest_angle_source": "FROM"}})
    ssh_state = __import__(pkg + ".models.groups", fromlist=["get_addon_data"]
                           ).get_addon_data(bpy.context.scene).ssh_state
    ssh_state.native_device = "GPU"
    spelled_setting = call("set_connection_settings", {"settings": {"native_device": " cpu "}})
    held_device = ssh_state.native_device
    wrong_setting = call("set_connection_settings", {"settings": {"native_device": "tpu"}})
    ssh_state.native_device = "GPU"
    check("L3_enum_values_in_a_dict_are_read_by_the_one_rule",
          ok(spelled_value) and held_source == "FROM_GEOMETRY"
          and wrong_value.get("status") == "error"
          and ok(spelled_setting) and held_device == "CPU"
          and wrong_setting.get("status") == "error",
          {"value": spelled_value.get("message"), "held": held_source,
           "wrong": wrong_value.get("message"), "setting": spelled_setting.get("message"),
           "device": held_device, "wrong_setting": wrong_setting.get("message")})

    # ---------------------------------------------------------------- M
    # The debug tools: Delete Log deletes the file the field holds and no
    # other; a server script that would lose words is refused.
    folder = tempfile.mkdtemp(prefix="bl_mcp_audit_")
    mine = os.path.join(folder, "mine.log")
    other = os.path.join(folder, "other.log")
    for path in (mine, other):
        with open(path, "w") as handle:
            handle.write("x\n")
    state.log_file_path = ""
    none_held = call("delete_log_file", {"log_file_path": mine})
    state.log_file_path = mine
    wrong = call("delete_log_file", {"log_file_path": other})
    blank = call("delete_log_file", {"log_file_path": ""})
    survivors = (os.path.exists(mine), os.path.exists(other))
    right = call("delete_log_file", {"log_file_path": mine})
    gone = (os.path.exists(mine), os.path.exists(other), state.log_file_path)
    twice = call("delete_log_file", {"log_file_path": mine})
    state.server_script = "--kept 1"
    scripts = {text: call("execute_server_command", {"server_script": text})
               for text in ("stray", "--key", "--a 1 2", "x --a 1", "--a --b 2")}
    script_msgs = {t: r_.get("message", "") for t, r_ in scripts.items()}
    ok_script = call("execute_server_command", {"server_script": "--request list"})
    check("M_debug_tools_do_what_the_panel_does",
          none_held.get("status") == "error" and wrong.get("status") == "error"
          and blank.get("status") == "error" and survivors == (True, True)
          and ok(right) and gone == (False, True, mine)
          and twice.get("status") == "error" and "does not exist" in twice.get("message", "")
          and all(r_.get("status") == "error" and "would not be sent" in r_.get("message", "")
                  for r_ in scripts.values())
          and "would not be sent" not in ok_script.get("message", "")
          and state.server_script == "--kept 1",
          {"none": none_held.get("message"), "wrong": wrong.get("message"),
           "blank": blank.get("message"), "survivors": survivors, "gone": gone,
           "scripts": script_msgs, "ok_script": ok_script.get("message")})
    for path in (mine, other):
        if os.path.exists(path):
            os.remove(path)
    os.rmdir(folder)

    # ---------------------------------------------------------------- N
    # The timeline follows the solve to its last frame, and Blender stores the
    # nearest frame it has for one past its last: a range that ends there is
    # refused, judged on the start and count the call leaves.
    last = bpy.context.scene.bl_rna.properties["frame_end"].hard_max
    state.frame_start, state.frame_count = 1, 180
    past_count = call("set_scene_parameters", {"frame_start": 1, "frame_count": last + 1})
    past_start = call("set_scene_parameters", {"frame_start": last - 5, "frame_count": 10})
    unchanged = (state.frame_start, state.frame_count) == (1, 180)
    edge = call("set_scene_parameters", {"frame_start": 1, "frame_count": last})
    edge_end = bpy.context.scene.frame_end
    call("set_scene_parameters", {"frame_start": last - 99, "frame_count": 100})
    count_alone = call("set_scene_parameters", {"frame_count": 101})
    start_alone = call("set_scene_parameters", {"frame_start": last - 98})
    held = (state.frame_start, state.frame_count)
    check("N_a_range_past_the_timeline_is_refused",
          all(r_.get("status") == "error" and "timeline" in r_.get("message", "")
              for r_ in (past_start, count_alone, start_alone))
          # A count past the last frame is past Frame Count's own hard max,
          # which refuses it by name before the range is judged.
          and past_count.get("status") == "error"
          and "frame_count" in past_count.get("message", "")
          and unchanged and ok(edge) and edge_end == last
          and held == (last - 99, 100) and last == 1048574,
          {"past_count": past_count.get("message"), "past_start": past_start.get("message"),
           "count_alone": count_alone.get("message"), "start_alone": start_alone.get("message"),
           "edge": edge.get("message"), "edge_end": edge_end, "held": held})
    call("set_scene_parameters", {"frame_start": 1, "frame_count": 180})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    if result.get("errors"):
        return r.failed(result["errors"])
    return r.report_named_checks(result.get("checks", {}))
