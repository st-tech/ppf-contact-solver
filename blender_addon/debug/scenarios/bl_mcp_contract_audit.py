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
#   F. ports_are_ports -- the SSH, Docker and native ports are 1 to 65535 in
#      the schema and in set_connection_settings, which is the panel's field.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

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
    # Arguments that take a spelling in more than one case, or with a space
    # around it, and say so in their description; the schema offers the
    # canonical spelling only where it can state it exactly.
    LENIENT = {
        ("connect_linux_native", "gpu_backend"), ("connect_linux_native", "device"),
        ("connect_win_native", "gpu_backend"), ("connect_win_native", "device"),
        ("connect_mac_native", "device"),
        ("list_profiles", "kind"), ("save_profile", "kind"),
        ("load_profile", "kind"), ("clear_profile_path", "kind"),
        ("populate_example", "target"), ("move_pin_vertex_group", "direction"),
        # Offers 'pressure', which carries its own refusal explaining why
        # a map cannot drive it.
        ("add_material_map", "parameter"), ("set_material_map", "parameter"),
    }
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
    if result.get("errors"):
        return r.failed(result["errors"])
    return r.report_named_checks(result.get("checks", {}))
