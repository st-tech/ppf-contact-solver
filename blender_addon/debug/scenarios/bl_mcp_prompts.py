# File: scenarios/bl_mcp_prompts.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP prompts capability, against a real Blender.
#
# The server advertises a ``prompts`` capability, which obliges it to answer
# ``prompts/list`` and ``prompts/get``. This scenario drives both against the
# add-on running inside Blender, with the registry loaded exactly as a client
# finds it.
#
# The coverage is DERIVED from ``prompts/list``: every prompt the server
# advertises is fetched, rendered and probed, so a prompt added to
# ``mcp/prompts.py`` is covered without editing this file. Each argument is
# supplied a sentinel value that no template contains on its own, which is what
# makes "the caller's value reached the rendered text" checkable rather than
# assumed.
#
# Assertions:
#   A. ``prompts_list_is_populated_and_cacheable`` -- prompts/list answers with
#      a non-empty list in a typed result carrying ttlMs and cacheScope
#      "public", the scope for content identical for every caller.
#   B. ``entries_declare_name_title_description_and_arguments`` -- every entry
#      carries a non-empty name, title and description plus an arguments array
#      whose members each name themselves and describe themselves, and the
#      names are unique and in sorted order.
#   C. ``every_prompt_renders_a_user_message`` -- prompts/get with every
#      declared argument supplied returns messages whose first entry is a
#      "user" role text message with non-empty text, and echoes the same
#      description the list advertised.
#   D. ``supplied_arguments_reach_the_rendered_text`` -- every required
#      argument's value appears verbatim in the rendered text, and at least one
#      supplied value does for a prompt whose arguments are all optional.
#   E. ``missing_required_argument_is_refused`` -- prompts/get without a
#      required argument is 400 with -32602 whose message names the argument,
#      rather than a message rendered with a hole in it.
#   F. ``unknown_prompt_name_is_refused`` -- an unlisted name is 400 with
#      -32602 whose message quotes the name asked for.
#   G. ``non_object_arguments_are_refused`` -- ``arguments`` that is not an
#      object is 400 with -32602, checked before any rendering.
#   H. ``a_value_not_offered_is_refused`` -- a backend, intent or frame count
#      outside what the argument's description names is refused.
#   I. ``prompts_name_existing_tools_and_arguments`` -- every identifier a
#      prompt writes as code (its text, description and argument descriptions)
#      is a tool from tools/list or an argument of a tool the same prompt
#      names, and every backend it offers has its connect tool.
#   J. ``tool_text_spells_its_arguments_in_full`` -- no tool's description
#      names one of its own arguments by a shortened name.
#   L. ``run_prompt_names_its_steps_in_order`` -- the run_simulation prompt
#      names connect, start_remote_server, groups, constraints, parameters,
#      transfer_data, run_simulation and fetch_animation in that order, and
#      says which tool takes the frame count it was given.
#   M. ``pin_prompt_names_its_steps_in_order`` -- the pin_and_constrain prompt
#      names get_scene_info, create_group, add_objects_to_group,
#      list_vertex_groups, create_vertex_group and add_pin_vertex_group in
#      that order: a pin needs a group before it can be added.
#   N. ``each_intent_names_the_tools_that_serve_it`` -- the pin_and_constrain
#      prompt renders a different text for each of hold, drive, stitch and
#      collide, and each names the tools of its own intent (a merge pair for
#      stitch, an invisible collider for collide), so the argument changes
#      what the prompt says and not only the line that echoes it.
#   K. ``blank_argument_is_unfilled`` -- a value of only spaces is an argument
#      left unfilled, as an empty one is: a required one is refused by name
#      instead of rendering "for the goal:   .", an optional one renders as
#      if absent instead of being refused as no offered choice.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# RUNS ON THE REAL BACKEND, established by RUNNING it rather than by reading
# it. It drives the addon's in-process MCP server and never asks the solver to
# step, so nothing in it is backend-specific. A rig run against a CPU build
# passed it, and that run is the evidence this line rests on.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
# Declaring it here rather than returning a pass from run() keeps a
# scenario that never executed from being counted as one that passed.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

# One sentinel per argument name. The suffix keeps the value out of any
# template's own prose, so a match in a rendered message can only come from
# the argument this driver supplied.
SENTINEL = "zz-probe-%s-4f19"
UNLISTED_NAME = "no_such_prompt_zz4f19"
# The arguments that take only the values their description names.
CHOICES = {"backend": "mac_native", "frames": "4719", "intent": "stitch"}

try:
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    result["phases"].append((time.time(), "mcp_started port=%d" % actual_port))

    # ----- A. the advertised list ---------------------------------
    env, resp = mcp_call(pkg, url, "prompts/list", request_id=1)
    res = env.get("result") or {}
    listed = res.get("prompts")
    ok, why = mcp_envelope_ok(env, 1)
    mcp_check(
        result, "A_prompts_list_is_populated_and_cacheable",
        ok
        and isinstance(listed, list)
        and len(listed) > 0
        and isinstance(res.get("ttlMs"), int)
        and res.get("ttlMs") >= 0
        and res.get("cacheScope") == "public",
        {
            "status": resp["status"],
            "envelope_ok": ok,
            "why": why,
            "prompt_count": len(listed) if isinstance(listed, list) else None,
            "ttlMs": res.get("ttlMs"),
            "cacheScope": res.get("cacheScope"),
        },
    )
    if not isinstance(listed, list):
        listed = []
    result["phases"].append((time.time(), "listed %d prompts" % len(listed)))

    # ----- B. the shape of every advertised entry -----------------
    shape_faults = []
    names = []
    for entry in listed:
        if not isinstance(entry, dict):
            shape_faults.append(["<not-an-object>", repr(entry)[:100]])
            continue
        name = entry.get("name")
        names.append(name)
        for field in ("name", "title", "description"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                shape_faults.append([name, "%s is %r" % (field, value)])
        arguments = entry.get("arguments")
        if not isinstance(arguments, list):
            shape_faults.append([name, "arguments is %r" % (arguments,)])
            continue
        for argument in arguments:
            if not isinstance(argument, dict):
                shape_faults.append([name, "argument is %r" % (argument,)])
                continue
            arg_name = argument.get("name")
            if not isinstance(arg_name, str) or not arg_name.strip():
                shape_faults.append([name, "argument name is %r" % (arg_name,)])
                continue
            description = argument.get("description")
            if not isinstance(description, str) or not description.strip():
                shape_faults.append(
                    [name, "%s: description is %r" % (arg_name, description)]
                )
            if not isinstance(argument.get("required", False), bool):
                shape_faults.append(
                    [name, "%s: required is %r" % (arg_name, argument.get("required"))]
                )
    mcp_check(
        result, "B_entries_declare_name_title_description_and_arguments",
        not shape_faults
        and len(names) == len(listed)
        and len(set(names)) == len(names)
        and names == sorted(names),
        {
            "names": names,
            "unique": len(set(names)) == len(names),
            "sorted": names == sorted(names),
            "faults": shape_faults[:10],
        },
    )

    # ----- C and D. render every advertised prompt ----------------
    render_faults = []
    reach_faults = []
    rendered = {}
    reached = {}
    request_id = 10
    for entry in listed:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            continue
        name = entry["name"]
        arguments = entry.get("arguments")
        if not isinstance(arguments, list):
            arguments = []
        supplied = {}
        required = []
        for argument in arguments:
            if not isinstance(argument, dict):
                continue
            arg_name = argument.get("name")
            if not isinstance(arg_name, str) or not arg_name:
                continue
            supplied[arg_name] = CHOICES.get(arg_name, SENTINEL % arg_name)
            if argument.get("required"):
                required.append(arg_name)

        request_id += 1
        env, resp = mcp_call(
            pkg, url, "prompts/get",
            {"name": name, "arguments": supplied},
            request_id=request_id,
        )
        ok, why = mcp_envelope_ok(env, request_id)
        if not ok:
            render_faults.append([name, why, resp["status"]])
            continue
        res = env["result"]
        if res.get("description") != entry.get("description"):
            render_faults.append(
                [name, "description differs from the listed one: %r"
                 % (res.get("description"),)]
            )
        messages = res.get("messages")
        if not isinstance(messages, list) or not messages:
            render_faults.append([name, "messages is %r" % (messages,)])
            continue
        first = messages[0]
        if not isinstance(first, dict):
            render_faults.append([name, "first message is %r" % (first,)])
            continue
        content = first.get("content")
        if not isinstance(content, dict):
            content = {}
        text = content.get("text")
        if first.get("role") != "user":
            render_faults.append([name, "role is %r" % (first.get("role"),)])
        if content.get("type") != "text":
            render_faults.append([name, "content type is %r" % (content.get("type"),)])
        if not isinstance(text, str) or not text.strip():
            render_faults.append([name, "text is %r" % (text,)])
            continue
        rendered[name] = {"messages": len(messages), "text_chars": len(text)}

        # A required argument the render ignores would leave the caller no way
        # to tell the value was dropped, so every one has to appear; a prompt
        # whose arguments are all optional has to spend at least one of them.
        absent = [arg for arg in required if supplied[arg] not in text]
        spent = [arg for arg, value in supplied.items() if value in text]
        reached[name] = sorted(spent)
        if absent or (supplied and not spent):
            reach_faults.append(
                [name, {"absent_required": absent, "spent": sorted(spent),
                        "supplied": sorted(supplied)}]
            )
    mcp_check(
        result, "C_every_prompt_renders_a_user_message",
        not render_faults and len(rendered) == len(listed) and len(rendered) > 0,
        {"rendered": rendered, "faults": render_faults[:10]},
    )
    mcp_check(
        result, "D_supplied_arguments_reach_the_rendered_text",
        not reach_faults and len(rendered) > 0,
        {"spent_values": reached, "faults": reach_faults[:10]},
    )

    # ----- E. a required argument left out ------------------------
    refusal_faults = []
    probed = []
    for entry in listed:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            continue
        arguments = entry.get("arguments")
        if not isinstance(arguments, list):
            continue
        required = [
            argument.get("name")
            for argument in arguments
            if isinstance(argument, dict) and argument.get("required")
        ]
        if not required:
            continue
        name = entry["name"]
        probed.append(name)
        request_id += 1
        env, resp = mcp_call(
            pkg, url, "prompts/get",
            {"name": name, "arguments": {}},
            request_id=request_id,
        )
        err = env.get("error") or {}
        message = err.get("message") or ""
        if resp["status"] != 400 or err.get("code") != -32602:
            refusal_faults.append([name, resp["status"], err])
        elif [arg for arg in required if arg not in message]:
            refusal_faults.append([name, "message names no missing argument", message])
    mcp_check(
        result, "E_missing_required_argument_is_refused",
        not refusal_faults and len(probed) > 0,
        {"probed": probed, "faults": refusal_faults[:10]},
    )

    # ----- F. a name the server never advertised ------------------
    request_id += 1
    env, resp = mcp_call(
        pkg, url, "prompts/get",
        {"name": UNLISTED_NAME, "arguments": {}},
        request_id=request_id,
    )
    err = env.get("error") or {}
    mcp_check(
        result, "F_unknown_prompt_name_is_refused",
        resp["status"] == 400
        and err.get("code") == -32602
        and UNLISTED_NAME in (err.get("message") or ""),
        {"status": resp["status"], "error": err},
    )

    # ----- G. arguments that are not an object --------------------
    probe_name = names[0] if names and isinstance(names[0], str) else UNLISTED_NAME
    request_id += 1
    env, resp = mcp_call(
        pkg, url, "prompts/get",
        {"name": probe_name, "arguments": ["not", "an", "object"]},
        request_id=request_id,
    )
    err = env.get("error") or {}
    mcp_check(
        result, "G_non_object_arguments_are_refused",
        resp["status"] == 400 and err.get("code") == -32602,
        {"name": probe_name, "status": resp["status"], "error": err},
    )

    # ----- H. a value the argument's description does not offer ----
    answers = {}
    for label, name, arguments in (
        ("backend", "run_simulation", {"backend": "cloud"}),
        ("frames_word", "run_simulation", {"frames": "many"}),
        ("frames_zero", "run_simulation", {"frames": "0"}),
        ("frames_nine", "run_simulation", {"frames": "9"}),
        ("frames_past", "run_simulation", {"frames": "1048575"}),
        ("intent", "pin_and_constrain", {"object_name": "Cube", "intent": "glue"}),
        ("empty_is_unfilled", "run_simulation", {"backend": "", "frames": ""}),
        ("accepted", "run_simulation", {"backend": "docker", "frames": "10"}),
        ("spelled", "run_simulation", {"backend": " SSH ", "frames": "0010"}),
        ("intent_spelled", "pin_and_constrain", {"object_name": "Cube", "intent": "Hold"}),
    ):
        request_id += 1
        env, resp = mcp_call(pkg, url, "prompts/get",
                             {"name": name, "arguments": arguments},
                             request_id=request_id)
        answers[label] = (resp["status"], (env.get("error") or {}).get("code"))
    refused = ("backend", "frames_word", "frames_zero", "frames_nine", "frames_past",
               "intent")
    mcp_check(
        result, "H_a_value_not_offered_is_refused",
        all(answers[k] == (400, -32602) for k in refused)
        and answers["empty_is_unfilled"] == (200, None)
        and answers["accepted"] == (200, None)
        and answers["spelled"] == (200, None)
        and answers["intent_spelled"] == (200, None),
        answers,
    )

    # The frame range the prompt offers is the Frame Count field's own.
    import bpy
    from_prompts = __import__(pkg + ".mcp.prompts", fromlist=["_MIN_FRAMES"])
    state_cls = __import__(pkg + ".ui.state", fromlist=["State"]).State
    mcp_check(
        result, "H2_prompt_frames_follow_the_property",
        from_prompts._MIN_FRAMES == state_cls.bl_rna.properties["frame_count"].hard_min
        and from_prompts._MAX_FRAMES == bpy.types.Scene.bl_rna.properties["frame_end"].hard_max,
        {"min": from_prompts._MIN_FRAMES, "max": from_prompts._MAX_FRAMES},
    )

    request_id += 1
    env, resp = mcp_call(pkg, url, "prompts/get",
                         {"name": "run_simulation",
                          "arguments": {"backend": " SSH ", "frames": "0010"}},
                         request_id=request_id)
    text = env["result"]["messages"][0]["content"]["text"]
    mcp_check(
        result, "H3_a_spelled_argument_is_rendered_as_offered",
        "on the ssh backend, solving 10 frames" in text,
        {"text": text[:160]},
    )

    # ----- K. blank text is an argument left unfilled ---------------
    blank = {}
    for label, name, arguments in (
        ("required", "tune_parameters", {"goal": "  "}),
        ("required_tab", "pin_and_constrain", {"object_name": "\t \n"}),
        ("optional", "run_simulation", {"backend": " ", "frames": "  "}),
        ("absent", "run_simulation", {}),
    ):
        request_id += 1
        env, resp = mcp_call(pkg, url, "prompts/get",
                             {"name": name, "arguments": arguments},
                             request_id=request_id)
        err = env.get("error") or {}
        messages = (env.get("result") or {}).get("messages") or [{}]
        blank[label] = {"status": resp["status"], "code": err.get("code"),
                        "message": (err.get("message") or "")[:160],
                        "text": (messages[0].get("content") or {}).get("text", "")}
    mcp_check(
        result, "K_blank_argument_is_unfilled",
        blank["required"]["code"] == -32602 and "goal" in blank["required"]["message"]
        and blank["required_tab"]["code"] == -32602
        and "object_name" in blank["required_tab"]["message"]
        and blank["optional"]["status"] == 200
        and blank["optional"]["text"] == blank["absent"]["text"] != "",
        blank,
    )

    # ----- I. the prompts name only tools and arguments that exist ---
    import re as _re
    env, resp = mcp_call(pkg, url, "tools/list", request_id=900)
    tools = {t["name"]: t for t in (env.get("result") or {}).get("tools", [])}
    def _args_of(tool):
        return set(((tool.get("inputSchema") or {}).get("properties") or {}))
    every_arg = set()
    for tool in tools.values():
        every_arg |= _args_of(tool)
    # An identifier written as code: snake_case with at least one underscore,
    # not part of a path, a URL or a quoted value.
    ident = _re.compile(r"(?<![\w./'\"-])([a-z][a-z0-9]*(?:_[a-z0-9]+)+)(?![\w(])")
    prompt_faults = []
    offered = __import__(pkg + ".mcp.prompts", fromlist=["_CHOICES"])._CHOICES
    request_id = 910
    for entry in listed:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            continue
        supplied = {}
        for argument in entry.get("arguments") or []:
            if isinstance(argument, dict) and isinstance(argument.get("name"), str):
                supplied[argument["name"]] = CHOICES.get(argument["name"], "x")
        request_id += 1
        env, resp = mcp_call(pkg, url, "prompts/get",
                             {"name": entry["name"], "arguments": supplied},
                             request_id=request_id)
        texts = [m.get("content", {}).get("text", "")
                 for m in (env.get("result") or {}).get("messages", [])]
        texts += [entry.get("description", "")]
        texts += [a.get("description", "") for a in entry.get("arguments") or []
                  if isinstance(a, dict)]
        body = " ".join(t for t in texts if isinstance(t, str))
        named_tools = [w for w in ident.findall(body) if w in tools]
        named_args = set()
        for name in named_tools:
            named_args |= _args_of(tools[name])
        for word in ident.findall(body):
            if word in tools or word in named_args:
                continue
            if word in supplied or any(
                    word in values for values in offered.values()):
                # An argument's own name, or a value it offers (checked below
                # against the tools it stands for).
                continue
            prompt_faults.append([entry["name"], word,
                                  "an argument of another tool" if word in every_arg
                                  else "no tool or argument"])
    # Every backend the run_simulation prompt offers has its connect tool.
    for backend in offered["backend"]:
        if "connect_" + backend not in tools:
            prompt_faults.append(["run_simulation", backend, "no connect_" + backend])
    mcp_check(
        result, "I_prompts_name_existing_tools_and_arguments",
        not prompt_faults and len(tools) > 0,
        {"tools": len(tools), "faults": prompt_faults[:20]},
    )

    # ----- J. a tool's text spells its own arguments in full -------
    # A shortened argument name in a description ("prohibit_axis" for
    # lock_rotation_prohibit_axis) names nothing a client can pass.
    short_faults = []
    for name, tool in sorted(tools.items()):
        props = (tool.get("inputSchema") or {}).get("properties") or {}
        texts = [tool.get("description", "")]
        texts += [p.get("description", "") for p in props.values() if isinstance(p, dict)]
        for word in set(ident.findall(" ".join(t for t in texts if isinstance(t, str)))):
            if word in props or word in tools:
                continue
            longer = sorted(p for p in props if p.endswith("_" + word))
            if longer:
                short_faults.append([name, word, longer])
    mcp_check(
        result, "J_tool_text_spells_its_arguments_in_full",
        not short_faults and len(tools) > 0,
        {"faults": short_faults[:20]},
    )

    # ----- L. the run prompt walks the add-on's order ---------------
    # The tools run_simulation names appear in the order the add-on needs
    # them: connect, start the server (a Transfer needs one running), groups,
    # constraints, parameters, transfer, run, fetch.
    env, _ = mcp_call(pkg, url, "prompts/get",
                      {"name": "run_simulation",
                       "arguments": {"backend": "ssh", "frames": "40"}},
                      request_id=990)
    body = " ".join(m.get("content", {}).get("text", "")
                    for m in (env.get("result") or {}).get("messages", []))
    order = ["connect_ssh", "start_remote_server", "get_connection_info",
             "create_group", "add_objects_to_group", "add_pin_vertex_group",
             "set_scene_parameters", "set_group_material_properties",
             "transfer_data", "run_simulation", "fetch_animation"]
    at = [body.find(word) for word in order]
    mcp_check(
        result, "L_run_prompt_names_its_steps_in_order",
        all(i >= 0 for i in at) and at == sorted(at)
        and "frame_count to 40" in body,
        {"positions": dict(zip(order, at))},
    )

    # The pin prompt says a pin lives in a group before it says how to add one.
    env, _ = mcp_call(pkg, url, "prompts/get",
                      {"name": "pin_and_constrain",
                       "arguments": {"object_name": "Cloth"}},
                      request_id=991)
    body = " ".join(m.get("content", {}).get("text", "")
                    for m in (env.get("result") or {}).get("messages", []))
    order = ["get_scene_info", "create_group", "add_objects_to_group",
             "list_vertex_groups", "create_vertex_group", "add_pin_vertex_group"]
    at = [body.find(word) for word in order]
    mcp_check(
        result, "M_pin_prompt_names_its_steps_in_order",
        all(i >= 0 for i in at) and at == sorted(at),
        {"positions": dict(zip(order, at))},
    )

    # The intent changes what the prompt tells a model to call.
    SERVING = {
        "hold": ["add_pin_vertex_group", "set_pin_settings"],
        "drive": ["add_pin_operation", "add_pin_keyframe"],
        "stitch": ["snap_to_vertices", "add_merge_pair", "resnap_merge_pair"],
        "collide": ["add_invisible_wall", "add_invisible_sphere"],
    }
    tails = {}
    for intent_name, wanted in SERVING.items():
        env, _ = mcp_call(pkg, url, "prompts/get",
                          {"name": "pin_and_constrain",
                           "arguments": {"object_name": "Cloth", "intent": intent_name}},
                          request_id=992)
        text = " ".join(m.get("content", {}).get("text", "")
                        for m in (env.get("result") or {}).get("messages", []))
        tails[intent_name] = text.split("\n\n")[-1]
    mcp_check(
        result, "N_each_intent_names_the_tools_that_serve_it",
        all(all(tool in tails[name] for tool in wanted)
            for name, wanted in SERVING.items())
        and len(set(tails.values())) == len(SERVING),
        {"tails": {k: v[:80] for k, v in tails.items()}},
    )

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
