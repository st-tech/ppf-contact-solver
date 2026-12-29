# File: mcp/prompts.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Prompt templates served over MCP.
#
# A prompt here is a short, user-selected starting point for a workflow the
# add-on supports end to end. Each one names the ordered steps and leaves the
# detail to the tools: every tool's description and input schema come from the
# handler that implements it, so the prompt carries no second copy of them
# that could drift.
#
# The `prompts` capability is only advertised because these exist: a server
# that declares the capability must answer `prompts/list` and `prompts/get`.

from __future__ import annotations

from typing import Any

from ..core.limits import MAX_TIMELINE_FRAME
from .protocol import INVALID_PARAMS, ProtocolError

# Each entry: the advertised descriptor, plus a body builder taking the
# validated arguments. `arguments` follows the PromptArgument schema, and the
# `title` is the human-readable label a client shows in a prompt picker.
_PROMPTS: dict[str, dict[str, Any]] = {
    # [feature] prompt:run_simulation
    "run_simulation": {
        "title": "Run a simulation end to end",
        "description": (
            "Take a Blender scene from an unconfigured state to fetched "
            "simulation results, in the order the add-on requires."
        ),
        "arguments": [
            {
                "name": "backend",
                "description": (
                    "Where the solver runs: ssh, docker, linux_native, "
                    "win_native or mac_native. Case and spaces around the "
                    "text are ignored."
                ),
                "required": False,
            },
            {
                "name": "frames",
                "description": (
                    "How many frames to solve, from 10 to 1048574 (the "
                    "Frame Count field's least and the timeline's last frame)."
                ),
                "required": False,
            },
        ],
    },
    # [feature] prompt:pin_and_constrain
    "pin_and_constrain": {
        "title": "Pin and constrain an object",
        "description": (
            "Hold part of a mesh in place, or drive it along a path, using "
            "the add-on's two pin kinds and its collider and merge tools."
        ),
        "arguments": [
            {
                "name": "object_name",
                "description": "The Blender object to constrain.",
                "required": True,
            },
            {
                "name": "intent",
                "description": (
                    "What the constraint is for: hold, drive, stitch, or "
                    "collide. Case and spaces around the text are ignored."
                ),
                "required": False,
            },
        ],
    },
    # [feature] prompt:tune_parameters
    "tune_parameters": {
        "title": "Tune solver parameters",
        "description": (
            "Choose scene and material parameters for a stated goal, and "
            "read back what the solver actually received."
        ),
        "arguments": [
            {
                "name": "goal",
                "description": (
                    "What to change, for example 'softer cloth', 'faster "
                    "solve', or 'less stretch'."
                ),
                "required": True,
            },
        ],
    },
    # [feature] prompt:diagnose_failure
    "diagnose_failure": {
        "title": "Diagnose a failed or stalled solve",
        "description": (
            "Work through a solver failure from its reported symptom to the "
            "authoring or parameter cause."
        ),
        "arguments": [
            {
                "name": "symptom",
                "description": (
                    "What was observed: a crash kind, a hang, zero frames "
                    "written, or a visibly wrong result."
                ),
                "required": True,
            },
        ],
    },
}


def _text(role: str, body: str) -> dict[str, Any]:
    return {"role": role, "content": {"type": "text", "text": body}}


def _run_simulation(args: dict[str, str]) -> list[dict[str, Any]]:
    backend = (
        f"the {args['backend']} backend"
        if "backend" in args
        else "this machine's native backend"
    )
    connect = (
        f"connect_{args['backend']}"
        if "backend" in args
        else "the connect tool of the backend (connect_ssh, connect_docker, "
        "connect_linux_native, connect_win_native or connect_mac_native)"
    )
    frames = (
        f"{args['frames']} frames"
        if "frames" in args
        else "the scene's configured frame range"
    )
    frame_step = (
        f"Set frame_count to {args['frames']} with set_scene_parameters, "
        if "frames" in args
        else "Set the scene parameters with set_scene_parameters, "
    )
    return [
        _text(
            "user",
            f"Set up and run a simulation in this Blender scene on "
            f"{backend}, solving {frames}.\n\n"
            "Follow the add-on's required order and stop at the first step "
            "that reports an error rather than continuing:\n"
            f"1. Call {connect}, then start_remote_server, and poll "
            "get_connection_info until it reports the connection made and the "
            "server running. A transfer needs the server up.\n"
            "2. Create an object group for each kind of material with "
            "create_group (its type is an argument), and assign the "
            "participating objects with add_objects_to_group.\n"
            "3. Apply constraints: pins (add_pin_vertex_group), invisible "
            "colliders (add_invisible_wall, add_invisible_sphere) and merge "
            "pairs (snap_to_vertices).\n"
            f"4. {frame_step}then the per-group material parameters with "
            "set_group_material_properties.\n"
            "5. Call transfer_data, which encodes and uploads the scene. "
            "Poll get_remote_status until the build ends. Then call "
            "run_simulation and poll get_remote_status until the run ends.\n"
            "6. Call fetch_animation, then read get_fetch_status.\n\n"
            "Read each tool's description and input schema first. Before "
            "transferring, check the mesh resolution with "
            "get_average_edge_length and get_object_bounding_box_diagonal. "
            "Scan with scan_meshes and repair what it finds. Push apart "
            "overlapping SOLID and PDRD objects with resolve_intersections. "
            "The build refuses both problems.",
        )
    ]


# What each intent of pin_and_constrain is done with, by tool: the argument
# says what the constraint is for, so the text it renders names the tools that
# serve that intent (a pin for hold and drive, a merge pair for stitch, a
# collider for collide) rather than the same pin text for all four.
_INTENT_STEPS = {
    "hold": (
        "Intent hold: keep part of the mesh where it is. Add the pin with "
        "add_pin_vertex_group. It holds exactly until set_pin_settings turns "
        "use_pull on, which makes it a spring of pull_strength."
    ),
    "drive": (
        "Intent drive: move the pinned vertices over time. Use "
        "add_pin_operation (list_pin_operations shows the composing order), "
        "add_pin_keyframe, capture_pin_deformation or set_pin_animation. "
        "Their descriptions state which combine on one pin."
    ),
    "stitch": (
        "Intent stitch: sew the object to another. snap_to_vertices moves "
        "object_a to object_b and registers the stitched pair. add_merge_pair "
        "registers without moving; resnap_merge_pair then builds the stitch. "
        "list_merge_pairs shows whether each stitch can reach the solver. "
        "set_merge_pair_properties sets stitch_stiffness, or weld to join "
        "two shells into one mesh along the seam. To sew a run of edges of one "
        "shell to a run of another, edge by edge, use get_edge_run to find the "
        "vertex chains, then sew_seam; list_seams, update_seam, remove_seam and "
        "rebuild_seams manage the seams; suggest_seams finds the runs that match "
        "and bring_pieces_together moves piece A to the solver's safe gap; arrange_on brings all sewn pieces round the figure to a clean start. "
        "With weld on, sew_seam's or update_seam's fold_angle folds a seam, as a "
        "collar's leaf over its stand. set_fold_lines folds edges inside a piece, "
        "as a pleat, a pressed crease or a lapel; list_fold_lines reads them. "
        "add_stitch_line adds a row of thread that stiffens or puckers the cloth. "
        "add_rest_angle_map lets the cloth start weakly wrinkled. "
        "run_simulation with passes above 1 simulates several times and adds triangles where the cloth needs them. "
        "add_finished_view shows the sewn pieces as one garment, seams joined. "
        "fasten puts a button or another trimming on the cloth; unfasten takes it off. "
        "topstitch draws a row of stitches beside a seam or an edge, or along a path on the pattern, and bar_tack a short dense zigzag. "
        "buttonhole draws a worked buttonhole; the cloth is not cut. "
        "turn_edge makes a hem, a cuff or a collar edge double and round in the finished view. "
        "tack holds two pieces together at one spot in the simulation, as that button would."
    ),
    "collide": (
        "Intent collide: stop the object passing through something. Use "
        "add_invisible_wall or add_invisible_sphere, moved with "
        "add_collider_keyframe. A moving mesh collider belongs to a STATIC "
        "group, driven with add_static_op. add_collision_window limits the "
        "frames of a dynamic object's contact."
    ),
}


def _pin_and_constrain(args: dict[str, str]) -> list[dict[str, Any]]:
    intent = args.get("intent", "hold")
    return [
        _text(
            "user",
            f"Constrain the object '{args['object_name']}' with intent: "
            f"{intent}.\n\n"
            "The add-on has exactly two pin kinds. A pull pin is a soft "
            "spring, the only compliant hold. A fix pin is an exact boundary "
            "condition, and no stiffness value softens it. set_pin_settings "
            "makes a pull pin (use_pull, pull_strength).\n\n"
            "Pins are driven by operations (move, spin, scale, torque), "
            "keyframes, or deformations. Not every pair combines on one "
            "pin.\n\n"
            "Read the descriptions of the pin, invisible-collider and "
            "merge-pair tools before choosing one: they state which intent "
            "each serves. A pin belongs to a dynamics group, so read "
            f"get_scene_info to see whether '{args['object_name']}' is in "
            "one, and if it is not, make one with create_group and assign "
            "the object with add_objects_to_group. A mesh pin names a "
            "vertex group of the mesh, so read list_vertex_groups, or "
            "create one from vertex indices with create_vertex_group, "
            "before add_pin_vertex_group.\n\n"
            + _INTENT_STEPS[intent],
        )
    ]


def _tune_parameters(args: dict[str, str]) -> list[dict[str, Any]]:
    return [
        _text(
            "user",
            f"Adjust this scene's solver parameters for the goal: "
            f"{args['goal']}.\n\n"
            "Read the parameter tools' input schemas for units and ranges "
            "before choosing any value. Change one group of parameters at a "
            "time. Then read back what the solver received. Scene and "
            "per-group material parameters use different tools.",
        )
    ]


def _diagnose_failure(args: dict[str, str]) -> list[dict[str, Any]]:
    return [
        _text(
            "user",
            f"Diagnose this solver failure. Reported symptom: "
            f"{args['symptom']}.\n\n"
            "Establish the facts first: frames written, solver output, and "
            "whether it reported a crash kind or just stopped "
            "progressing.\n\n"
            "Read the solver status and console tools' output for what the "
            "run wrote and why it stopped. Several "
            "failures are authoring problems rather than solver problems, so "
            "check the scene's geometry and constraints before changing any "
            "parameter.",
        )
    ]


_BUILDERS = {
    "run_simulation": _run_simulation,
    "pin_and_constrain": _pin_and_constrain,
    "tune_parameters": _tune_parameters,
    "diagnose_failure": _diagnose_failure,
}


# The arguments whose description names the values they take.
_CHOICES = {
    "backend": ("ssh", "docker", "linux_native", "win_native", "mac_native"),
    "intent": ("hold", "drive", "stitch", "collide"),
}


# The last frame a Blender timeline can hold, and the fewest frames the Frame
# Count field takes (set_scene_parameters refuses fewer). bl_mcp_prompts holds
# both to the properties they mirror.
_MAX_FRAMES = MAX_TIMELINE_FRAME
_MIN_FRAMES = 10


def _frame_count(value: str) -> int | None:
    """The frame count *value* names, read by the rule of every tool's
    integer argument, or None when it names none in range."""
    from .decorators import whole_number_text

    number = whole_number_text(value)
    if number is None or not _MIN_FRAMES <= number <= _MAX_FRAMES:
        return None
    return number


def _check_value(name: str, value: str) -> str:
    """The argument value as the prompt offers it, or a refusal.

    A value that names a choice is read by the rule of every tool enum
    (decorators.canonical_choice): the choice, or its letters in another case
    or with spaces around them. Any other text is refused.
    """
    from .decorators import canonical_choice, clipped_repr

    choices = _CHOICES.get(name)
    if choices is not None:
        member = canonical_choice(value, choices)
        if member is None:
            raise ProtocolError(
                INVALID_PARAMS,
                f"Prompt argument {name!r} must be one of "
                f"{', '.join(choices)}, got {value!r}",
            )
        return member
    if name != "frames":
        return value
    frames = _frame_count(value)
    if frames is None:
        raise ProtocolError(
            INVALID_PARAMS,
            "Prompt argument 'frames' must be a whole number of frames from "
            f"{_MIN_FRAMES} to {_MAX_FRAMES}, got {clipped_repr(value)}",
        )
    return str(frames)


def list_prompts() -> list[dict[str, Any]]:
    """Every prompt this server offers, in a deterministic order."""
    return [
        {
            "name": name,
            "title": spec["title"],
            "description": spec["description"],
            "arguments": spec["arguments"],
        }
        for name, spec in sorted(_PROMPTS.items())
    ]


def get_prompt(name: Any, arguments: Any) -> dict[str, Any]:
    """Render the prompt *name* with *arguments*.

    Raises ProtocolError with INVALID_PARAMS when the name is unknown, an
    argument is not one the prompt takes or is not a string, or a required
    argument is absent, so an unusable prompt fails at the call rather than
    producing a message with a hole in it or without what the caller asked
    for. An empty or blank string is an argument left unfilled.
    """
    if not isinstance(name, str) or not name:
        raise ProtocolError(
            INVALID_PARAMS, "Invalid params: 'name' must be a non-empty string"
        )
    if name not in _PROMPTS:
        raise ProtocolError(INVALID_PARAMS, f"Unknown prompt: {name!r}")
    if not isinstance(arguments, dict):
        raise ProtocolError(INVALID_PARAMS, "'arguments' must be an object")

    spec = _PROMPTS[name]
    declared = [arg["name"] for arg in spec["arguments"]]
    unknown = sorted(set(arguments) - set(declared))
    if unknown:
        raise ProtocolError(
            INVALID_PARAMS,
            f"Prompt {name!r} takes no argument {', '.join(unknown)}; its "
            f"arguments are: {', '.join(declared)}",
        )
    for key, value in arguments.items():
        if not isinstance(value, str):
            raise ProtocolError(
                INVALID_PARAMS, f"Prompt argument {key!r} must be a string"
            )
    # Blank text fills nothing: a value of only spaces would leave the same
    # hole in the message as an empty one.
    supplied = {
        k: _check_value(k, v) for k, v in arguments.items() if v.strip()
    }
    missing = [
        arg["name"]
        for arg in spec["arguments"]
        if arg.get("required") and arg["name"] not in supplied
    ]
    if missing:
        raise ProtocolError(
            INVALID_PARAMS,
            f"Prompt {name!r} is missing required argument(s): {', '.join(missing)}",
        )

    return {
        "description": spec["description"],
        "messages": _BUILDERS[name](supplied),
    }
