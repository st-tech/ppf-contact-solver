# File: nodes/guard.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What Run Actions has to know about its steps before it starts them. No bpy
# here.
#
# A graph comes with a .blend file, and its actions can call any tool of the
# add-on. So the button asks before a step unless the tool is known to be
# harmless: it only reads, or it is one of the everyday solver steps below.
# A tool added to the add-on later is asked about until it is listed here.
#
# The confirmation hides nothing in silence. Blender cuts the middle out of a
# label that is too wide, so every line is wrapped to fit, unprintable
# characters are spelled out, and what a step has no room for is counted.

from __future__ import annotations

# Everyday steps that run no code of the graph's and delete nothing.
SAFE_TOOLS = frozenset({
    "check_start_pose", "transfer_data", "update_params", "run_simulation", "resume_simulation",
    "resume_simulation_from", "fetch_animation", "save_and_quit_simulation", "update_remote_status", "disconnect",
})

# Tools that run code, a command or a program, or fetch code to run.
RUNS_CODE = frozenset({
    "run_python_script", "execute_shell_command", "execute_server_command", "git_pull_local", "git_pull_remote",
    "compile_project", "install_paramiko", "install_docker", "install_cbor2", "populate_example",
    "start_remote_server", "connect", "connect_ssh", "connect_docker", "connect_linux_native",
    "connect_mac_native", "connect_win_native",
})

# Steps that send the scene to the solver, or connect with the scene's settings.
SENDS = frozenset({"transfer_data", "update_params", "connect", "start_remote_server"})

# Connection settings that do not choose where the solver is or what it runs.
# Any other change, and one of a setting added later, is asked about.
QUIET_SETTINGS = frozenset({"server_idle_timeout", "ping_interval", "native_device", "native_gpu_backend"})

# Steps after which the scene holds no fetched animation.
CLEARS = frozenset({"clear_local_animation", "refine_shells", "restore_original_meshes", "bake_all_animation", "bake_all_single_frame", "populate_example"})


def risk(tool: str, annotations: dict) -> str:
    """Why the button asks before *tool*: "code", "delete", "change", or ""."""
    if tool in RUNS_CODE:
        return "code"
    if annotations.get("destructiveHint"):
        return "delete"
    if tool in SAFE_TOOLS or annotations.get("readOnlyHint"):
        return ""
    return "change"


def _first(steps: list, tools) -> int | None:
    return next((i for i, step in enumerate(steps) if step["tool"] in tools), None)


def _many_passes(step: dict) -> bool:
    """A run of several passes transfers the scene itself."""
    return step["tool"] == "run_simulation" and (step.get("args", {}).get("passes") or 1) > 1


def needs_apply(steps: list) -> bool:
    """Whether the scene is sent before any step applies the graph."""
    at = next((i for i, step in enumerate(steps) if step["tool"] in SENDS or _many_passes(step)), None)
    return at is not None and not any(step["kind"] == "apply_action" for step in steps[:at])


def run_is_blocked(steps: list) -> bool:
    """Whether a fetched animation would refuse the first run_simulation."""
    at = _first(steps, {"run_simulation"})
    return at is not None and _first(steps[:at], CLEARS) is None


def printable(text: str) -> str:
    """*text* with every character that does not show spelled out, such as one
    that reorders the text around it. Line breaks stay."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    return "".join(c if c == "\n" or c.isprintable() else repr(c)[1:-1] for c in text)


def described(args: dict) -> list:
    """A step's arguments as lines, all of them."""
    lines = []
    for name, value in args.items():
        if value is None:
            continue
        first, *rest = printable(str(value)).split("\n")
        lines += [f"{name}: {first}", *(f"    {row}" for row in rest)]
    return lines


def redirect_lines(changes: list) -> list:
    """What to show of the connection settings an Apply would change, or none
    when no change says where the solver is or what it runs."""
    if all(change["setting"] in QUIET_SETTINGS for change in changes):
        return []
    lines = []
    for change in changes:
        lines += described({change["setting"]: change["to"]})
        lines += described({"    was": change["from"]})
    return lines


def wrapped(line: str, fits) -> list:
    """*line* cut into pieces that each satisfy *fits*, with no character
    dropped. A cut is made after a space where one is near."""
    rows = []
    while line and not fits(line):
        low, high = 1, len(line) - 1
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if fits(line[:middle]) else (low, middle - 1)
        space = line.rfind(" ", 0, low)
        at = space + 1 if space > low // 2 else low
        rows.append(line[:at])
        line = line[at:]
    return [*rows, line]


def layout(asks: list, fits, budget: int = 30, per_step: int = 14, steps: int = 10) -> tuple:
    """``(blocks, hidden_lines, hidden_steps)`` of *asks*, each
    ``(title, reason, lines)``, as a dialog shows them. Every shown step keeps
    its heading, and one long step cannot push the next off the screen."""
    room = max(3, min(per_step, budget // max(1, min(len(asks), steps))))
    blocks, hidden = [], 0
    for name, reason, lines in asks[:steps]:
        rows = [row for line in lines for row in wrapped(line, fits)]
        hidden += max(0, len(rows) - room)
        blocks.append((name, reason, rows[:room], max(0, len(rows) - room)))
    return blocks, hidden, max(0, len(asks) - steps)
