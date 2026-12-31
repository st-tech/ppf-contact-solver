# File: scenarios/bl_connection_path_validation.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Backend Connection path validation. A connection path may hold anything its
# filesystem allows, since every command that carries it quotes it; what no
# filename can hold (a control character, and on Windows the characters NTFS
# forbids) makes the panel warn and disables the Connect button. This scenario
# exercises that behavior inside real Blender:
#
#   * core.utils.find_unusable_path_char passes spaces, shell metacharacters,
#     Windows drive letters and ``~/``, flags control characters everywhere,
#     and flags ``<>"|?*`` only for a Windows path;
#     core.utils.find_unusable_solver_root_char also flags ``;`` in a Windows
#     solver root, and nowhere else.
#   * ui.main_panel._draw_path_warning emits a single ERROR line for a bad
#     path and stays silent for a good one (a fake layout records the
#     label() calls, since a real UILayout can't be built outside draw).
#   * ssh.run_command.poll() (the Connect button's enable gate) returns
#     False for a bad path and True for a clean one, for the backend types
#     whose poll has no external-module dependency: the three natives.
#   * the project name is held to a stricter rule (find_invalid_name_char):
#     no spaces, special characters, path separators, and not "." or
#     "..", which name the server's data root or its parent. The same warning
#     line and poll gate apply.
#   * core.utils.windows_path_too_long projects the deepest cache-file path
#     the build writes under a Windows solver root and flags it when it
#     reaches MAX_PATH (260), and ui.main_panel._draw_long_path_warning emits
#     the two-line warning for it. This turns the bare mid-Transfer
#     FileNotFoundError on an over-long Windows path into a warning shown when
#     the path is set. The warning is suppressed when long-path support is
#     enabled system-wide (core.utils.windows_long_paths_enabled), since the
#     limit no longer applies there.
#   * the projection covers the LONGEST cache filename the server composes,
#     not only the shortest. The addon cannot import the frontend, so
#     core/utils.py mirrors that filename; the mirror is checked here against
#     the Rust composer itself (datamodel/mesh.rs tetra_cache_name), so a
#     change to the cache key surfaces as a failing check rather than as a
#     Transfer that dies on a path the panel called acceptable.

from __future__ import annotations

import os
import sys
from pathlib import Path

from . import _runner as r


NEEDS_BLENDER = True
# Connection-path validation UI behavior; backend-agnostic.
BACKENDS = ("real",)

# Directory segments the server puts between the solver root and the
# tetrahedralize cache file (``datamodel/app.rs`` ``compose_data_dir``). The
# branch is ``unknown`` for a packaged Windows build, which is the case the
# guard is for.
_SERVER_CACHE_DIRS = ("local", "share", "ppf-cts", "git-unknown")

# The widest per-object fTetWild override set the Blender encoder can emit,
# with float values rendered the way a float32 property reaches str(). Used
# to ask the composer for the longest filename a build can write.
_WIDEST_TETRA_KWARGS = [
    ("edge_length_fac", "0.05000000074505806"),
    ("epsilon", "0.0010000000474974513"),
    ("stop_energy", "10.0"),
    ("num_opt_iter", "80"),
    ("optimize", "True"),
    ("simplify", "True"),
    ("coarsen", "True"),
]


def _longest_tetra_cache_component() -> int:
    """Length of the longest tetrahedralize cache filename the server writes.

    Read from the Rust composer through the frontend, so this is the value
    the addon's mirror has to match. A tree whose cdylib is not built cannot
    answer the question, and this raises there rather than certifying the
    mirror against nothing.
    """
    repo_root = str(Path(__file__).resolve().parents[3])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from frontend import _rust  # type: ignore[attr-defined]

    hash64 = "f" * 64
    name, _key = _rust.mesh_tetra_cache_key(hash64, [], _WIDEST_TETRA_KWARGS)
    return len(os.path.basename(_rust.mesh_cache_path("/c", hash64, name)))


_DRIVER_BODY = r'''
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


class _FakeLayout:
    """Records label() calls so _draw_path_warning can be exercised without a
    real Blender UILayout (which can't be instantiated outside a draw)."""

    def __init__(self):
        self.labels = []

    def column(self, **kw):
        return self

    def label(self, text="", icon="", **kw):
        self.labels.append((text, icon))


try:
    utils = __import__(pkg + ".core.utils", fromlist=["find_unusable_path_char"])
    main_panel = __import__(pkg + ".ui.main_panel", fromlist=["_draw_path_warning"])
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    def fic(path):
        return utils.find_unusable_path_char(path, windows=False)

    def fic_win(path):
        return utils.find_unusable_path_char(path, windows=True)

    bs = chr(92)  # backslash, kept out of the source to dodge escaping
    win_backslash = "C:" + bs + "ppf-contact-solver" + bs + "build"

    # ---- validator: clean paths pass, dangerous chars are caught ----
    record("validator_clean_unix", fic("/home/user/work") is None,
           {"v": fic("/home/user/work")})
    record("validator_clean_win_fwd", fic("C:/ppf-contact-solver/build") is None,
           {"v": fic("C:/ppf-contact-solver/build")})
    record("validator_clean_win_backslash", fic_win(win_backslash) is None,
           {"v": fic_win(win_backslash)})
    record("validator_tilde_ok", fic("~/work/project") is None,
           {"v": fic("~/work/project")})
    record("validator_space_ok", fic("/home/user/my work") is None,
           {"v": fic("/home/user/my work")})
    awkward = "/data/ppf (1) & O'Brien 100% [x] {y} ^ #! $z ;"
    record("validator_shell_metacharacters_ok",
           fic(awkward) is None and fic_win(awkward) is None,
           {"posix": fic(awkward), "windows": fic_win(awkward)})
    record("validator_control_character_flagged",
           fic("/data\nrun") == "\n" and fic_win("C:/data\trun") == "\t",
           {"posix": fic("/data\nrun"), "windows": fic_win("C:/data\trun")})
    record("validator_windows_forbidden_only_on_windows",
           fic_win("C:/a|b") == "|" and fic_win("C:/a?b") == "?"
           and fic("/a|b") is None,
           {"win_pipe": fic_win("C:/a|b"), "win_q": fic_win("C:/a?b"),
            "posix_pipe": fic("/a|b")})

    # ---- draw helper: warning + hint on bad, silent on good ----
    fl_bad = _FakeLayout()
    bad_ret = main_panel._draw_path_warning(fl_bad, "C:/a|b", windows=True)
    icons_bad = [ic for _, ic in fl_bad.labels]
    record(
        "warning_drawn_on_bad_path",
        bad_ret is True and len(fl_bad.labels) == 1 and icons_bad[0] == "ERROR",
        {"ret": bad_ret, "labels": fl_bad.labels},
    )

    fl_good = _FakeLayout()
    good_ret = main_panel._draw_path_warning(
        fl_good, "/home/user/my work (1) & co", windows=False)
    record(
        "warning_silent_on_good_path",
        good_ret is False and len(fl_good.labels) == 0,
        {"ret": good_ret, "labels": fl_good.labels},
    )

    # ---- Connect button poll() gate (real operator) ----
    # The native poll branches do not require paramiko or docker, so the gate
    # is exercised purely through path validity plus the project name.
    root = groups.get_addon_data(bpy.context.scene)
    root.state.project_name = "path_validation"
    props = root.ssh_state

    def connect_enabled():
        return bool(bpy.ops.ssh.run_command.poll())

    # A NATIVE PATH IS HELD TO WHAT ITS FILESYSTEM ALLOWS. A space or a shell
    # metacharacter is ordinary in a path ("C:/Program Files (x86)/...",
    # "/Users/me/My Work"), and every place it reaches a shell quotes it. The
    # remote types follow the same rule through the predicate checks below
    # rather than through poll(), which needs paramiko for them.
    props.server_type = "LINUX_NATIVE"
    props.linux_native_path = "/home/user/work"
    record("poll_linux_native_clean_enabled", connect_enabled() is True,
           {"path": props.linux_native_path})
    props.linux_native_path = "/home/user/my work"
    record("poll_linux_native_space_enabled", connect_enabled() is True,
           {"path": props.linux_native_path})
    props.linux_native_path = "/data&run (1)"
    record("poll_linux_native_ampersand_enabled", connect_enabled() is True,
           {"path": props.linux_native_path})
    props.linux_native_path = "/data\nrun"
    record("poll_linux_native_newline_disabled", connect_enabled() is False,
           {"path": props.linux_native_path})
    props.linux_native_path = ""
    record("poll_linux_native_empty_disabled", connect_enabled() is False,
           {"path": "<empty>"})

    props.server_type = "WIN_NATIVE"
    props.win_native_path = "C:/ppf-contact-solver/build"
    record("poll_win_clean_enabled", connect_enabled() is True,
           {"path": props.win_native_path})
    props.win_native_path = "C:/Program Files/ppf"
    record("poll_win_space_enabled", connect_enabled() is True,
           {"path": props.win_native_path})
    props.win_native_path = "C:/Program Files (x86)/ppf&run"
    record("poll_win_ampersand_enabled", connect_enabled() is True,
           {"path": props.win_native_path})
    props.win_native_path = "C:/ppf|run"
    record("poll_win_forbidden_char_disabled", connect_enabled() is False,
           {"path": props.win_native_path})

    # A WINDOWS SOLVER ROOT ALSO CANNOT HOLD `;`: its DLL folders go on PATH,
    # which `;` separates, and the distribution's embedded Python does not start
    # from such a folder. Every other Windows path may hold one, and every
    # solver root elsewhere may too, so the refusal is that narrow.
    fsr = utils.find_unusable_solver_root_char
    record("validator_semicolon_refused_only_in_a_windows_solver_root",
           fsr("C:/ppf;run", windows=True) == ";"
           and fsr("/data/ppf;run", windows=False) is None
           and fic_win("C:/keys/id;rsa") is None
           and fsr(awkward.replace(";", ""), windows=True) is None,
           {"win_root": fsr("C:/ppf;run", windows=True),
            "posix_root": fsr("/data/ppf;run", windows=False),
            "win_key": fic_win("C:/keys/id;rsa"),
            "win_root_without_semicolon": fsr(awkward.replace(";", ""), windows=True)})
    props.win_native_path = "C:/ppf (1);run"
    fl_semi = _FakeLayout()
    semi_warned = main_panel._draw_path_warning(
        fl_semi, props.win_native_path, windows=True, solver_root=True)
    record("poll_win_semicolon_disabled_and_warned",
           connect_enabled() is False and semi_warned is True
           and len(fl_semi.labels) == 1,
           {"path": props.win_native_path, "labels": fl_semi.labels})
    props.server_type = "LINUX_NATIVE"
    props.linux_native_path = "/data/ppf (1);run"
    record("poll_linux_native_semicolon_enabled", connect_enabled() is True,
           {"path": props.linux_native_path})


    # ---- project name validator (stricter: no path separators either) ----
    fin = utils.find_invalid_name_char
    record("name_clean", fin("drape_test-01.v2") is None, {"v": fin("drape_test-01.v2")})
    record("name_space", fin("my project") == " ", {"v": fin("my project")})
    record("name_ampersand", fin("proj&run") == "&", {"v": fin("proj&run")})
    record("name_slash_rejected", fin("a/b") == "/", {"v": fin("a/b")})
    # "." and ".." are the data root and its parent on the server, not a
    # project folder of their own: a Delete there removed every project.
    record("name_dot_rejected", fin(".") == ".", {"v": fin(".")})
    record("name_dotdot_rejected", fin(" .. ") == "..", {"v": fin(" .. ")})
    record("name_dots_inside_kept", fin("a..b") is None and fin(".hidden") is None,
           {"a..b": fin("a..b"), ".hidden": fin(".hidden")})

    record("name_aliasing_rejected",
           all(fin(n) is not None for n in
               ("p2 ", " p2", "--x", "scene.", "...", "CON", "nul.txt", "COM3"))
           and all(fin(n) is None for n in ("console", "com10", "-x", "")),
           {n: fin(n) for n in ("p2 ", "--x", "scene.", "...", "CON", "console")})

    # ---- project-name warning helper ----
    fl_name_bad = _FakeLayout()
    name_bad_ret = main_panel._draw_name_warning(fl_name_bad, "my project")
    record(
        "name_warning_drawn_on_bad",
        name_bad_ret is True and len(fl_name_bad.labels) == 1
        and fl_name_bad.labels[0][1] == "ERROR",
        {"ret": name_bad_ret, "labels": fl_name_bad.labels},
    )
    fl_name_good = _FakeLayout()
    name_good_ret = main_panel._draw_name_warning(fl_name_good, "clean_name")
    record(
        "name_warning_silent_on_good",
        name_good_ret is False and len(fl_name_good.labels) == 0,
        {"ret": name_good_ret, "labels": fl_name_good.labels},
    )

    # ---- Windows long-path projection + warning ----
    wptl = utils.windows_path_too_long
    pwcpl = utils.projected_windows_cache_path_len

    def expected_projection(root, project):
        """Longest path the server can write under *root* for *project*.

        Assembled from the composer's own filename length (substituted in
        by the scenario module) plus the server's directory layout, so the
        addon's mirror of that filename is checked, not restated.
        """
        dirs = bs.join(list(SERVER_CACHE_DIRS) + [project, ".cash", ""])
        return len(root) + 1 + len(dirs) + LONGEST_TETRA_CACHE_COMPONENT

    probe_root = "C:" + bs + "probe"
    record("projection_matches_the_server_composer",
           pwcpl(probe_root, "violet") == expected_projection(probe_root, "violet"),
           {"v": pwcpl(probe_root, "violet"),
            "expected": expected_projection(probe_root, "violet"),
            "component": LONGEST_TETRA_CACHE_COMPONENT})

    # The root from the original bug report: 64 characters, which overflows
    # the 260-character limit.
    long_root = ("C:" + bs + "Users" + bs + "alexa" + bs + "Desktop" + bs
                 + "ppf-contact-solver-2026-06-01-13-25-win64")
    record("longpath_flags_reported_case",
           wptl(long_root, "violet") == expected_projection(long_root, "violet"),
           {"v": wptl(long_root, "violet"),
            "expected": expected_projection(long_root, "violet")})
    record("longpath_silent_on_short_root", wptl("C:" + bs + "dev", "violet") is None,
           {"v": wptl("C:" + bs + "dev", "violet")})
    record("longpath_silent_on_empty", wptl("", "violet") is None,
           {"v": wptl("", "violet")})
    # A short root can still overflow via a long project name.
    record("longpath_flags_long_project_name",
           wptl("C:" + bs + "dev", "x" * 120) is not None,
           {"v": wptl("C:" + bs + "dev", "x" * 120)})
    # A 50-character root leaves too little for the longest cache path, so
    # it must warn even though the shortest cache path would still fit.
    root50 = "C:" + bs + "x" * 47
    record("longpath_flags_fifty_char_root",
           len(root50) == 50 and wptl(root50, "violet") is not None,
           {"v": wptl(root50, "violet"), "len": len(root50)})

    # windows_long_paths_enabled() gates the warning; force both states so the
    # draw checks are independent of the host's actual registry setting.
    record("longpaths_enabled_is_bool",
           isinstance(utils.windows_long_paths_enabled(), bool),
           {"v": utils.windows_long_paths_enabled()})

    _orig_lpe = main_panel.windows_long_paths_enabled
    try:
        main_panel.windows_long_paths_enabled = lambda: False
        fl_long = _FakeLayout()
        long_ret = main_panel._draw_long_path_warning(fl_long, long_root, "violet")
        record(
            "longpath_warning_drawn_when_disabled",
            long_ret is True and len(fl_long.labels) == 3
            and fl_long.labels[0][1] == "ERROR"
            and " ".join(text for text, _ in fl_long.labels[1:])
            == "Use a shorter solver path, or enable Windows long paths",
            {"ret": long_ret, "labels": fl_long.labels},
        )
        fl_short = _FakeLayout()
        short_ret = main_panel._draw_long_path_warning(fl_short, "C:" + bs + "dev", "violet")
        record(
            "longpath_warning_silent_on_short",
            short_ret is False and len(fl_short.labels) == 0,
            {"ret": short_ret, "labels": fl_short.labels},
        )
        # With long paths enabled the limit no longer applies: stay silent
        # even for the over-long root.
        main_panel.windows_long_paths_enabled = lambda: True
        fl_enabled = _FakeLayout()
        enabled_ret = main_panel._draw_long_path_warning(fl_enabled, long_root, "violet")
        record(
            "longpath_warning_silent_when_longpaths_enabled",
            enabled_ret is False and len(fl_enabled.labels) == 0,
            {"ret": enabled_ret, "labels": fl_enabled.labels},
        )
    finally:
        main_panel.windows_long_paths_enabled = _orig_lpe

    # ---- Connect button poll() gate on project name ----
    # Hold a known-clean native path so only the project name varies.
    props.server_type = "LINUX_NATIVE"
    props.linux_native_path = "/home/user/work"
    root.state.project_name = "clean_name"
    record("poll_name_clean_enabled", connect_enabled() is True,
           {"name": root.state.project_name})
    root.state.project_name = "bad name"
    record("poll_name_space_disabled", connect_enabled() is False,
           {"name": root.state.project_name})
    root.state.project_name = "proj&x"
    record("poll_name_special_disabled", connect_enabled() is False,
           {"name": root.state.project_name})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
'''


def build_driver(ctx: r.ScenarioContext) -> str:
    """Return the Python source the bootstrap will exec inside Blender.

    The only substitutions are the server-side cache-name facts. They are
    resolved out here, in a process that can import the frontend, because
    Blender's Python holds the addon alone and the addon deliberately does
    not depend on the frontend.
    """
    preamble = (
        f"SERVER_CACHE_DIRS = {_SERVER_CACHE_DIRS!r}\n"
        f"LONGEST_TETRA_CACHE_COMPONENT = {_longest_tetra_cache_component()}\n"
    )
    return preamble + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
