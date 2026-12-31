# File: addon_host_tests/_cache_moves_wait_for_jobs_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A button that moves or deletes the solver's cache files waits for the jobs
# that read them across timer ticks.
#
# A bake reads each object's cache and deletes it at the end, a capture writes
# into the cache folder, an encode reads the captures between its geometry and
# parameter stages, and Render Animation plays the caches frame by frame.
# Migrate PC2 Cache moved the whole folder under any of them, and the clear
# buttons deleted a capture while a Transfer was encoding it. Every operator
# whose methods move or delete a cache file (``move_cache_file``,
# ``move_cache_folder``, ``delete_cache_file``), directly or through a
# function of the add-on that does, polls on a job guard (the same ones
# ``_mesh_writes_wait_for_jobs_`` accepts), or is listed below with the
# reason. A new one with neither fails here.
#
# The MCP tools and the scripting API reach the same deletes without an
# operator: clear_solver and ``solver.clear()`` deleted every solved object's
# cache under a running Render Animation, fetch or bake. Every function of
# mcp/handlers and ops/api that moves or deletes a cache file outside
# ``bpy.ops`` states one of the same guards, or is listed in ENTRY_EXEMPT.

import ast

from _mesh_writes_wait_for_jobs_ import GUARDS as _JOB_GUARDS
from _mesh_writes_wait_for_jobs_ import _addon_sources, _called_names
from _mesh_writes_wait_for_jobs_ import unguarded as _unguarded

# The add-on's own functions that move or delete a cache file.
MOVERS = ("move_cache_file", "move_cache_folder", "delete_cache_file")

# The job refusals a poll or an entry may state. Taking an object out of its
# group reads its own (group_removal_refusal): the jobs that read membership
# every tick stay open to it, and the one that does not, Render Animation,
# refuses it. Render Animation once was left out, the removal being exempt
# on the claim that every job re-checks, and a render then finished and
# reported "finished" without the solve the removal deleted.
GUARDS = _JOB_GUARDS + ("group_removal_refusal",)


def unguarded(source, known) -> list:
    return _unguarded(source, known, GUARDS)


# Operators that move or delete cache files with no job guard in their poll,
# with the reason.
EXEMPT: dict[str, str] = {
    # Run and Fetch All, which write the caches, poll on
    # frame_delivery_refusal (_poll_frame_delivery, a guard since it names
    # every job that reads or moves what they write).
    "PPF_OT_FramePump": (
        "the modal that applies fetched frames, started by the fetch; it is "
        "the writer of the caches, not an action on them, and a frame it is "
        "part way through skips an object that has left its groups"
    ),
}


# MCP handlers and API functions that move or delete cache files with no job
# guard, with the reason.
ENTRY_EXEMPT: dict[str, str] = {
    "ops/api/group.py:remove": (
        "runs the MCP tool remove_object_from_group through its generated "
        "operator, and that handler refuses on group_removal_refusal"
    ),
}
ENTRY_DIRS = ("mcp/handlers/", "ops/api/")


def unguarded_entries(sources: dict, known: set) -> list:
    """``path:function`` of the MCP handlers and API functions that call a
    cache mover and state no job guard."""
    from _mesh_writes_wait_for_jobs_ import ADDON

    out = []
    for path, source in sources.items():
        rel = path.relative_to(ADDON).as_posix()
        if not rel.startswith(ENTRY_DIRS):
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.FunctionDef):
                continue
            if not _called_names(node) & known:
                continue
            text = ast.unparse(node)
            if not any(g in text for g in GUARDS):
                out.append(f"{rel}:{node.name}")
    return sorted(out)


def movers(sources) -> set:
    """Names of module-level functions of *sources* that move or delete a
    cache file, directly or through another such function."""
    funcs = {}
    for source in sources:
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef):
                funcs.setdefault(node.name, []).append(node)
    found = set(MOVERS)
    for _pass in range(len(funcs) + 1):
        grown = {name for name, nodes in funcs.items()
                 if name not in found and any(_called_names(n) & found for n in nodes)}
        if not grown:
            return found
        found |= grown
    return found


def test_the_check_sees_an_unguarded_cache_move():
    helper = "def tidy(p):\n    delete_cache_file(p)\n"
    source = (
        "class Op:\n"
        "    bl_idname = 'object.op'\n"
        "    def execute(self, c):\n"
        "        tidy(path)\n"
    )
    assert unguarded(source, movers([helper])) == ["Op"]
    guarded = (
        "class Op:\n"
        "    bl_idname = 'object.op'\n"
        "    @classmethod\n"
        "    def poll(cls, c):\n"
        "        return not mesh_edit_refusal()\n"
        "    def execute(self, c):\n"
        "        tidy(path)\n"
    )
    assert unguarded(guarded, movers([helper])) == []
    assert "mesh_edit_refusal" in GUARDS


def test_every_cache_moving_operator_waits_for_the_jobs():
    sources = dict(_addon_sources())
    known = movers(sources.values())
    bad = {}
    for path, source in sources.items():
        names = [n for n in unguarded(source, known) if n not in EXEMPT]
        if names:
            bad[path.name] = names
    assert bad == {}


def test_exemptions_name_unguarded_cache_movers():
    sources = dict(_addon_sources())
    known = movers(sources.values())
    flagged = set()
    for source in sources.values():
        flagged |= set(unguarded(source, known))
    # An exemption for an operator that moves nothing, or polls on a guard
    # after all, is stale.
    assert set(EXEMPT) <= flagged, set(EXEMPT) - flagged


def test_the_entry_check_sees_an_unguarded_api_delete():
    import pathlib
    from _mesh_writes_wait_for_jobs_ import ADDON

    path = ADDON / "ops" / "api" / "probe.py"
    bare = "class S:\n    def clear(self):\n        cleanup_mesh_cache(o)\n"
    assert unguarded_entries({path: bare}, {"cleanup_mesh_cache"}) == ["ops/api/probe.py:clear"]
    guarded = ("class S:\n    def clear(self):\n"
               "        if solver_cache_delete_refusal():\n            raise RuntimeError\n"
               "        cleanup_mesh_cache(o)\n")
    assert unguarded_entries({path: guarded}, {"cleanup_mesh_cache"}) == []
    elsewhere = pathlib.Path(ADDON / "ui" / "probe.py")
    assert unguarded_entries({elsewhere: bare}, {"cleanup_mesh_cache"}) == []


def test_every_cache_deleting_tool_and_api_call_waits_for_the_jobs():
    sources = dict(_addon_sources())
    known = movers(sources.values())
    flagged = unguarded_entries(sources, known)
    assert [n for n in flagged if n not in ENTRY_EXEMPT] == []
    # An exemption for an entry that deletes nothing, or is guarded, is stale.
    assert set(ENTRY_EXEMPT) <= set(flagged), set(ENTRY_EXEMPT) - set(flagged)


def test_the_removal_refusal_names_every_job_that_does_not_recheck_membership():
    """group_removal_refusal leaves a job open to a removal only when that job
    reads membership on every tick; the refusal must name every other job
    that plays or reads a cache across ticks. Render Animation is the one
    today: it plays the caches and never reads a group."""
    from _mesh_writes_wait_for_jobs_ import ADDON

    source = (ADDON / "ui" / "dynamics" / "group_ops.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.walk(ast.parse(source))
              if isinstance(n, ast.FunctionDef) and n.name == "group_removal_refusal")
    assert "is_render_anim_running" in _called_names(fn)
    # The jobs left open check membership on each tick, by these names.
    checks = {
        "ui/dynamics/bake_ops.py": "left_group_refusal",
        "ui/dynamics/static_deform_ops.py": "left_group_refusal",
        "ui/dynamics/pin_capture_ops.py": "removed_pin_refusal",
        "core/async_op.py": "_group_membership",
        "core/client.py": "_still_assigned",
    }
    for rel, name in checks.items():
        tree = ast.parse((ADDON / rel).read_text(encoding="utf-8"))
        tick_calls = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in (
                    "_tick_job", "_still_wanted", "_tick_frames", "_run_stage_tick",
                    "_apply_single_frame_steps"):
                tick_calls |= _called_names(node)
        assert name in tick_calls, (rel, name)
    # Render Animation's step reads no group, which is why it refuses.
    debug = (ADDON / "ui" / "debug_ops.py").read_text(encoding="utf-8")
    step = next(n for n in ast.walk(ast.parse(debug))
                if isinstance(n, ast.FunctionDef) and n.name == "_render_anim_step")
    assert not ({"left_group_refusal", "iterate_active_object_groups"} & _called_names(step))


def test_frames_and_the_jobs_that_play_or_hide_caches_refuse_each_other():
    """Run, Resume, Resume From and Fetch All write the caches; Render
    Animation plays them and a capture hides them. Neither side re-checks the
    other on its ticks, so each refuses to start beside the other: the four
    polls state frame_delivery_refusal, and the render's and the captures'
    start refusals state frames_arriving_refusal."""
    from _mesh_writes_wait_for_jobs_ import ADDON

    solver = ast.parse((ADDON / "ui" / "solver.py").read_text(encoding="utf-8"))
    polls = {}
    for node in ast.walk(solver):
        if isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, ast.FunctionDef) and m.name == "poll":
                    polls[node.name] = _called_names(m)
    for name in ("SOLVER_OT_Run", "SOLVER_OT_Resume", "SOLVER_OT_ResumeFrom",
                 "SOLVER_OT_FetchData"):
        assert "_poll_frame_delivery" in polls[name], name
    funcs = {}
    for rel in ("ui/debug_ops.py", "ui/dynamics/static_deform_ops.py"):
        for node in ast.parse((ADDON / rel).read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef):
                funcs[node.name] = _called_names(node)
    assert "frames_arriving_refusal" in funcs["render_start_refusal"]
    assert "frames_arriving_refusal" in funcs["capture_refusal"]
    sim = (ADDON / "mcp" / "handlers" / "simulation.py").read_text(encoding="utf-8")
    for node in ast.parse(sim).body:
        if isinstance(node, ast.FunctionDef) and node.name in (
                "run_simulation", "resume_simulation", "resume_simulation_from",
                "fetch_animation"):
            assert "_refuse_frame_delivery" in _called_names(node), node.name
