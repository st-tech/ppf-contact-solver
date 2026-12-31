# File: addon_host_tests/_user_files_written_through_replacing_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every write of a file the user named goes through core.replace_file
# .replacing, which hands the writer a path beside the destination and puts
# the result in its place only once whole.
#
# A writer handed the destination itself empties it before the work that
# can fail: capture_viewport_image and Debug Render gave Blender the
# destination, and a write that failed part way left a truncated image where
# the previous one was. Each write in the add-on (an open() for writing,
# os.fdopen, shutil.copy*, an image .save, a Blender operator that writes a
# file) is read off the source with ast and must be
#
# - inside a ``with replacing(...)`` block, or
# - in a function every call of which, in its module, is inside one (the
#   exporters handed the staged path), listed in STAGED_CALLEES, or
# - a write of a file the add-on owns rather than one the user named, listed
#   in ADD_ON_OWNED with its reason.
#
# A new writer is therefore classified before it ships, and both tables are
# kept current: an entry that matches no write is stale.
#
#   python -m pytest addon_host_tests/_user_files_written_through_replacing_.py

from __future__ import annotations

import ast

from conftest import ADDON_ROOT

# Folders whose code ships no writer a user reaches: the rig, the in-Blender
# tests, the proofs and the wheel fetcher run at build or test time.
_SKIPPED = {"debug", "tests", "proofs", "wheels", "__pycache__"}

# Blender operators that write the file named by their own argument or by
# the scene's output path.
_WRITING_OPERATORS = {
    ("render", "opengl"), ("render", "render"),
    ("wm", "usd_export"), ("wm", "alembic_export"), ("wm", "obj_export"),
    ("wm", "ply_export"), ("wm", "stl_export"),
    ("screen", "screenshot"), ("screen", "screenshot_area"),
    ("image", "save_as"), ("image", "save"),
}

# (module, function) -> why the function writes only what a caller staged.
STAGED_CALLEES = {
    ("ui/dynamics/export_ops.py", "_run_exporter"):
        "the USD and Alembic exporters, handed replacing()'s staged path by Export",
}

# (module, function) -> why the file written is the add-on's own, not one
# the user named.
ADD_ON_OWNED = {
    ("core/pc2.py", "steps"):
        "a capture staged beside its cache file, which commit() then replaces",
    ("ui/dynamics/flow_picture.py", "_write_png"):
        "a picture in the operator's own temporary folder",
    ("ui/dynamics/flow_picture.py", "_write_output"):
        "renders into that folder, then moves the file through replacing",
    ("ui/icons/make_icons.py", "render_all"):
        "the generator the developer runs outside Blender; it rewrites the "
        "add-on's own icon PNGs",
    ("ui/icons/make_icons.py", "contact_sheet"):
        "the same generator's contact sheet, written where the developer says",
    ("core/cache_files.py", "writer"):
        "the PC2 cache files under the .blend's data folder, held open for frames",
    ("core/manifest.py", "save_manifest"):
        "the project's manifest, written to a temp file and renamed over",
    ("core/shell_untangle.py", "start"):
        "a Resolve run's log in its own temporary folder",
    ("core/unsaved_dir.py", "_lock"):
        "the lock file of a temporary folder slot; nothing is written to it",
    ("core/shell_untangle.py", "cancel"):
        "a Resolve run's cancel marker in its own temporary folder",
    ("core/shell_untangle.py", "hook"):
        "a Resolve run's progress file in its own temporary folder, renamed over",
    ("core/shell_untangle.py", "_child"):
        "a Resolve run's error report in its own temporary folder",
    ("core/connection.py", "spawn_win_native_server"):
        "the local server's own server.log in its folder, appended to",
    ("core/connection.py", "spawn_mac_native_server"):
        "the local server's own server.log in its folder, appended to",
    ("core/connection.py", "spawn_linux_native_server"):
        "the local server's own server.log in its folder, appended to",
    ("core/backends.py", "_atomic_write_disk"):
        "a file the add-on stages for the solver host, written to a temp file and renamed over",
    ("core/pc2.py", "write_pc2"):
        "a PC2 cache file under the .blend's data folder",
    ("core/pc2.py", "create_pc2_file"):
        "a PC2 cache file under the .blend's data folder",
    ("core/pc2.py", "_copy_captures"):
        "capture caches carried into the .blend's data folder, copied to .part and renamed over",
    ("core/statistics_cache.py", "install_manifest"):
        "the statistics cache under the .blend's data folder, written to .tmp and renamed over",
    ("core/statistics_cache.py", "_ensure_object_file"):
        "the statistics cache under the .blend's data folder",
    ("core/statistics_cache.py", "drop_frames_after"):
        "the statistics cache under the .blend's data folder, cut to the frames a Resume keeps",
    ("core/fluid_cache.py", "stage"):
        "the Fluid Simulator's frames under the .blend's data folder, written under a staged name and renamed as the frame is applied",
    ("core/fluid_cache.py", "install_scene"):
        "the same folder's fluid_sim.toml, written to .tmp and renamed over",
    ("models/console.py", "_write_failure"):
        "the console log the user named, probed by opening it for appending: nothing is replaced",
    ("models/console.py", "process_messages"):
        "the console log the user named, opened for appending: a line is added, nothing is replaced",
    ("ui/solver.py", "execute"):
        "the project's cache folder moved or copied by Migrate Data; each step undone on failure",
    ("ui/capture.py", "screenshot"):
        "the developer walkthrough-doc tool, driven from the debug port; no panel, tool or API reaches it",
    ("ui/capture.py", "annotate_image"):
        "the developer walkthrough-doc tool, driven from the debug port; no panel, tool or API reaches it",
}


def _mode(call: ast.Call) -> str:
    if len(call.args) >= 2 and isinstance(call.args[1], ast.Constant):
        return str(call.args[1].value)
    for keyword in call.keywords:
        if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant):
            return str(keyword.value.value)
    return "r"


def _writes(call: ast.Call) -> str | None:
    """What *call* writes with, or None for a call that writes no file."""
    f = call.func
    if isinstance(f, ast.Name) and f.id == "open":
        mode = _mode(call)
        return f"open {mode!r}" if set(mode) & set("wax+") else None
    if not isinstance(f, ast.Attribute):
        return None
    owner = f.value
    if isinstance(owner, ast.Name) and owner.id == "os" and f.attr == "fdopen":
        mode = _mode(call)
        return f"os.fdopen {mode!r}" if set(mode) & set("wax+") else None
    if isinstance(owner, ast.Name) and owner.id == "shutil" and f.attr.startswith("copy"):
        return f"shutil.{f.attr}"
    if f.attr in ("save", "write_bytes", "write_text", "savetxt", "tofile"):
        if (isinstance(owner, ast.Attribute) and isinstance(owner.value, ast.Attribute)
                and ast.unparse(owner.value) == "bpy.ops"):
            pass  # an operator, judged below
        else:
            return f".{f.attr}()"
    if (isinstance(owner, ast.Attribute) and ast.unparse(owner.value) == "bpy.ops"
            and (owner.attr, f.attr) in _WRITING_OPERATORS):
        return f"bpy.ops.{owner.attr}.{f.attr}"
    return None


def _is_replacing(with_node: ast.With) -> bool:
    for item in with_node.items:
        call = item.context_expr
        if isinstance(call, ast.Call):
            name = call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", "")
            if name == "replacing":
                return True
    return False


def _parents(tree):
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    return parent


def _inside_replacing(node, parent) -> bool:
    while node in parent:
        node = parent[node]
        if isinstance(node, ast.With) and _is_replacing(node):
            return True
    return False


def _function_of(node, parent) -> str:
    while node in parent:
        node = parent[node]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node.name
    return "<module>"


def _staged_callee_ok(tree, parent, function: str) -> bool:
    """Every call of *function* in the module is inside a replacing block."""
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (getattr(node.func, "attr", None) == function
             or getattr(node.func, "id", None) == function)
    ]
    return bool(calls) and all(_inside_replacing(call, parent) for call in calls)


def classify(module: str, source: str):
    """(unprotected writes, staged-callee entries used, owned entries used,
    staged callees some call of which is outside a replacing block)."""
    tree = ast.parse(source)
    parent = _parents(tree)
    unprotected, staged_used, owned_used, staged_broken = [], set(), set(), []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        kind = _writes(node)
        if kind is None or _inside_replacing(node, parent):
            continue
        key = (module, _function_of(node, parent))
        if key in STAGED_CALLEES:
            staged_used.add(key)
            if not _staged_callee_ok(tree, parent, key[1]):
                staged_broken.append(f"{module}:{node.lineno} {key[1]}")
            continue
        if key in ADD_ON_OWNED:
            owned_used.add(key)
            continue
        unprotected.append(f"{module}:{node.lineno} {kind} in {key[1]}()")
    return unprotected, staged_used, owned_used, staged_broken


def _scan():
    unprotected, staged_used, owned_used, staged_broken = [], set(), set(), []
    for path in sorted(ADDON_ROOT.rglob("*.py")):
        if set(path.relative_to(ADDON_ROOT).parts) & _SKIPPED:
            continue
        module = path.relative_to(ADDON_ROOT).as_posix()
        u, s, o, b = classify(module, path.read_text(encoding="utf-8"))
        unprotected += u
        staged_used |= s
        owned_used |= o
        staged_broken += b
    return unprotected, staged_used, owned_used, staged_broken


def test_every_user_named_write_goes_through_replacing():
    unprotected, _s, _o, staged_broken = _scan()
    assert not unprotected, (
        "file writes outside core.replace_file.replacing; write a file the "
        "user named through it, or list an add-on-owned one in ADD_ON_OWNED "
        "with its reason:\n  " + "\n  ".join(unprotected))
    assert not staged_broken, (
        "a STAGED_CALLEES function is called outside a replacing block:\n  "
        + "\n  ".join(staged_broken))


def test_tables_are_current():
    _u, staged_used, owned_used, _b = _scan()
    stale = sorted(set(STAGED_CALLEES) - staged_used) + sorted(set(ADD_ON_OWNED) - owned_used)
    assert not stale, f"table entries that match no write: {stale}"


def test_the_check_sees_an_unprotected_write():
    source = (
        "import bpy\n"
        "from .core.replace_file import replacing\n"
        "def good(path):\n"
        "    with replacing(path) as staged:\n"
        "        open(staged, 'w').write('x')\n"
        "        bpy.ops.render.opengl(write_still=True)\n"
        "def bad(path):\n"
        "    open(path, 'wb').write(b'x')\n"
        "    bpy.ops.render.opengl(write_still=True)\n"
        "    img.save(path)\n"
        "def reads(path):\n"
        "    open(path).read()\n"
    )
    unprotected, *_ = classify("x.py", source)
    assert sorted(line.split(" ", 1)[0] for line in unprotected) == ["x.py:10", "x.py:8", "x.py:9"]
