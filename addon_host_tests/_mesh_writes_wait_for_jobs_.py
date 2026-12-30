# File: addon_host_tests/_mesh_writes_wait_for_jobs_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A button that rewrites a mesh waits for the jobs that read the meshes across
# timer ticks.
#
# A bake, a capture, an encode, Render Animation and a Resolve run read or move
# the scene's meshes over many timer ticks, so a repair, a triangulation or a
# conversion pressed meanwhile leaves frames of another topology. The MCP repair
# tools refused then while Symmetric Triangulate, the two Transfer repairs and
# Convert to Particle Mesh did not, and the panel and the tools disagreed.
# Every operator whose methods write mesh data (``bm.to_mesh(me)``,
# ``foreach_set("co", ...)``, ``v.co = ...``), directly or through a function of
# the add-on that does, polls on a job guard, unless it is one of the jobs
# itself (OWN_JOB). A new mesh-writing operator without one fails here.

import ast
import pathlib

ADDON = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"

# Operators that write meshes with no job guard, with the reason. The bakes
# and the captures, which write as the job itself, poll on the refusal their
# own start reads.
OWN_JOB: dict[str, str] = {
    # It applies the frames of a Fetch All or a running simulation, writing
    # curve points as it plays them: it is those jobs, and Run, Resume and
    # Fetch All refuse what it must not run beside.
    "PPF_OT_FramePump": "the Fetch and Sim jobs applying their frames",
}
# The job refusals a poll may state. Which jobs each must refuse under is a
# refusal matrix that bl_job_refusal_matrix checks every route against.
#
GUARDS = (
    "poll_mesh_edit", "mesh_edit_refusal", "populate_refusal", "can_clean", "_no_scene_job",
    "capture_refusal", "capture_start_refusal", "scene_job_refusal", "_bake_poll_refused",
    "solver_cache_delete_refusal",
    # Start From This Frame reads the solver too, so it waits for that as well.
    "start_frame_refusal",
    # Run and Fetch All put back each object's shape (Run once the server
    # takes it up), and refuse under every job that reads or moves the
    # meshes, a Resolve run included.
    "_poll_frame_delivery", "frame_delivery_refusal",
    # Migrate PC2 Cache plays the curves again from the moved files.
    "cache_folder_refusal",
    # The clears of a recorded deformation wait for the jobs that read the
    # captures (and not for the solver's, which write no capture).
    "poll_capture_clear", "capture_clear_refusal",
    # Taking a curve out of its group puts back its rest pose: the shape of
    # an object that leaves, which the jobs reading the members re-check per
    # object; Render Animation, which plays every object, refuses it.
    "group_removal_refusal",
)
SKIP = {"debug", "tests", "proofs", "__pycache__"}


def _assigns_coordinates(n) -> bool:
    """``v.co = ...``, ``v.co[0] = ...`` or ``v.co += ...``: a vertex or
    point written in place, as Run's restore of every shape does."""
    if isinstance(n, ast.Assign):
        targets = n.targets
    elif isinstance(n, (ast.AugAssign, ast.AnnAssign)):
        targets = [n.target]
    else:
        return False
    for t in targets:
        if isinstance(t, ast.Subscript):
            t = t.value
        if isinstance(t, ast.Attribute) and t.attr == "co":
            return True
    return False


def _writes_directly(node) -> bool:
    for n in ast.walk(node):
        if _assigns_coordinates(n):
            return True
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        if isinstance(f, ast.Attribute):
            # bm.to_mesh(me) writes; obj.to_mesh() with no argument reads.
            if f.attr == "to_mesh" and n.args:
                return True
            if f.attr == "foreach_set" and n.args and isinstance(n.args[0], ast.Constant) \
                    and n.args[0].value == "co":
                return True
    return False


def _called_names(node) -> set:
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name):
                out.add(f.id)
            elif isinstance(f, ast.Attribute):
                out.add(f.attr)
    return out


def writers(sources) -> set:
    """Names of module-level functions of *sources* that write a mesh,
    directly or through another such function."""
    funcs = {}
    for source in sources:
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef):
                funcs.setdefault(node.name, []).append(node)
    found = {name for name, nodes in funcs.items() if any(_writes_directly(n) for n in nodes)}
    # Grow the set until a pass adds no caller of a writer.
    for _pass in range(len(funcs) + 1):
        grown = {name for name, nodes in funcs.items()
                 if name not in found and any(_called_names(n) & found for n in nodes)}
        if not grown:
            return found
        found |= grown
    return found


def _class_chain(cls, classes) -> list:
    """*cls* and the classes of the same module it derives from, nearest first."""
    chain, todo = [], [cls]
    while todo:
        node = todo.pop(0)
        if node in chain:
            continue
        chain.append(node)
        todo += [classes[b.id] for b in node.bases
                 if isinstance(b, ast.Name) and b.id in classes]
    return chain


def unguarded(source, known_writers, guards=GUARDS) -> list:
    """Operator classes writing a mesh with no job guard in their poll.

    A class's methods are read with those of the add-on classes it derives
    from in the same module, since a repair base class holds the poll and
    ``execute`` and each subclass its ``repair``.
    """
    tree = ast.parse(source)
    classes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    out = []
    for cls in classes.values():
        if not any("bl_idname" in ast.unparse(s) for s in cls.body if isinstance(s, ast.Assign)):
            continue
        methods = {}
        for node in _class_chain(cls, classes):
            for m in node.body:
                if isinstance(m, ast.FunctionDef):
                    methods.setdefault(m.name, m)
        acts = [m for name, m in methods.items() if name not in ("poll", "draw")]
        if not any(_writes_directly(m) or _called_names(m) & known_writers for m in acts):
            continue
        poll = methods.get("poll")
        if poll is None or not any(g in ast.unparse(poll) for g in guards):
            out.append(cls.name)
    return sorted(out)


def _addon_sources():
    for path in sorted(ADDON.rglob("*.py")):
        if SKIP & set(path.relative_to(ADDON).parts):
            continue
        yield path, path.read_text(encoding="utf-8")


def test_the_check_sees_an_unguarded_mesh_write():
    helper = "def poke(me):\n    bm.to_mesh(me)\n"
    source = (
        "class Op:\n"
        "    bl_idname = 'object.op'\n"
        "    def execute(self, c):\n"
        "        poke(c.object.data)\n"
    )
    assert unguarded(source, writers([helper])) == ["Op"]
    direct = (
        "class Op:\n"
        "    bl_idname = 'object.op'\n"
        "    def execute(self, c):\n"
        "        c.object.data.vertices.foreach_set('co', co)\n"
    )
    assert unguarded(direct, set()) == ["Op"]
    # Run's restore of every shape assigns the coordinates one by one; the
    # check saw only foreach_set and bm.to_mesh, and Run's poll named no job
    # guard while a Resolve run moved the meshes it then put back.
    for line in ("v.co = co", "v.co[0] = x", "pt.co += d"):
        helper = f"def put_back(obj):\n    for v in obj.data.vertices:\n        {line}\n"
        source = (
            "class Op:\n"
            "    bl_idname = 'object.op'\n"
            "    def execute(self, c):\n"
            "        put_back(c.object)\n"
        )
        assert unguarded(source, writers([helper])) == ["Op"], line
    assert writers(["def read(obj):\n    x = obj.data.vertices[0].co\n"]) == set()


def test_the_check_accepts_a_guarded_mesh_write_and_a_read():
    guarded = (
        "class Op:\n"
        "    bl_idname = 'object.op'\n"
        "    @classmethod\n"
        "    def poll(cls, c):\n"
        "        return poll_mesh_edit(cls)\n"
        "    def execute(self, c):\n"
        "        bm.to_mesh(c.object.data)\n"
    )
    assert unguarded(guarded, set()) == []
    reading = (
        "class Op:\n"
        "    bl_idname = 'object.op'\n"
        "    def execute(self, c):\n"
        "        return c.object.to_mesh()\n"
    )
    assert unguarded(reading, set()) == []


def test_every_mesh_writing_operator_waits_for_the_jobs():
    sources = dict(_addon_sources())
    known = writers(sources.values())
    bad = {}
    for path, source in sources.items():
        names = [n for n in unguarded(source, known) if n not in OWN_JOB]
        if names:
            bad[str(path.relative_to(ADDON))] = names
    assert bad == {}


def test_own_job_names_mesh_writing_operators():
    sources = dict(_addon_sources())
    known = writers(sources.values())
    flagged = set()
    for source in sources.values():
        flagged |= set(unguarded(source, known))
    classes = {n.name for s in sources.values() for n in ast.walk(ast.parse(s))
               if isinstance(n, ast.ClassDef)}
    # Each exemption names a class that writes a mesh with no guard; one that
    # writes none, or polls on a guard after all, is stale.
    assert set(OWN_JOB) <= classes
    assert set(OWN_JOB) <= flagged


# An MCP tool refused by the job guard says so in its description, as
# convert_to_particle_mesh and populate_example did and the repair tools did
# not: an agent read nothing about a refusal the call then gave.
HANDLERS = ADDON / "mcp" / "handlers"
# populate_refusal is mesh_edit_refusal and the frames of a fetch or a run.
JOB_GUARDS = ("mesh_edit_refusal", "populate_refusal")


def guarded_tools(sources: dict) -> dict:
    """``{tool: description}`` of the decorated functions of *sources*
    (``{module name: source}``) that reach ``mesh_edit_refusal``, directly or
    through a function that does (a call, or a ``with`` of one). A name is
    resolved in its own module, or in the sibling it is imported from:
    ``_object_mode`` and ``_refuse_scene_job`` each name two functions."""
    funcs, imports = {}, {}
    for module, source in sources.items():
        tree = ast.parse(source)
        imports[module] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module in sources:
                for alias in node.names:
                    imports[module][alias.asname or alias.name] = node.module
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                funcs[(module, node.name)] = node

    def resolved(module, node):
        out = set()
        for name in _called_names(node):
            if (module, name) in funcs:
                out.add((module, name))
            elif name in imports[module]:
                out.add((imports[module][name], name))
        return out

    reach = {key for key, node in funcs.items() if set(JOB_GUARDS) & set(_called_names(node))}
    for _pass in range(len(funcs) + 1):
        grown = {key for key, node in funcs.items()
                 if key not in reach and resolved(key[0], node) & reach}
        if not grown:
            break
        reach |= grown
    out = {}
    for module, name in reach:
        node = funcs[(module, name)]
        if node.decorator_list and not name.startswith("_"):
            doc = ast.get_docstring(node) or ""
            out[name] = " ".join(doc.split("Args:")[0].split())
    return out


def test_the_description_check_sees_a_silent_tool():
    source = (
        "def _guard():\n"
        "    mesh_edit_refusal()\n"
        "@mcp_handler\n"
        "def repair(x):\n"
        "    '''Repair it.\\n\\n    Args:\\n        x: it\\n    '''\n"
        "    with _guard():\n"
        "        pass\n"
        "@mcp_handler\n"
        "def read(x):\n"
        "    '''Read it.'''\n"
    )
    assert guarded_tools({"m": source}) == {"repair": "Repair it."}


def test_guarded_tools_name_the_job_refusal():
    sources = {p.stem: p.read_text(encoding="utf-8") for p in sorted(HANDLERS.glob("*.py"))}
    tools = guarded_tools(sources)
    assert "symmetric_triangulate" in tools and "populate_example" in tools
    silent = sorted(name for name, doc in tools.items()
                    if "Render Animation" not in doc or "bake" not in doc)
    assert silent == []
