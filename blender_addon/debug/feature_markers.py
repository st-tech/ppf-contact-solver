#!/usr/bin/env python3
# File: blender_addon/debug/feature_markers.py
# License: GPL-3.0-or-later
"""Pair every user-facing feature in the code with its place in the docs.

A feature is a Blender UI panel, operator or list, a property, an MCP tool,
prompt or resource, a ``@blender_api`` class or member, or a name in the
``frontend`` package's ``__all__`` with its public methods. Each carries a marker comment directly above it in the code::

    # [feature] panel:MAIN_PT_RemotePanel
    # [feature] op:ppf.connect
    # [feature] list:OBJECT_UL_AssignedObjectsList
    # [feature] prop:SceneState.frame_count
    # [feature] tool:run_simulation
    # [feature] prompt:run_simulation
    # [feature] resource:scene
    # [feature] api:Solver.run
    # [feature] frontend:Scene.add
    # [feature] hint:ObjectGroupPanel.destructive_original_faces_are_discarded
    # [feature] msg:OBJECT_OT_AddPinVertexGroup.no_vertices_selected

A ``hint:`` is a line of explanation, warning or state the UI draws with
``layout.label(text="...")`` or ``draw_hint(layout, context, iface_("..."))``: four or more words, in the add-on. Its id is the
class (or function) that draws it and the first words of its text. The docs
must tell the reader what it says, and what to do about it.

An ``overlay:`` is one thing the viewport overlay draws: a rod, pin or snap
builder, the text labels, or a ``# --- Name ---`` section of the draw callback in
``ui/dynamics/overlay.py``. The docs must say what it shows and what hides it.

A ``msg:`` is a literal text of a ``self.report(...)`` call (three or more words,
inside ``iface_`` or an f-string). It is the message the user reads in the status
bar. The docs list it with when it appears and what to do. A message built
only from an exception (``str(exc)``) has no literal text and is not a feature.

A ``node:`` is one node type of the node editor, and a ``recipe:`` one of its
ready-made weight maps, both as ``nodes/catalog.py`` and ``nodes/recipes.py``
list them. The docs must say what it does and what goes in and out.

and the doc text that covers it carries the same id::

    <!-- [feature] op:ppf.connect -->

A table row or list item takes the marker at the end of its line. A paragraph
or a code block takes it on a line of its own beside it.

    python3 blender_addon/debug/feature_markers.py check        # list every gap
    python3 blender_addon/debug/feature_markers.py add-code     # mark new code features
    python3 blender_addon/debug/feature_markers.py add-docs     # stub markers in docs

Not tracked, on purpose. A tooltip (a property or operator ``description``) repeats
the row the property marker already requires. An error raised as an exception
(``raise ValueError("...")``, most of them MCP argument errors) is a refusal the
docs describe by its rule (the refusal tables and the MCP reference), not one
message at a time. Both can be added as a kind if a gap shows up.

``check`` is what CI runs (addon_host_tests/_feature_markers_.py). It lives under blender_addon/ so the rig, which syncs only that and a few other folders, can run it inside Blender (bl_feature_markers_live). It fails on
a feature with no code marker, a code marker with no feature, a feature no doc
marker names, a doc marker with no feature, and a duplicate id. A frontend
feature is documented by its docstring, which autodoc renders, so it needs a
doc marker only when it has no docstring.
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # blender_addon/debug/ -> the tree root
ADDON = ROOT / "blender_addon"
FRONTEND = ROOT / "frontend"
DOCS = ROOT / "docs"
DOC_PAGES = DOCS / "blender_addon"

CODE_MARK = re.compile(r"^(\s*)#\s*\[feature\]\s+(\S+)\s*$")
# The markers of debug/node_markers.py, which may sit between ours and a definition.
NODE_PANEL_MARK = re.compile(r"^\s*#\s*\[(panel|node)\]\s")
DOC_MARK = re.compile(r"<!--\s*\[feature\]\s+(\S+?)\s*-->")

# Operators no page needs, by bl_idname, each with why.
EXEMPT: dict[str, str] = {
    "op:ppf.report_refusal": "internal: shows another operator's refusal",
    "op:ppf.frame_pump": "internal: drives timers, has no button",
    "op:ppf.tool_steps": "internal: runs a tool's work in slices, has no button",
    "op:object.stitch_line_cut": "internal: the end of Draw Stitch Line, which presses it",
    "op:scene.select_statistics_object": "internal: the row click of a list",
}
# The names core/compat keeps for released scripts: the current name is the
# feature, so a page describes that one.
EXEMPT.update({
    f"op:object.ppf_{name}": f"older name of object.{name}"
    for name in ("delete_duplicate_faces", "dissolve_degenerate", "merge_by_distance",
                 "recalc_normals_outside", "remove_loose_vertices", "scan_mesh_defects",
                 "symmetric_triangulate", "triangulate_for_solver")
})
EXEMPT.update({
    f"op:zozo_contact_solver.{name}": "retired tool name, runs the tool that replaced it"
    for name in ("connect_local", "get_groups")
})
# Property UI names no page needs to use, each with why.
EXEMPT_PROPERTY_LABELS: dict[str, str] = {
    "Cross Stitch JSON": "hidden storage: a merge pair's stitch points",
    "Current Group UUID": "hidden storage: set by Create Group, never drawn",
    "Fetched Frame": "hidden storage: the record of fetched frames",
    "GPU Index": "hidden storage behind the dropdown the panel shows as GPU",
    "GPU UUID": "hidden storage behind the dropdown the panel shows as GPU",
    "JupyterLab Port": "drawn as Port",
    "MCP Port": "drawn as Port",
    "Reload Port": "drawn as Port",
    "Last Export Path": "hidden storage: where Export last wrote",
    "Last Export Server": "hidden storage: the server Export wrote through",
    "Last Session": "hidden storage: the last connection's session id",
    "Mesh Hash JSON": "hidden storage: hashes of the transferred meshes",
    "Pending Mesh Hash JSON": "hidden storage: hashes awaiting the upload",
    "Selected Air Simulation": "the row picked in a list, set by clicking it",
    "Selected Checkpoint": "the row picked in a list, set by clicking it",
    "Selected Checkpoint Frame": "the row picked in a list, set by clicking it",
    "Selected Collider": "the row picked in a list, set by clicking it",
    "Selected Collision Window": "the row picked in a list, set by clicking it",
    "Selected Emitter": "the row picked in a list, set by clicking it",
    "Selected Group": "the row picked in a list, set by clicking it",
    "Selected Keyframe": "the row picked in a list, set by clicking it",
    "Selected Material Map": "the row picked in a list, set by clicking it",
    "Selected Move": "the row picked in a list, set by clicking it",
    "Selected Object": "the row picked in a list, set by clicking it",
    "Selected Operation": "the row picked in a list, set by clicking it",
    "Selected Pin": "the row picked in a list, set by clicking it",
    "Selected Sample": "the row picked in a list, set by clicking it",
    "Selected Stitch Pair": "the row picked in a list, set by clicking it",
    "Selected Tack": "the row picked in a list, set by clicking it",
    "Selected Velocity Keyframe": "the row picked in a list, set by clicking it",
    "Start Not Sent": "hidden storage: cloth has a new start since the last Transfer",
    "Sent Upload JSON": "hidden storage: the upload this file last sent",
    "Transfer World Matrices JSON": "hidden storage: transforms at Transfer",
    "Pending Transfer World Matrices JSON": "hidden storage: transforms awaiting the upload",
    "Transfer Edits JSON": "hidden storage: digests of the objects at Transfer",
    "Pending Transfer Edits JSON": "hidden storage: digests awaiting the upload",
    "Statistics Object": "hidden storage behind the menu drawn as Object",
    "Log Path": "drawn with no text, under the heading Console Log Export",
    "MCP Settings": "drawn as a triangle beside the MCP Server header",
    "Show Group": "drawn as the triangle on a group's header row",
    "Show Overlay": "drawn as an eye icon",
    "Material Preset": "drawn as Preset",
    "Pin Size": "drawn as Size",
    "Reference Source": "drawn as Source",
    "UUID Migration Result": "drawn as its value, the line under Run UUID Migration",
    "Upload": "hidden storage: a field of the record of fetched frames",
}
# Generated property families: the call that makes the key, and its attribute names.
GENERATED_NAMES: dict[str, str] = {"lock_name": "lock_*"}
GENERATED_NO_DOC: dict[str, str] = {
    "SceneRoot.object_group_*": "internal: one pointer per group slot, drawn as the group boxes",
}
SKIP_DIRS = {"debug", "tests", "wheels", "__pycache__"}


@dataclass
class Feature:
    id: str
    path: Path
    start: int  # 1-based line of the first decorator, or of the def/class
    indent: str
    label: str = ""  # text the docs use for it
    documented_in_code: bool = False  # a docstring autodoc renders
    no_doc: str = ""  # why no page needs to describe it, when none does
    pattern: str = ""  # for a generated family: the fnmatch of its attribute names


def _str(node) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _start(node) -> int:
    return min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])


def _decorated(node, name: str) -> bool:
    for d in node.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        if isinstance(target, ast.Name) and target.id == name:
            return True
        if isinstance(target, ast.Attribute) and target.attr == name:
            return True
    return False


def _addon_files() -> list[Path]:
    return [p for p in sorted(ADDON.rglob("*.py")) if not SKIP_DIRS & set(p.relative_to(ADDON).parts)]


def _indent(path: Path, line: int) -> str:
    text = path.read_text(encoding="utf-8").splitlines()[line - 1]
    return text[: len(text) - len(text.lstrip())]


def inventory() -> tuple[list[Feature], list[str]]:
    """Every feature the code defines, and the problems met finding them."""
    found: list[Feature] = []
    problems: list[str] = []
    _hint_ids: dict[tuple, int] = {}

    def add(fid, path, node, label="", doc=False, no_doc="", line=None, pattern=""):
        found.append(Feature(fid, path, line or _start(node), _indent(path, line or node.lineno),
                             label, doc, no_doc, pattern))

    parsed = [(path, ast.parse(path.read_text(encoding="utf-8"))) for path in _addon_files()]
    kinds = _class_kinds([tree for _path, tree in parsed])
    for path, tree in parsed:
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            attrs = {t.id: _str(st.value) for st in node.body if isinstance(st, ast.Assign)
                     for t in st.targets if isinstance(t, ast.Name)}
            label = attrs.get("bl_label")
            mine = kinds.get(node.name, set())
            if label and "Panel" in mine:
                add("panel:" + (attrs.get("bl_idname") or node.name), path, node, label)
            elif label and "Operator" in mine:
                add("op:" + (attrs.get("bl_idname") or node.name), path, node, label)
            if "UIList" in mine:
                add("list:" + (attrs.get("bl_idname") or node.name), path, node, _list_label(node.name))
            if True:
                for member in node.body:
                    prop = _property(member, "PropertyGroup" in mine)
                    if prop:
                        label = prop[1]
                        reason = ("no UI name" if not label
                                  else EXEMPT_PROPERTY_LABELS.get(label, ""))
                        add(f"prop:{node.name}.{prop[0]}", path, member, label or "", no_doc=reason)
            if _decorated(node, "blender_api"):
                add(f"api:{node.name}", path, node)
                for member in node.body:
                    if (isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and _decorated(member, "blender_api")):
                        add(f"api:{node.name}.{member.name}", path, member)

    # A family of properties made in a loop: ``Class.__annotations__[key] = ...Property(``.
    for path, tree in parsed:
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Subscript)
                    and ast.unparse(node.targets[0].value).endswith(".__annotations__")
                    and isinstance(node.value, ast.Call)
                    and ast.unparse(node.value.func).endswith("Property")):
                continue
            owner = ast.unparse(node.targets[0].value).split(".")[0]
            key = node.targets[0].slice
            if isinstance(key, ast.JoinedStr):
                pattern = "".join(v.value if isinstance(v, ast.Constant) else "*" for v in key.values)
            elif isinstance(key, ast.Call):
                pattern = GENERATED_NAMES.get(ast.unparse(key.func), "")
                if not pattern:
                    problems.append(f"generated property key {ast.unparse(key)} has no pattern in GENERATED_NAMES")
                    continue
            else:
                continue
            label = {k.arg: _str(k.value) for k in node.value.keywords}.get("name")
            add(f"prop:{owner}.{pattern}", path, node, label or "", pattern=pattern,
                no_doc=GENERATED_NO_DOC.get(f"{owner}.{pattern}", ""))
    for path, tree in parsed:
        for owner, node, text in _label_hints(tree):
            slug = "_".join(re.findall(r"[a-z0-9]+", re.sub(r"\{[^}]*\}|%[sdr]", " ", text.lower()))[:6])
            n = _hint_ids.setdefault((path, owner, slug), 0) + 1
            _hint_ids[(path, owner, slug)] = n
            add(f"hint:{owner}.{slug}" + (f"_{n}" if n > 1 else ""), path, node, text)
        if path.parent.name == "nodes" and path.name in NODE_LISTS:
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id in NODE_LISTS[path.name] and node.args and _str(node.args[0])):
                    kind = NODE_LISTS[path.name][node.func.id]
                    add(f"{kind}:{_str(node.args[0])}", path, node)
        if path.as_posix().endswith("ui/dynamics/overlay.py"):
            lines = path.read_text(encoding="utf-8").split("\n")
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name in OVERLAY_BUILDERS:
                    add(f"overlay:{OVERLAY_BUILDERS[node.name]}", path, node, OVERLAY_BUILDERS[node.name])
                if isinstance(node, ast.FunctionDef) and node.name == "draw_overlay_callback":
                    for number in range(node.lineno, node.end_lineno):
                        hit = re.match(r"\s{4}# --- (.+?) ---\s*$", lines[number - 1])
                        if not hit:
                            continue
                        name = re.split(r"[(:]", hit.group(1))[0].strip()
                        if name.lower() in OVERLAY_NOT_DRAWN:
                            continue
                        slug = "_".join(re.findall(r"[a-z0-9]+", name.lower()))
                        add(f"overlay:{slug}", path, node, name, line=number)
        seen_msg: set[tuple[str, str]] = set()
        for owner, node, text in _messages(tree):
            if (owner, text) in seen_msg:
                continue  # the same message twice in one class is one feature
            seen_msg.add((owner, text))
            slug = "_".join(re.findall(r"[a-z0-9]+", re.sub(r"\{[^}]*\}|%[sdr]", " ", text.lower()))[:6])
            n = _hint_ids.setdefault((path, "msg", owner, slug), 0) + 1
            _hint_ids[(path, "msg", owner, slug)] = n
            add(f"msg:{owner}.{slug}" + (f"_{n}" if n > 1 else ""), path, node, text)
    for path in _handler_files():
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef) and any(
                    getattr(d.func if isinstance(d, ast.Call) else d, "id", "").endswith("_handler")
                    for d in node.decorator_list):
                add(f"tool:{node.name}", path, node, node.name)
    prompts = ADDON / "mcp" / "prompts.py"
    for node in (ast.parse(prompts.read_text(encoding="utf-8")).body if prompts.exists() else []):
        if (isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_PROMPTS"
                and isinstance(node.value, ast.Dict)):
            for key in node.value.keys:
                add(f"prompt:{key.value}", prompts, key, key.value, line=key.lineno)
    http = ADDON / "mcp" / "http_handler.py"
    for node in (ast.walk(ast.parse(http.read_text(encoding="utf-8"))) if http.exists() else []):
        if isinstance(node, ast.FunctionDef) and node.name == "_resources_list":
            add("resource:scene", http, node, "Current Blender Scene")

    exported = _frontend_exports()
    seen: dict[str, Path] = {}
    for path in sorted(FRONTEND.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in exported:
                if node.name in seen:
                    problems.append(f"frontend name {node.name} is defined in {seen[node.name].name} and {path.name}")
                    continue
                seen[node.name] = path
                add(f"frontend:{node.name}", path, node, doc=bool(ast.get_docstring(node)))
                if isinstance(node, ast.ClassDef):
                    for member in node.body:
                        if (isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                                and not member.name.startswith("_")):
                            add(f"frontend:{node.name}.{member.name}", path, member,
                                doc=bool(ast.get_docstring(member)))
    return found, problems


def _handler_files() -> list[Path]:
    files = sorted((ADDON / "mcp" / "handlers").glob("*.py")) + [ADDON / "mcp" / "blender_handlers.py"]
    return [p for p in files if p.exists()]


def _class_kinds(trees: list[ast.Module]) -> dict[str, set[str]]:
    """Which Blender base each add-on class reaches, through its add-on bases."""
    bases: dict[str, list[str]] = {}
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases.setdefault(node.name, []).extend(
                    ast.unparse(b).rsplit(".", 1)[-1] for b in node.bases)
    roots = ("Panel", "Operator", "UIList", "PropertyGroup")
    kinds: dict[str, set[str]] = {}
    for name in bases:
        seen, todo = set(), [name]
        while todo:
            for base in bases.get(todo.pop(), []):
                if base in roots:
                    kinds.setdefault(name, set()).add(base)
                if base not in seen:
                    seen.add(base)
                    todo.append(base)
    return kinds


HINT_MIN_WORDS = 4
# The calls in nodes/ whose first argument names a node type or a recipe.
NODE_LISTS = {
    "catalog.py": {"NodeType": "node", "_setting": "node", "_value": "node"},
    "recipes.py": {"Recipe": "recipe"},
}

# Builders in ui/dynamics/overlay.py that each draw one kind of overlay.
OVERLAY_BUILDERS = {"_rebuild_rod": "rods", "_rebuild_pin": "pins", "_rebuild_snap": "snaps",
                    "_draw_overlay_labels": "labels"}
OVERLAY_NOT_DRAWN = {"cache invalidation"}  # a section of the callback that draws nothing
MESSAGE_MIN_WORDS = 3


def _is_hint(text: str) -> bool:
    """A sentence of explanation, not a caption: caption text is Title Case or ends in a colon."""
    words = re.findall(r"[A-Za-z][A-Za-z']+", re.sub(r"\{[^}]*\}", "", text))
    if len(words) < HINT_MIN_WORDS or text.rstrip().endswith(":"):
        return False
    return sum(w[0].islower() for w in words) >= 2


def _message_text(node) -> str | None:
    """The literal text of a report message, with ``{}`` where a value is filled in."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
    if isinstance(node, ast.Call):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name in ("iface_", "_", "tr") and node.args:
            return _message_text(node.args[0])
        if name == "format" and isinstance(func, ast.Attribute):
            return _message_text(func.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _message_text(node.left)
        if left is not None:
            return left + (_message_text(node.right) or "{}")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return _message_text(node.left)
    return None


def _is_message(text: str) -> bool:
    words = re.findall(r"[A-Za-z][A-Za-z']+", re.sub(r"\{[^}]*\}", "", text))
    return len(words) >= MESSAGE_MIN_WORDS


def _statements(tree: ast.Module):
    """``(owner, statement)`` for every statement. The owner is the innermost class
    around it, else the outermost function."""
    def walk(node, owner):
        for child in ast.iter_child_nodes(node):
            here = owner
            if isinstance(child, ast.ClassDef):
                here = child.name
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and not owner:
                here = child.name
            if isinstance(child, ast.stmt):
                yield owner or "module", child
            yield from walk(child, here)
    yield from walk(tree, "")


def _label_hints(tree: ast.Module):
    """``(owner, statement, text)`` for each label statement that explains something."""
    for owner, stmt in _statements(tree):
        call = stmt.value if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) else None
        text = None
        if call and isinstance(call.func, ast.Attribute) and call.func.attr == "label":
            text = next((_str(k.value) for k in call.keywords if k.arg == "text"), None)
            if text is None and call.args:
                text = _str(call.args[0])
        elif call and ast.unparse(call.func) == "draw_hint" and len(call.args) > 2:
            # The same line drawn over several rows: draw_hint(layout, context, iface_("..."))
            wrapped = call.args[2]
            if isinstance(wrapped, ast.Call) and ast.unparse(wrapped.func) == "iface_" and wrapped.args:
                text = _str(wrapped.args[0])
        if text and _is_hint(text):
            yield owner, stmt, text


def _messages(tree: ast.Module):
    """``(owner, statement, text)`` for each ``report`` call whose text is literal."""
    for owner, stmt in _statements(tree):
        value = stmt.value if isinstance(stmt, (ast.Expr, ast.Return)) else None
        if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and value.func.attr == "report" and len(value.args) >= 2):
            text = _message_text(value.args[1])
            if text and _is_message(text):
                yield owner, stmt, text


def _property(member, in_group: bool = False) -> tuple[str, str | None] | None:
    """``(attribute, UI name)`` of a Blender property declared in a class body.

    A call named ``...Property`` is one anywhere; in a ``PropertyGroup`` any
    annotated attribute set from a call is, such as ``display_name_property(...)``.
    """
    if not isinstance(member, ast.AnnAssign) or not isinstance(member.target, ast.Name):
        return None
    call = member.annotation if isinstance(member.annotation, ast.Call) else member.value
    if not isinstance(call, ast.Call):
        return None
    if not in_group and not ast.unparse(call.func).endswith("Property"):
        return None
    name = {k.arg: _str(k.value) for k in call.keywords}.get("name")
    return member.target.id, name


def _list_label(class_name: str) -> str:
    """The words of ``OBJECT_UL_PinOperationsList``: ``Pin Operations``."""
    words = re.sub(r"List$", "", class_name.split("_UL_", 1)[-1])
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", words)


def _frontend_exports() -> set[str]:
    tree = ast.parse((FRONTEND / "__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return set()


def code_markers() -> list[tuple[str, Path, int]]:
    """``(id, file, line)`` of every marker comment in the code."""
    marks = []
    for path in [*_addon_files(), *sorted(FRONTEND.glob("*.py"))]:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            hit = CODE_MARK.match(line)
            if hit:
                marks.append((hit.group(2), path, number))
    return marks


def doc_files() -> list[Path]:
    return sorted(DOC_PAGES.rglob("*.md"))


def doc_markers() -> list[tuple[str, Path, int]]:
    marks = []
    for path in doc_files():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for fid in DOC_MARK.findall(line):
                marks.append((fid, path, number))
    return marks


def _marked_above(feature: Feature) -> set[str]:
    """The ids in the comment block directly above a feature."""
    lines = feature.path.read_text(encoding="utf-8").splitlines()
    ids, at = set(), feature.start - 2
    while at >= 0 and (CODE_MARK.match(lines[at]) or NODE_PANEL_MARK.match(lines[at])):
        if CODE_MARK.match(lines[at]):
            ids.add(CODE_MARK.match(lines[at]).group(2))
        at -= 1
    return ids


def check() -> list[str]:
    features, problems = inventory()
    problems = list(problems)
    by_id: dict[str, list[Feature]] = {}
    for feature in features:
        by_id.setdefault(feature.id, []).append(feature)
    for fid, items in by_id.items():
        if len(items) > 1:
            where = ", ".join(f"{i.path.relative_to(ROOT)}:{i.start}" for i in items)
            problems.append(f"duplicate feature id {fid}: {where}")
    attached = set()
    for feature in features:
        if feature.id not in _marked_above(feature):
            problems.append(f"no code marker: {feature.id} ({feature.path.relative_to(ROOT)}:{feature.start})")
        attached.add((feature.path, feature.id))
    for fid, path, number in code_markers():
        if fid not in by_id:
            problems.append(f"code marker without a feature: {fid} ({path.relative_to(ROOT)}:{number})")
    documented: dict[str, int] = {}
    for fid, path, number in doc_markers():
        documented[fid] = documented.get(fid, 0) + 1
        if fid not in by_id:
            problems.append(f"doc marker without a feature: {fid} ({path.relative_to(ROOT)}:{number})")
    for fid, items in by_id.items():
        if fid in EXEMPT or fid in documented or all(i.no_doc for i in items):
            continue
        if fid.startswith("frontend:") and all(i.documented_in_code for i in items):
            continue
        problems.append(f"no doc marker: {fid}")
    return problems


def add_code() -> int:
    """Insert the marker above every feature that lacks one."""
    features, _ = inventory()
    todo: dict[Path, list[Feature]] = {}
    for feature in features:
        if feature.id not in _marked_above(feature):
            todo.setdefault(feature.path, []).append(feature)
    count = 0
    for path, items in todo.items():
        lines = path.read_text(encoding="utf-8").split("\n")
        for feature in sorted(items, key=lambda f: -f.start):
            lines.insert(feature.start - 1, f"{feature.indent}# [feature] {feature.id}")
            count += 1
        path.write_text("\n".join(lines), encoding="utf-8")
    return count


def _fence_lines(lines: list[str]) -> list[int]:
    """For each line, the index of the line closing its code fence, or -1."""
    closing, start = [-1] * len(lines), None
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            if start is None:
                start = i
            else:
                for j in range(start, i + 1):
                    closing[j] = i
                start = None
    return closing


# Where the docs list the members of a class: the heading of that section.
SECTION_HINTS: dict[str, str] = {
    "_Group": r"Group Surface",
    "_Pin": r"Pin Surface",
    "_InvisibleWallBuilder": r"Builder Surface",
    "_InvisibleSphereBuilder": r"Builder Surface",
    "_DynParamBuilder": r"Dynamic Parameters",
}


def _needles(feature: Feature) -> list[re.Pattern]:
    """Patterns that find where the docs speak of a feature, best first."""
    kind, _, name = feature.id.partition(":")
    if kind == "tool":
        return [re.compile(rf"^\|[^|]*`{name}\b"), re.compile(rf"`{name}\b[^`]*`"),
                re.compile(rf"(?<![\w]){name}(?![\w])")]
    if kind in ("prompt", "resource"):
        key = name if kind == "prompt" else feature.label
        return [re.compile(rf"`{re.escape(key)}`"), re.compile(re.escape(key), re.I)]
    if kind in ("panel", "op", "list", "prop") and feature.label:
        text = re.escape(feature.label)
        return [re.compile(rf"\*\*{text}\*\*"), re.compile(rf"`{text}`"),
                re.compile(rf"(?<![\w]){text}(?![\w])")]
    if kind == "api":
        member = re.escape(name.rsplit(".", 1)[-1])
        if "." not in name:
            return [re.compile(rf"`{re.escape(name.lstrip('_'))}`")]
        return [re.compile(rf"^\|[^|]*`\.?{member}\b"), re.compile(rf"`[^`\n]*\.?{member}\([^`\n]*`"),
                re.compile(rf"\.{member}\("), re.compile(rf"`\.{member}`|\.{member}\b")]
    if kind == "frontend":
        member = re.escape(name.rsplit(".", 1)[-1])
        return [re.compile(rf"`[^`\n]*\b{member}\b[^`\n]*`")]
    return []


def _section(lines: list[str], hint: str) -> range:
    """The line range under the first heading that matches *hint*."""
    for i, line in enumerate(lines):
        hit = re.match(r"(#+)\s+(.*)", line)
        if hit and re.search(hint, hit.group(2)):
            level = len(hit.group(1))
            for j in range(i + 1, len(lines)):
                other = re.match(r"(#+)\s", lines[j])
                if other and len(other.group(1)) <= level:
                    return range(i, j)
            return range(i, len(lines))
    return range(0)


def _find(feature: Feature, pages: dict[Path, list[str]]) -> tuple[Path, int] | None:
    kind, _, name = feature.id.partition(":")
    hint = SECTION_HINTS.get(name.split(".")[0])
    scopes: list[tuple[Path, range]] = []
    if hint:
        scopes = [(p, _section(lines, hint)) for p, lines in pages.items()]
        scopes = [(p, r) for p, r in scopes if len(r)]
    if kind == "api":
        # The Python API page is where its calls are listed.
        scopes += [(p, range(len(lines))) for p, lines in pages.items() if p.name == "python_api.md"]
    # The glossary defines terms; it is where a feature is found last.
    ordered = sorted(pages.items(), key=lambda item: item[0].name == "glossary.md")
    scopes += [(p, range(len(lines))) for p, lines in ordered]
    if kind in ("hint", "msg"):
        return _find_hint(feature, pages)
    needles = _needles(feature)

    def hit(path: Path, i: int, needle: re.Pattern) -> bool:
        line = pages[path][i]
        if DOC_MARK.search(line):
            return False
        if line.lstrip().startswith("#") and not re.match(
                r"#+\s+" + re.escape(feature.label or "\0") + r"\s*$", line):
            return False
        return bool(needle.search(line))

    if kind == "api":
        for path, span in scopes:
            for needle in needles:
                for i in span:
                    if hit(path, i, needle):
                        return path, i
        return None
    for needle in needles:
        for path, span in scopes:
            for i in span:
                if hit(path, i, needle):
                    return path, i
    return None


HINT_MATCH = 0.8  # share of a hint's words a paragraph must use to count as saying it


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{4,}", re.sub(r"\{[^}]*\}", " ", text.lower())))


def _find_hint(feature: Feature, pages: dict[Path, list[str]]) -> tuple[Path, int] | None:
    """The paragraph, row or item whose words best cover a hint's text."""
    want = _words(feature.label)
    if len(want) < 3:
        return None
    best, spot = 0.0, None
    for path, lines in pages.items():
        block: list[int] = []
        for i, line in enumerate(lines + [""]):
            row = line.lstrip().startswith("|")
            if line.strip() and not line.lstrip().startswith("#") and not row and not (
                    block and ITEM.match(line)):
                block.append(i)
                continue
            if block:
                got = len(want & _words(" ".join(lines[j] for j in block))) / len(want)
                if got > best:
                    best, spot = got, (path, block[0])
            block = [i] if (row or ITEM.match(line)) and line.strip() else []
            if row:  # a table row is a block of its own
                got = len(want & _words(line)) / len(want)
                if got > best:
                    best, spot = got, (path, i)
                block = []
    return spot if best >= HINT_MATCH else None


ITEM = re.compile(r"\s*([-*+]|\d+[.)])\s")


def _place(lines: list[str], fences: list[int], at: int) -> tuple[int, bool]:
    """Where a marker goes for a mention on line *at*: ``(line, inline)``.

    Inline (end of the row or item) for a table row or list item, so a marker
    never splits a wrapped phrase. Otherwise on a line of its own: after a
    heading or a code fence, before a paragraph.
    """
    if fences[at] >= 0:
        return fences[at] + 1, False
    if lines[at].lstrip().startswith("|"):
        return at, True
    if lines[at].lstrip().startswith("#"):
        return at + 1, False
    # Start of the block this line is in: a blank line, heading, table, fence
    # or the line of a list item that holds it.
    start = at
    while not ITEM.match(lines[start]) and start > 0 and lines[start - 1].strip() \
            and not lines[start - 1].lstrip().startswith(("#", "|", "```")):
        start -= 1
    if ITEM.match(lines[start]):
        end = start
        while (end + 1 < len(lines) and lines[end + 1].strip() and not ITEM.match(lines[end + 1])
               and lines[end + 1].startswith(" ") and fences[end + 1] < 0):
            end += 1
        return end, True
    return start, False


def add_docs() -> tuple[int, list[str]]:
    """Stub a doc marker at the first line that speaks of each undocumented feature."""
    features, _ = inventory()
    have = {fid for fid, _, _ in doc_markers()}
    pages = {p: p.read_text(encoding="utf-8").split("\n") for p in doc_files()}
    fences = {p: _fence_lines(lines) for p, lines in pages.items()}
    unplaced, seen = [], set()
    pending: dict[Path, dict[tuple[int, bool], list[str]]] = {}
    for feature in features:
        if feature.id in have or feature.id in EXEMPT or feature.id in seen or feature.no_doc:
            continue
        if feature.id.startswith("frontend:") and feature.documented_in_code:
            continue
        seen.add(feature.id)
        spot = _find(feature, pages)
        if not spot:
            unplaced.append(feature.id)
            continue
        path, i = spot
        pending.setdefault(path, {}).setdefault(_place(pages[path], fences[path], i), []).append(feature.id)
    placed = 0
    for path, groups in pending.items():
        lines = pages[path]
        for (at, inline), ids in sorted(groups.items(), reverse=True):
            tags = " ".join(f"<!-- [feature] {fid} -->" for fid in ids)
            if inline:
                lines[at] = lines[at].rstrip() + " " + tags
            else:
                lines.insert(at, tags)
            placed += len(ids)
        path.write_text("\n".join(lines), encoding="utf-8")
    return placed, unplaced


def main(argv: list[str]) -> int:
    mode = argv[1] if len(argv) > 1 else "check"
    if mode == "check":
        problems = check()
        print("\n".join(problems) if problems else "feature markers: all paired")
        return 1 if problems else 0
    if mode == "add-code":
        print(f"marked {add_code()} features in the code")
        return 0
    if mode == "add-docs":
        placed, unplaced = add_docs()
        print(f"stubbed {placed} doc markers; no place found for {len(unplaced)}:")
        print("\n".join(unplaced))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
