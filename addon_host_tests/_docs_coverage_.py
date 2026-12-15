# File: addon_host_tests/_docs_coverage_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The add-on's documentation keeps up with the add-on: every panel, button and
# property is named on some page (or listed below with the reason it is not),
# what a page tells the reader to click exists, the defaults the tables quote
# are the code's, and every image, link and screenshot entry resolves. The
# add-on is read from its sources, so no Blender is needed. Every MCP tool is
# named on a page and every Blender Python API method is written there as a
# call. MCP arguments are covered by _mcp_docs_agree_.py.
#
#   python -m pytest addon_host_tests/_docs_coverage_.py

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADDON = ROOT / "blender_addon"
DOCS = ROOT / "docs"
PAGES = sorted([*(DOCS / "blender_addon").rglob("*.md"),
                *(DOCS / "blender_addon").rglob("*.rst"),
                DOCS / "index.rst"])
IMAGES = DOCS / "blender_addon" / "images"
# The generated references repeat the sources, so naming something there does
# not document it.
GENERATED = {"mcp_reference.rst", "python_api_reference.rst"}

# Operators no page needs to name, by bl_idname, each with why.
UNDOCUMENTED_OPERATORS: dict[str, str] = {
    "ppf.report_refusal": "internal: shows another operator's refusal",
    "ppf.frame_pump": "internal: drives timers, has no button",
    "scene.select_statistics_object": "internal: the row click of a list",
}
# Property UI names no page needs to use, each with why.
UNDOCUMENTED_PROPERTIES: dict[str, str] = {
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
    "Transfer World Matrices JSON": "hidden storage: transforms at Transfer",
    "Pending Transfer World Matrices JSON": "hidden storage: transforms awaiting the upload",
    "Statistics Object": "hidden storage behind the menu drawn as Object",
    "Log Path": "drawn with no text, under the heading Console Log Export",
    "MCP Settings": "drawn as a triangle beside the MCP Server header",
    "Show Group": "drawn as the triangle on a group's header row",
    "Show Overlay": "drawn as an eye icon",
    "Material Preset": "drawn as Preset",
    "Pin Size": "drawn as Size",
    "Reference Source": "drawn as Source",
    "UUID Migration Result": "drawn as its value, the line under Run UUID Migration",
}


# MCP tools no page needs to name, each with why.
UNDOCUMENTED_TOOLS: dict[str, str] = {}
# @blender_api members no page needs to write as a call, each with why.
UNSHOWN_API: dict[str, str] = {}


def _constant_value(node) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _sources() -> list[ast.Module]:
    skip = {"debug", "tests", "wheels", "__pycache__"}
    return [ast.parse(p.read_text(encoding="utf-8"))
            for p in sorted(ADDON.rglob("*.py"))
            if not skip & set(p.relative_to(ADDON).parts)]


TREES = _sources()


def _classes() -> tuple[dict[str, str], dict[str, str]]:
    """``{bl_idname: bl_label}`` of the operators and of the panels."""
    operators, panels = {}, {}
    for tree in TREES:
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            attrs = {t.id: _constant_value(st.value) for st in node.body if isinstance(st, ast.Assign)
                     for t in st.targets if isinstance(t, ast.Name)}
            label = attrs.get("bl_label")
            if not label:
                continue
            bases = " ".join(ast.unparse(b) for b in node.bases)
            if "Panel" in bases:
                panels[attrs.get("bl_idname") or node.name] = label
            elif "Operator" in bases:
                operators[attrs.get("bl_idname") or node.name] = label
    return operators, panels


def _properties() -> tuple[set[str], dict[str, list]]:
    """Every property's UI name, and ``{identifier: [defaults]}``."""
    names, defaults, unknown = set(), {}, set()
    tables = {}
    for tree in TREES:
        for node in tree.body:
            if (isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Dict)):
                target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
                try:
                    tables[ast.unparse(target)] = ast.literal_eval(node.value)
                except ValueError:
                    continue
    for tree in TREES:
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign):
                key, call = node.target, node.annotation
                if not isinstance(call, ast.Call):
                    call = node.value
            else:
                continue
            if not (isinstance(key, ast.Name) and isinstance(call, ast.Call)
                    and ast.unparse(call.func).endswith("Property")):
                continue
            kwargs = {k.arg: k.value for k in call.keywords}
            name = _constant_value(kwargs.get("name"))
            if name:
                names.add(name)
            given = kwargs.get("default")
            if isinstance(given, ast.Subscript) and ast.unparse(given.value) in tables:
                value = tables[ast.unparse(given.value)][ast.literal_eval(given.slice)]
            elif given is not None:
                try:
                    value = ast.literal_eval(given)
                except ValueError:
                    unknown.add(key.id)
                    continue
            elif ast.unparse(call.func).endswith("BoolProperty"):
                value = False
            else:
                continue
            defaults.setdefault(key.id, []).append(value)
    for table in tables.values():
        for key, value in table.items():
            if key in defaults:
                defaults[key].append(value)
    return names, {k: v for k, v in defaults.items() if k not in unknown}


OPERATORS, PANELS = _classes()
PROPERTY_NAMES, DEFAULTS = _properties()
GUIDE = re.sub(r"\s+", " ", "\n".join(
    p.read_text(encoding="utf-8") for p in PAGES if p.name not in GENERATED))


def unnamed(labels, text: str) -> list[str]:
    """The labels *text* never spells."""
    return sorted(label for label in labels
                  if not re.search(r"(?<![A-Za-z])" + re.escape(label) + r"(?![A-Za-z])", text))


def _literal_strings() -> set[str]:
    return {s.strip().rstrip(":.…") for tree in TREES for node in ast.walk(tree)
            if (s := _constant_value(node))}


# Buttons of Blender itself that a page may tell the reader to press.
BLENDER_BUTTONS = {
    "Install from Disk", "OK", "Apply", "Edit Mode", "Object Mode", "Save",
    "Save As", "Install", "Get Extensions", "Add", "Delete", "Allow Access",
    "Repositories",
}
_PRESS = re.compile(r"\b(?:[Cc]lick|[Pp]ress)(?:es|ing)?\s+(?:on\s+)?(?:the\s+)?\*\*([^*\n]+)\*\*")


def unknown_buttons(text: str, known: set[str]) -> list[str]:
    """What *text* says to click that neither the add-on nor Blender names."""
    def exists(label: str) -> bool:
        label = label.strip().rstrip(":.…")
        if label.endswith(" N"):  # "Add Frame 12" is built from "Add Frame {frame}"
            return any(k.startswith(label[:-1] + "{") for k in known)
        return label in known

    return sorted({m.group(1) for m in _PRESS.finditer(text) if not exists(m.group(1))})


def _cells(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def _shown(value) -> set[str]:
    if isinstance(value, bool):
        return {"on" if value else "off", str(value)}
    if isinstance(value, (int, float)):
        return {f"{value:g}", str(value), str(float(value))}
    return {str(value), f'"{value}"'}


def wrong_defaults(text: str, defaults: dict[str, list]) -> list[str]:
    """Table rows whose Default cell is a plain value the code does not give.

    Only rows that name a property key in backticks are read, and only when
    the cell starts with a number or on/off/True/False."""
    wrong, column = [], None
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            column = None
            continue
        cells = _cells(line)
        if "Default" in cells:
            column = cells.index("Default")
            continue
        if column is None or column >= len(cells):
            continue
        cell = re.sub(r"(?<=\d)[ ,](?=\d{3}(?!\d))", "", cells[column].strip("`* "))
        plain = re.match(r"(?:on|off|True|False|-?\d+(?:\.\d+)?)(?![\w.])", cell)
        keys = [k for i, c in enumerate(cells) if i != column
                for k in re.findall(r"^`([a-z][a-z0-9_]*)`", c) if k in defaults]
        if plain and keys:
            allowed = set().union(*(_shown(v) for k in keys for v in defaults[k]))
            if plain.group(0) not in allowed:
                wrong.append(f"{keys[0]}: page says {plain.group(0)}, code {sorted(allowed)}")
    return wrong


def _links(page: Path) -> list[str]:
    text = re.sub(r"```(?!\{).*?```|`[^`\n]*`", "", page.read_text(encoding="utf-8"), flags=re.S)
    return (re.findall(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", text)
            + re.findall(r"(?:\{(?:figure|image)\}|\.\. (?:figure|image)::)\s+(\S+)", text)
            + re.findall(r"<(?:img|source|video)[^>]*?\b(?:src|poster)=\"([^\"]+)\"", text))


def _slugs(page: Path) -> set[str]:
    """The anchors a page offers: its headings, as MyST names them, and labels."""
    text = page.read_text(encoding="utf-8")
    slugs = set(re.findall(r"^\(([\w-]+)\)=", text, re.M))
    for title in re.findall(r"^#{1,6} +(.+?) *$", re.sub(r"```.*?```", "", text, flags=re.S), re.M):
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)|[`*]", r"\1", title)
        slug = re.sub(r"[^\w\- ]", "", title.strip().lower()).replace(" ", "-")
        n, unique = 1, slug
        while unique in slugs:
            unique, n = f"{slug}-{n}", n + 1
        slugs.add(unique)
    return slugs


# Pages the docs build writes, each mapped to its generator: they are not in a
# fresh clone, so a link to one holds while its generator does.
GENERATED_PAGES = {
    ROOT / "docs" / "blender_addon" / "integrations" / f"{page}.rst": ROOT / "docs" / script
    for page, script in (
        ("mcp_reference", "generate_mcp_reference.py"),
        ("python_api_reference", "generate_blender_api_reference.py"),
    )
}


def broken_links(page: Path) -> list[str]:
    broken = []
    for link in _links(page):
        if re.match(r"[a-z][a-z+.-]*:", link):
            continue
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        if not target.exists() and path.startswith("../") and page.parent.name == "blender_addon":
            target = IMAGES / "gallery" / path[3:]
        if target in GENERATED_PAGES and GENERATED_PAGES[target].is_file():
            continue
        if not target.exists():
            broken.append(f"{page.relative_to(ROOT)}: {link}")
        elif anchor and target.suffix == ".md" and anchor not in _slugs(target):
            broken.append(f"{page.relative_to(ROOT)}: no anchor {link}")
    return broken


MAX_SENTENCE_WORDS = 25


def long_sentences(text: str) -> list[str]:
    """Prose sentences over the limit. Code, directives, tables, HTML and
    block quotes are not prose; a link, a code span or a message counts as
    one word."""
    text = re.sub(r"^([ \t]*)(`{3,}|~{3,}).*?^\1\2[ \t]*$", "\n", text, flags=re.S | re.M)
    text = re.sub(r"<!--.*?-->|<(table|div)\b.*?</\1>", "\n", text, flags=re.S)
    blocks = re.split(r"\n\s*\n|\n(?=\s*(?:[-*]|\d+\.) )|\n(?=[ \t]*[|#<:])", text)
    long = []
    for block in blocks:
        block = " ".join(block.split())
        if not block or block[0] in "#|<:(>":
            continue
        flat = re.sub(r"`[^`]*`|(?<![*\w])\*(?![* ])[^*]*\*(?![*\w])",
                      lambda m: "x." if m[0].endswith((".*", "?*")) else "x", block)
        flat = re.sub(r"\]\([^)]*\)|\{\w+\}", "", flat)
        long += [
            sentence for sentence in re.split(r"(?<=[.!?])[*\"')\]]*\s+", flat)
            if len(sentence.split()) > MAX_SENTENCE_WORDS
        ]
    return long


def test_sentences_are_short():
    pages = [p for p in PAGES if p.suffix == ".md"]
    assert [f"{p.relative_to(ROOT)}: {s}" for p in pages for s in long_sentences(p.read_text(encoding="utf-8"))] == []


def published_docstrings() -> list[tuple[str, str]]:
    """The docstrings the generated references publish: every MCP tool and
    every ``@blender_api`` class and method."""
    addon = ROOT / "blender_addon"
    found = []
    for path in sorted([*(addon / "mcp" / "handlers").glob("*.py"), addon / "mcp" / "blender_handlers.py",
                        *(addon / "ops" / "api").glob("*.py")]):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                continue
            marks = [ast.unparse(d).split("(")[0] for d in node.decorator_list]
            if any(m.endswith("_handler") or m == "blender_api" for m in marks):
                found.append((f"{path.relative_to(ROOT)}:{node.name}", ast.get_docstring(node) or ""))
    return found


def test_published_docstrings_have_short_sentences():
    docstrings = published_docstrings()
    assert len(docstrings) > 200
    literal = r"::\n\n(?:(?:[ \t]+.*)?\n)*(?:[ \t]+.*)?"
    assert [f"{where}: {s}" for where, doc in docstrings
            for s in long_sentences(re.sub(literal, ".\n\n", doc))] == []


def test_a_long_sentence_is_seen():
    assert long_sentences("word " * 26 + "end.\n") and not long_sentences("Short. *A message.* " + "word " * 20 + "end.\n")


def test_every_panel_and_button_is_named_in_a_page():
    labels = {**{i: l for i, l in OPERATORS.items() if i not in UNDOCUMENTED_OPERATORS}, **PANELS}
    assert unnamed(set(labels.values()), GUIDE) == []


def test_every_property_is_named_in_a_page():
    assert unnamed(PROPERTY_NAMES - set(UNDOCUMENTED_PROPERTIES), GUIDE) == []


def test_exclusions_name_what_exists_and_is_still_unnamed():
    assert set(UNDOCUMENTED_OPERATORS) - set(OPERATORS) == set()
    assert set(UNDOCUMENTED_PROPERTIES) - PROPERTY_NAMES == set()


def test_what_a_page_says_to_click_exists():
    known = _literal_strings() | BLENDER_BUTTONS
    assert unknown_buttons(GUIDE, known) == []


def test_quoted_defaults_are_the_codes():
    assert [f"{p.name}: {w}" for p in PAGES if p.suffix == ".md"
            for w in wrong_defaults(p.read_text(encoding="utf-8"), DEFAULTS)] == []


def test_links_and_anchors_resolve():
    pages = [p for p in PAGES if p.suffix == ".md" or p.name == "index.rst"]
    assert [b for p in pages for b in broken_links(p)] == []


def test_every_image_is_used():
    used = {(p.parent / link.partition("#")[0]).resolve()
            for p in PAGES for link in _links(p) if not re.match(r"[a-z][a-z+.-]*:", link)}
    used |= {IMAGES / "gallery" / link[3:]
             for link in _links(DOCS / "blender_addon" / "gallery.md") if link.startswith("../")}
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert [str(i.relative_to(ROOT)) for i in sorted(IMAGES.rglob("*"))
            if i.is_file() and i.resolve() not in used
            and str(i.relative_to(ROOT)) not in readme] == []


def test_every_screenshot_entry_has_its_image_and_scripts():
    tools = DOCS / "tools"
    wrong = []
    for path in sorted((tools / "shots").glob("*.toml")):
        for shot in tomllib.loads(path.read_text(encoding="utf-8")).get("shot", []):
            if not (IMAGES / shot["image"]).is_file():
                wrong.append(f"{path.name}: no image {shot['image']}")
            wrong += [f"{path.name}: no script {shot[k]}" for k in ("pre", "action")
                      if k in shot and not (tools / shot[k]).is_file()]
    assert wrong == []


def api_members(source: str) -> list[tuple[str, set[str]]]:
    """``(Class.name, decorator names)`` of each public method and property."""
    return [(f"{cls.name}.{node.name}", {ast.unparse(d).split("(")[0] for d in node.decorator_list})
            for cls in ast.parse(source).body if isinstance(cls, ast.ClassDef)
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")]


API = [m for p in sorted((ADDON / "ops" / "api").glob("*.py"))
       for m in api_members(p.read_text(encoding="utf-8"))]


def unmarked(members) -> list[str]:
    """The public members the reference generator was not told about."""
    return sorted(n for n, marks in members if not marks & {"blender_api", "blender_api_hide"})


def unshown(members, text: str) -> list[str]:
    """The ``@blender_api`` members *text* never writes as ``x.name(``, or as
    ``x.name`` for a property."""
    return sorted(
        n for n, marks in members
        if "blender_api" in marks and not re.search(
            r"\." + n.split(".")[1] + (r"\b" if "property" in marks else r"\("), text))


def tool_names() -> list[str]:
    addon = ROOT / "blender_addon"
    return [node.name
            for path in [*sorted((addon / "mcp" / "handlers").glob("*.py")), addon / "mcp" / "blender_handlers.py"]
            for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.FunctionDef)
            and any(ast.unparse(d).split("(")[0].endswith("_handler") for d in node.decorator_list)]


def unnamed_tools(names, text: str) -> list[str]:
    """The tool names *text* never spells as a whole identifier."""
    return sorted(n for n in names if not re.search(r"(?<!\w)" + n + r"(?!\w)", text))


def test_every_public_api_method_is_marked():
    assert len(API) > 80
    assert unmarked(API) == []


def test_every_api_method_is_written_as_a_call_in_a_page():
    assert unshown([m for m in API if m[0] not in UNSHOWN_API], GUIDE) == []


def test_every_mcp_tool_is_named_in_a_page():
    tools = tool_names()
    assert len(tools) > 200
    assert unnamed_tools(set(tools) - set(UNDOCUMENTED_TOOLS), GUIDE) == []


def test_api_and_tool_exclusions_name_what_exists():
    assert set(UNDOCUMENTED_TOOLS) - set(tool_names()) == set()
    assert set(UNSHOWN_API) - {n for n, _ in API} == set()


def test_the_api_checks_see_a_defect():
    members = api_members(
        "class A:\n"
        "    @blender_api\n    def shown(self): ...\n"
        "    @blender_api\n    def named_only(self): ...\n"
        "    @property\n    @blender_api\n    def size(self): ...\n"
        "    def forgotten(self): ...\n"
        "    @blender_api_hide\n    def hidden(self): ...\n"
        "    def _private(self): ...\n")
    assert unmarked(members) == ["A.forgotten"]
    assert unshown(members, "`a.shown()`, the `named_only` tool, `a.sizes`") == ["A.named_only", "A.size"]
    assert unshown(members, "a.shown() a.named_only(1) a.size") == []
    assert unnamed_tools({"abort_bake", "merge"}, "`abort_bake`, `merge_by_distance`") == ["merge"]


def test_the_checks_see_a_defect(tmp_path):
    assert unnamed({"Transfer", "Run"}, "Click **Run**, then Transferred") == ["Transfer"]
    assert unknown_buttons("Click **Transmit** then press **Run**", {"Run"}) == ["Transmit"]
    table = "| UI | Key | Default |\n| --- | --- | --- |\n| FPS | `frame_rate` | 30 |\n"
    assert wrong_defaults(table, {"frame_rate": [60]}) == ["frame_rate: page says 30, code ['60', '60.0']"]
    assert wrong_defaults(table.replace("30", "60"), {"frame_rate": [60]}) == []
    page = tmp_path / "p.md"
    page.write_text("# A Title\n[a](#a-title) [b](#gone) ![c](missing.png)\n", encoding="utf-8")
    global ROOT
    root, ROOT = ROOT, tmp_path
    try:
        assert broken_links(page) == ["p.md: no anchor #gone", "p.md: missing.png"]
    finally:
        ROOT = root
