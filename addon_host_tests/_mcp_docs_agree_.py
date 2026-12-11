# File: addon_host_tests/_mcp_docs_agree_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the MCP pages, the add-on README and the tools' own descriptions say
# about a tool, an argument or a prompt agrees with the handler sources. The
# tools are read from the sources (no Blender): a function under one of the
# handler decorators is a tool, its parameters are its arguments, and a
# parameter without a default is required. So a renamed or removed tool or
# argument fails here until the page that names it is changed.
#
#   python -m pytest addon_host_tests/_mcp_docs_agree_.py

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MCP = ROOT / "blender_addon" / "mcp"
DOCS = ROOT / "docs" / "blender_addon"
# Every page but the ones about the Python API and the add-on's own debug
# server, whose backticked names are functions of those, not tools.
_NOT_TOOL_PAGES = {"python_api.md", "hot_reload.md"}
PAGES = sorted(
    p for p in DOCS.rglob("*.md") if p.name not in _NOT_TOOL_PAGES
)
README = ROOT / "blender_addon" / "README.md"


def _handler_files() -> list[Path]:
    return sorted((MCP / "handlers").glob("*.py")) + [MCP / "blender_handlers.py"]


def _tools() -> dict[str, dict]:
    """``{tool: {"file", "params", "required", "doc"}}`` read from the sources."""
    tools = {}
    for path in _handler_files():
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if not isinstance(node, ast.FunctionDef):
                continue
            for decorator in node.decorator_list:
                called = decorator.func if isinstance(decorator, ast.Call) else decorator
                if getattr(called, "id", "").endswith("_handler"):
                    args = node.args.args
                    defaults = len(node.args.defaults)
                    tools[node.name] = {
                        "file": path.name,
                        "params": [a.arg for a in args],
                        "required": [a.arg for a in args[: len(args) - defaults]],
                        "doc": ast.get_docstring(node) or "",
                    }
    return tools


TOOLS = _tools()
VERBS = {name.split("_")[0] for name in TOOLS}

# Every identifier the add-on's sources spell: the keys a tool reports and the
# names it reads are among them, so a name no source spells is a stale one.
_UNIVERSE: set[str] | None = None


def _universe() -> set[str]:
    global _UNIVERSE
    if _UNIVERSE is None:
        found: set[str] = set()
        for path in (ROOT / "blender_addon").rglob("*.py"):
            if "/debug/scenarios/" in str(path):
                continue
            found |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", path.read_text(encoding="utf-8", errors="ignore")))
        _UNIVERSE = found
    return _UNIVERSE


_CODE = re.compile(r"`{1,2}([a-z][a-z0-9]*(?:_[a-z0-9]+)+)`{1,2}")
_CALL = re.compile(r"`([a-z][a-z0-9_]+)\(([^`()]*(?:\([^`()]*\)[^`()]*)*)\)`")


def _readme_mcp_part() -> str:
    text = README.read_text(encoding="utf-8")
    start = text.index("### `mcp/` - Model Context Protocol Server")
    end = text.index("### `lib/`")
    return text[start:end]


def _pages() -> dict[str, str]:
    pages = {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in PAGES}
    pages["blender_addon/README.md (mcp)"] = _readme_mcp_part()
    return pages


def _argument_names(body: str, params: list[str] | None = None) -> list[str]:
    """The arguments a written call gives: names as written, and the parameter
    a positional example value (``"<object>::Roots"``) stands in for."""
    names = []
    position = 0
    for part in re.split(r",(?![^\[\{]*[\]\}])", body):
        part = part.strip()
        if not part or part == "...":
            continue
        keyword = re.match(r"[a-z_][a-z0-9_]*\s*=", part)
        if re.match(r"[a-z_][a-z0-9_]*\b", part):
            names.append(re.split(r"[=:\s]", part.lstrip("*"))[0])
        elif params is not None and not keyword and position < len(params):
            names.append(params[position])
        if not keyword:
            position += 1
    return names


def test_the_reader_finds_the_tools():
    assert len(TOOLS) > 200


@pytest.mark.parametrize("page", sorted(_pages()))
def test_a_call_written_in_a_page_names_arguments_the_tool_takes(page):
    text = _pages()[page]
    wrong = []
    for call in _CALL.finditer(text):
        name, body = call.group(1), call.group(2)
        if name not in TOOLS:
            continue
        given = _argument_names(body, TOOLS[name]["params"])
        unknown = [a for a in given if a not in TOOLS[name]["params"]]
        elided = "..." in body
        absent = [] if elided or not given else [
            r for r in TOOLS[name]["required"] if r not in given
        ]
        if unknown or absent:
            wrong.append((name, "unknown", unknown, "missing", absent))
    assert wrong == []


def _stale_names(text: str) -> list[str]:
    stale = []
    for match in _CODE.finditer(text):
        name = match.group(1)
        if name in TOOLS or name in _universe():
            continue
        if name.split("_")[0] in VERBS:
            stale.append(name)
    return sorted(set(stale))


@pytest.mark.parametrize("page", sorted(_pages()))
def test_a_name_a_page_gives_is_a_tool_or_something_the_add_on_spells(page):
    assert _stale_names(_pages()[page]) == []


def test_a_name_a_tool_description_gives_is_a_tool_or_something_the_add_on_spells():
    wrong = {n: _stale_names(t["doc"]) for n, t in TOOLS.items() if _stale_names(t["doc"])}
    assert wrong == {}


def test_a_tool_description_names_only_arguments_its_tool_takes_when_it_calls_it():
    wrong = []
    for name, tool in TOOLS.items():
        for call in _CALL.finditer(tool["doc"]):
            callee, body = call.group(1), call.group(2)
            if callee not in TOOLS:
                continue
            given = _argument_names(body, TOOLS[callee]["params"])
            unknown = [a for a in given if a not in TOOLS[callee]["params"]]
            if unknown:
                wrong.append((name, callee, unknown))
    assert wrong == []


def test_the_readme_lists_every_tool_under_its_file_and_counts_it():
    text = _readme_mcp_part()
    listed: dict[str, list[str]] = {}
    for match in re.finditer(r"\*\*(\w+\.py)\*\* \((\d+) handlers\): (.+?)\.\n", text):
        names = re.findall(r"`([a-z_0-9]+)`", match.group(3))
        assert int(match.group(2)) == len(names), match.group(1)
        listed[match.group(1)] = names
    read: dict[str, list[str]] = {}
    for name, tool in TOOLS.items():
        if tool["file"] != "blender_handlers.py":
            read.setdefault(tool["file"], []).append(name)
    assert {k: sorted(v) for k, v in listed.items()} == {k: sorted(v) for k, v in read.items()}
    table = re.findall(r"^\| `([a-z_0-9]+)` \|", text, flags=re.M)
    assert sorted(table) == sorted(n for n, t in TOOLS.items() if t["file"] == "blender_handlers.py")


def test_the_interaction_paragraph_names_the_tools_that_wait():
    spec = (MCP / "undo_steps.py").read_text(encoding="utf-8")
    waits = ast.literal_eval(
        re.search(r"NO_STEP_WAITS = frozenset\((\{.*?\})\)", spec, flags=re.S).group(1)
    )
    page = (DOCS / "integrations" / "mcp.md").read_text(encoding="utf-8")
    paragraph = page[page.index("While the user is in the middle"):]
    paragraph = paragraph[: paragraph.index("Reads, the abort")]
    named = {n for n in re.findall(r"`([a-z_0-9]+)`", paragraph) if n in TOOLS}
    assert named == set(waits)


def test_the_prompt_table_names_each_prompt_and_its_arguments():
    source = ast.parse((MCP / "prompts.py").read_text(encoding="utf-8"))
    prompts = None
    for node in source.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_PROMPTS":
            prompts = ast.literal_eval(node.value)
    assert prompts and len(prompts) == 4
    page = (DOCS / "integrations" / "mcp.md").read_text(encoding="utf-8")
    rows = {}
    for match in re.finditer(r"^\| `(\w+)`\s+\| ([^|]+)\|", page, flags=re.M):
        if match.group(1) in prompts:
            rows[match.group(1)] = re.findall(r"`(\w+)`", match.group(2))
    assert set(rows) == set(prompts)
    for name, spec in prompts.items():
        required = [a["name"] for a in spec["arguments"] if a["required"]]
        optional = [a["name"] for a in spec["arguments"] if not a["required"]]
        assert sorted(rows[name]) == sorted(required + optional), name
        row = re.search(rf"^\| `{name}`\s+\| ([^|]+)\|", page, flags=re.M).group(1)
        for arg in required:
            assert re.search(rf"`{arg}`[^,)]*\(required\)", row), (name, arg)
        for arg in optional:
            assert f"`{arg}`" in row and f"`{arg}` (required)" not in row, (name, arg)


def test_every_argument_a_tool_takes_is_described_in_its_args_block_and_no_other():
    wrong = []
    for path in _handler_files():
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if node.__class__ is not ast.FunctionDef or node.name not in TOOLS:
                continue
            params = [a.arg for a in node.args.args]
            block = re.search(r"\nArgs:\n(.*?)(\n\n[A-Z]|\Z)", ast.get_docstring(node) or "", re.S)
            described = re.findall(r"^    (\w+):", block.group(1), re.M) if block else []
            if params and sorted(described) != sorted(params):
                wrong.append((node.name, params, described))
    assert wrong == []


def test_a_tool_or_argument_a_prompt_names_exists():
    source = ast.parse((MCP / "prompts.py").read_text(encoding="utf-8"))
    params = {p for tool in TOOLS.values() for p in tool["params"]}
    choices = {"linux_native", "win_native", "mac_native",
               "diagnose_failure", "pin_and_constrain", "tune_parameters"}
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(source)
        if isinstance(node, ast.Module | ast.FunctionDef)
        and node.body and isinstance(node.body[0], ast.Expr)
    }
    said = set()
    for node in ast.walk(source):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in docstrings):
            said |= set(re.findall(r"\b[a-z]+(?:_[a-z]+)+\b", node.value))
    unknown = sorted(
        w for w in said
        if w not in TOOLS and w not in params and w not in choices
    )
    assert unknown == []
