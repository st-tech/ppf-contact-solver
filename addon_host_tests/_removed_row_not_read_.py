# File: _removed_row_not_read_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A row of a Blender collection is not read after it is removed.
#
# ``row = rows[i]`` followed by ``rows.remove(i)`` leaves ``row`` naming the
# element that moved into slot ``i``, another one's data. Both single-frame
# bakes cleaned up the pins and merge pairs of the wrong object that way.

import ast
import pathlib

ADDON = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"


def stale_reads(source):
    """Lines that read a name bound to ``c[i]`` after ``c.remove(...)``."""
    found = set()
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        nodes = list(ast.walk(fn))
        rows = [
            (n.targets[0].id, ast.unparse(n.value.value), n.lineno)
            for n in nodes
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Subscript)
            and isinstance(n.targets[0], ast.Name)
        ] + [
            # ``row = rows.get(name)`` names a row of the collection as well.
            (n.targets[0].id, ast.unparse(n.value.func.value), n.lineno)
            for n in nodes
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Attribute)
            and n.value.func.attr == "get"
            and isinstance(n.targets[0], ast.Name)
        ]
        removes = [
            (ast.unparse(n.func.value), n.lineno)
            for n in nodes
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "remove"
        ]
        for name, collection, bound in rows:
            for removed_from, removed in removes:
                if removed_from != collection or removed <= bound:
                    continue
                # Up to the name being bound again, in line order.
                rebound = min(
                    (n.lineno for n in nodes
                     if isinstance(n, ast.Name) and n.id == name
                     and isinstance(n.ctx, ast.Store) and n.lineno > removed),
                    default=float("inf"),
                )
                found.update(
                    n.lineno for n in nodes
                    if isinstance(n, ast.Name) and n.id == name
                    and isinstance(n.ctx, ast.Load)
                    and removed < n.lineno < rebound
                )
    return sorted(found)


def test_the_check_sees_a_stale_read():
    source = (
        "def f(g, i):\n"
        "    row = g.rows[i]\n"
        "    g.rows.remove(i)\n"
        "    use(row.uuid)\n"
    )
    assert stale_reads(source) == [4]


def test_the_check_sees_a_stale_read_of_a_get():
    source = (
        "def f(d, name):\n"
        "    attr = d.attributes.get(name)\n"
        "    d.attributes.remove(attr)\n"
        "    use(attr.name)\n"
    )
    assert stale_reads(source) == [4]


def test_the_check_accepts_a_value_read_first():
    source = (
        "def f(g, i):\n"
        "    row = g.rows[i]\n"
        "    uuid = row.uuid\n"
        "    g.rows.remove(i)\n"
        "    use(uuid)\n"
    )
    assert stale_reads(source) == []


def test_no_removed_row_is_read():
    bad = {
        str(path.relative_to(ADDON)): lines
        for path in sorted(ADDON.rglob("*.py"))
        if "wheels" not in path.parts
        and (lines := stale_reads(path.read_text(encoding="utf-8")))
    }
    assert bad == {}
