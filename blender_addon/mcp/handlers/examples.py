# File: handlers/examples.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP tools for the Examples panel: list the example scripts the add-on
# ships, and populate a scene with one. The catalog is read by
# ``core/example_catalog.py`` (structure only, nothing executed), and a
# populate runs ``ui/examples.populate_example``, the function behind the
# panel's Populate button.

from typing import Literal, Optional

import bpy  # pyright: ignore

from ...core import example_catalog as catalog
from ..decorators import MCPError, mcp_handler
from ..tool_steps import run_steps_over_redraws
from ..undo_steps import mark_written


def _param_entry(param: catalog.Param, limits: dict) -> dict:
    default = param.default
    if isinstance(default, tuple):
        default = list(default)
    entry = {
        "name": param.name,
        "kind": param.kind,
        "default": default,
        "optional": param.optional,
    }
    if param.name in limits:
        entry["minimum"], entry["maximum"] = limits[param.name]
    return entry


def _budget_entry(budget: "catalog.Budget | None") -> dict | None:
    if budget is None:
        return None
    return {"what": budget.what, "most": budget.most, "parameters": list(budget.names)}


def _check_value(param: catalog.Param, value):
    """*value* in the type ``build()`` takes for *param*, or a refusal by name."""
    if value is None:
        if not param.optional:
            raise MCPError(f"parameter '{param.name}' cannot be null")
        return None
    kind = param.kind
    number = isinstance(value, int | float) and not isinstance(value, bool)
    # JSON does not tell 2.0 from 2, so a whole number sent as a float is that
    # integer, as it is for every integer argument of every tool.
    if kind == catalog.INT and isinstance(value, float) and value.is_integer():
        value = int(value)
    if kind == catalog.INT and isinstance(value, int) and not isinstance(value, bool):
        # The panel's field is a 32-bit integer, so it holds nothing past it.
        if not -(2**31) <= value < 2**31:
            raise MCPError(
                f"parameter '{param.name}' takes a 32-bit integer, got {value!r}"
            )
        return value
    if kind == catalog.FLOAT and number:
        return float(value)
    if kind == catalog.BOOL and isinstance(value, bool):
        return value
    if kind == catalog.STR and isinstance(value, str):
        return value
    if kind == catalog.VEC3 and isinstance(value, list | tuple) and len(value) == 3 and all(
        isinstance(v, int | float) and not isinstance(v, bool) for v in value
    ):
        return tuple(float(v) for v in value)
    expected = {
        catalog.INT: "an integer",
        catalog.FLOAT: "a number",
        catalog.BOOL: "a boolean",
        catalog.STR: "a string",
        catalog.VEC3: "three numbers",
    }[kind]
    raise MCPError(f"parameter '{param.name}' takes {expected}, got {value!r}")


# [feature] tool:list_examples
@mcp_handler
def list_examples():
    """List the example scenes the Examples panel can populate.

    Scripts are read from disk now, without running them.
    Each entry has:

    - `key`: what populate_example takes.
    - `title` and `description`.
    - `parameters`: build()'s keyword parameters that a panel field can hold.
      Each has `kind` (INT, FLOAT, BOOL, STR or VEC3), `default` and `optional`.
      `optional` means the default is null and the script picks a value.
      `minimum` and `maximum` appear when the script bounds the value.
    - `budget`: null, or a limit on the whole build. `what` it counts (vertices or curve points), the `most` allowed, and the `parameters` sizing it together.
    - `skipped`: build() parameters without a panel field, which keep their defaults.
    - `error`: why the entry cannot be populated.
    """
    examples = yield from run_steps_over_redraws("Examples", lambda _run, _seconds: catalog.read_catalog_steps())
    return {
        "examples": [
            {
                "key": example.key,
                "title": example.title,
                "description": example.description,
                "parameters": [
                    _param_entry(p, {n: (lo, hi) for n, lo, hi in example.limits})
                    for p in example.params
                ],
                "budget": _budget_entry(example.budget),
                "skipped": list(example.skipped),
                "error": example.error or None,
            }
            for example in examples
        ],
        "count": len(examples),
    }


# [feature] tool:populate_example
@mcp_handler
def populate_example(
    example: str,
    target: Literal["NEW", "CURRENT"] = "NEW",
    parameters: Optional[dict] = None,
    setup: Literal["PANELS", "NODES"] = "PANELS",
):
    """Populate a scene with an example scene, as Populate does.

    The script is loaded fresh, clears the solver setup, then runs build().
    NEW uses a new Blender scene, made active, leaving the rest untouched.
    CURRENT first resets this scene's groups, pins and parameters.
    Either way, objects and meshes with the example's names are replaced in every scene.
    A failed build removes the new scene it made.

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.
    Also refused while frames are applied from a fetch or simulation.
    Also refused while a Run awaits the server, since its start puts every shape back.

    Args:
        example: The example's key, from list_examples.
        target: NEW for a new scene, or CURRENT for this one.
        parameters: Values for build()'s parameters by name, as list_examples
            gives them. An omitted one takes the default. Null lets the script
            choose, for optional parameters. Refused before building if a value
            is out of range or over budget, or the script cannot build it (e.g.
            a fabric with no yarn, an empty object_name, an unknown
            friction_mode).
        setup: NODES also makes a node graph that describes the whole setup
            and manages it, for get_node_graph, edit_node_graph and
            apply_node_graph. PANELS makes none.
    """
    from ...ui.examples import populate_example as populate

    entry = next((e for e in catalog.read_catalog() if e.key == example), None)
    if entry is None:
        keys = ", ".join(e.key for e in catalog.read_catalog()) or "none"
        raise MCPError(f"No example named {example!r}; the examples are: {keys}")
    if entry.error:
        raise MCPError(f"{entry.title} cannot be populated: {entry.error}")
    target = (target or "").strip().upper()
    if target not in ("NEW", "CURRENT"):
        raise MCPError(f"target must be NEW or CURRENT, got {target!r}")
    setup = (setup or "").strip().upper()
    if setup not in ("PANELS", "NODES"):
        raise MCPError(f"setup must be PANELS or NODES, got {setup!r}")
    by_name = {p.name: p for p in entry.params}
    kwargs = {}
    for name, value in (parameters or {}).items():
        param = by_name.get(name)
        if param is None:
            known = ", ".join(by_name) or "none"
            raise MCPError(
                f"{entry.title} has no parameter {name!r}; its parameters are: {known}"
            )
        kwargs[name] = _check_value(param, value)
    from ...ui.examples import build_refusal

    refusal = build_refusal(
        entry, {p.name: p.default for p in entry.params} | kwargs)
    if refusal:
        raise MCPError(f"{entry.title} was not populated: {refusal}")
    from ...ui.examples import populate_refusal

    refusal = populate_refusal()
    if refusal:
        raise MCPError(f"{entry.title} was not populated: {refusal}")
    from ...nodes.tree import scene_nodes

    # A build that fails part way keeps what it replaced and, in this scene,
    # the cleared setup.
    mark_written()
    try:
        scene = populate(bpy.context, entry, kwargs, target, setup)
    except Exception as exc:
        raise MCPError(f"{entry.title} failed to populate: {type(exc).__name__}: {exc}") from exc
    return {
        "message": f"Populated '{entry.title}' into scene '{scene.name}'",
        "example": entry.key,
        "scene": scene.name,
        "target": target,
        "node_graph": scene_nodes(scene).tree.name if setup == "NODES" else None,
        "parameters": {
            name: list(value) if isinstance(value, tuple) else value
            for name, value in kwargs.items()
        },
    }
