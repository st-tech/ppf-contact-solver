# License: GPL-3.0-or-later
"""Integration module for the decorator-based MCP system."""

from collections.abc import Callable
from typing import Any

from .decorators import get_handler_registry


def get_integrated_tools_list() -> list[dict[str, Any]]:
    """Return every registered tool schema, as each handler declares it.

    A tool's description and input schema are its whole reference: they come
    from the handler that implements the tool, so they cannot describe a tool
    other than the one that runs. An argument that carries an add-on
    property's value also states that property's limits, read off the
    property when the list is asked for (see ``mcp.rna_bindings``).
    """
    from .rna_bindings import enrich_tool_schema

    return [
        enrich_tool_schema(
            dict(info["schema"]),
            getattr(info["func"], "_original_func", info["func"]),
        )
        for info in get_handler_registry().values()
    ]


def get_integrated_handlers() -> dict[str, Callable]:
    """Get handler mapping from decorator-based handlers.

    Returns:
        Dictionary mapping handler names to handler functions
    """
    return {name: info["func"] for name, info in get_handler_registry().items()}


def initialize_integrated_system():
    """Initialize the integrated MCP system."""
    try:
        from . import blender_handlers  # noqa: F401  # pyright: ignore[reportUnusedImport]
        from .handlers import (  # noqa: F401  # pyright: ignore[reportUnusedImport]
            connection,
            console,
            debug,
            dyn_params,
            group,
            material_maps,
            nodes,
            object_ops,
            presets,
            remote,
            scene,
            seam,
            simulation,
            statistics,
        )
    except ImportError as e:
        print(f"Could not load handlers: {e}")
