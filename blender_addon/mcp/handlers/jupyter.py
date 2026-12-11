# File: handlers/jupyter.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP tools for the JupyterLab section of the Solver panel: write a notebook
# that opens this project on the solver host, and delete it again. Both run
# the functions behind the panel's Export and Delete buttons
# (``ui/jupyter_ops.py``).

import bpy  # pyright: ignore

from ..decorators import MCPError, connection_handler


@connection_handler
def export_jupyter_notebook(filepath: str = ""):
    """Write a JupyterLab notebook for this project on the solver host.

    The notebook attaches to what the add-on has produced for the project
    (BlenderApp.open with the project name), previews the scene, and runs or
    resumes the solve with live playback. It is written through the solver
    server, under the examples folder of the solver's source tree that
    JupyterLab serves, so it needs a connection. The result's `url` is where
    JupyterLab on the solver host shows it, which is reachable from this
    machine only when JupyterLab runs here or its port is forwarded.

    Args:
        filepath: Notebook path relative to the JupyterLab root (not an
            absolute path), a file name ending in .ipynb; empty takes the last exported path, or
            blender-export/<project name>.ipynb
    """
    from ...ui.jupyter_ops import (
        NotebookError,
        default_notebook_path,
        export_notebook,
        notebook_url,
    )

    path = filepath.strip() or default_notebook_path(bpy.context)
    try:
        written = export_notebook(bpy.context, path)
    except NotebookError as exc:
        raise MCPError(str(exc)) from None
    return {
        "message": f"Exported {written} via the solver server",
        "filepath": written,
        "url": notebook_url(bpy.context),
    }


@connection_handler
def delete_jupyter_notebook():
    """Delete the notebook export_jupyter_notebook last wrote.

    Deleted through the solver server, so it needs a connection. Refused when
    no notebook has been exported from this scene, and when the connection is
    to another server than the one that wrote it (the notebook is still on
    that one: connect to it and delete again).
    """
    from ...ui.jupyter_ops import NotebookError, delete_notebook

    try:
        deleted = delete_notebook(bpy.context)
    except NotebookError as exc:
        raise MCPError(str(exc)) from None
    return {"message": f"Deleted {deleted}", "filepath": deleted}
