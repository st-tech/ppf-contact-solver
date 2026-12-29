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


# [feature] tool:export_jupyter_notebook
@connection_handler
def export_jupyter_notebook(filepath: str = ""):
    """Write a JupyterLab notebook for this project on the solver host.

    The notebook opens the project (BlenderApp.open), previews the scene, and
    starts the solve or attaches to a running one, with live playback. It is written under the
    solver's examples folder, so it needs a connection. The result's `url` is
    its JupyterLab address on the solver host; reaching it from here needs
    local JupyterLab or port forwarding.

    Refused while the project name holds a space or a character a project name
    cannot (the notebook opens it by name). Refused after a rename while the
    previous project still has work in flight.

    Args:
        filepath: Path relative to the JupyterLab root (not absolute), ending in
            .ipynb; empty takes the last exported path, or
            blender-export/<project name>.ipynb.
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


# [feature] tool:delete_jupyter_notebook
@connection_handler
def delete_jupyter_notebook():
    """Delete the notebook export_jupyter_notebook last wrote.

    Needs a connection to the server that wrote it. Refused when this scene has
    exported no notebook, or the connection is to another server; connect to
    that one and retry.
    """
    from ...ui.jupyter_ops import NotebookError, delete_notebook

    try:
        deleted = delete_notebook(bpy.context)
    except NotebookError as exc:
        raise MCPError(str(exc)) from None
    return {"message": f"Deleted {deleted}", "filepath": deleted}
