# File: solved_frames.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later

"""How many frames the last answer of each project said were solved.

A lost or stopped server drops its answer, and with it the only count the
unfetched-frames warnings compare with, so Bake Animation and Export took
frames that were never fetched without a word. The count is kept here, under
the hashes of the upload it is of, for as long as the add-on is loaded.
"""

from .protocol import STATUS_NO_DATA

# project name -> (data hash, param hash, solved frames)
_last: dict[str, tuple] = {}


def note(project: str, response: dict) -> None:
    """Take in the server's answer *response* about *project*."""
    if not project:
        return
    if response.get("status") == STATUS_NO_DATA:
        _last.pop(project, None)
        return
    data, param = response.get("data_hash"), response.get("param_hash")
    # A refusal or an error-only answer names no upload and no frame: it says
    # nothing of what is solved.
    if data and param and "frame" in response:
        _last[project] = (data, param, int(response["frame"] or 0))


def last(project: str, data: str, param: str) -> int:
    """The solved frames last heard of for that upload of *project*, or 0."""
    heard = _last.get(project)
    return heard[2] if heard and heard[:2] == (data, param) else 0
